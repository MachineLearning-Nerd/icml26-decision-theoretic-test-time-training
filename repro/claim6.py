"""Full-scale reproduction of Section 9 Experiment 2.

This implementation evaluates all 48 Value heads from distilgpt2's last four
layers on 500 independent digit-shift tasks.  It keeps task generation
independent of random-baseline sampling and audits every step-scale candidate
because the paper reports the pilot grid but not its winning value.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from repro.claim5 import Task, _prompt, _sample_task


class HeadKernelExtractor:
    """Extract exact prompt kernels and query couplings for 48 Value heads."""

    def __init__(self, config: dict[str, Any]) -> None:
        torch.set_num_threads(int(config["threads"]))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.manual_seed(int(config["seed"]))
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model_id"],
            revision=config["model_revision"],
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            config["model_id"],
            revision=config["model_revision"],
        ).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.dimension = int(self.model.config.n_embd)
        self.heads = int(self.model.config.n_head)
        self.head_dimension = self.dimension // self.heads
        self.layers = tuple(int(index) for index in config["candidate_layers"])
        self.value_parameters: list[torch.nn.Parameter] = []
        for layer_index in self.layers:
            parameter = self.model.transformer.h[layer_index].attn.c_attn.weight
            parameter.requires_grad_(True)
            self.value_parameters.append(parameter)

        digit_ids: list[int] = []
        for digit in range(10):
            ids = self.tokenizer.encode(str(digit), add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(
                    f"Digit {digit} is not one token for pinned model: {ids}"
                )
            digit_ids.append(int(ids[0]))
        self.digit_ids = torch.tensor(digit_ids, device=self.device)
        self.digit_values = torch.arange(
            10,
            dtype=torch.float32,
            device=self.device,
        )

    def _prediction_and_gradients(self, text: str) -> tuple[float, torch.Tensor]:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits[0, -1, self.digit_ids]
        probabilities = torch.softmax(logits, dim=0)
        prediction = torch.sum(probabilities * self.digit_values) / 9.0
        layer_gradients = torch.autograd.grad(
            prediction,
            self.value_parameters,
            retain_graph=False,
            create_graph=False,
        )
        head_blocks: list[torch.Tensor] = []
        for gradient in layer_gradients:
            value_gradient = gradient[
                :,
                2 * self.dimension : 3 * self.dimension,
            ]
            for head_index in range(self.heads):
                start = head_index * self.head_dimension
                stop = (head_index + 1) * self.head_dimension
                head_blocks.append(
                    value_gradient[:, start:stop]
                    .detach()
                    .to(dtype=torch.float32, device="cpu")
                    .reshape(-1)
                )
        return float(prediction.detach().cpu()), torch.stack(head_blocks)

    def task_features(
        self,
        task: Task,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        pairs = list(zip(task.inputs, task.observed_labels, strict=True))
        prompt_predictions: list[float] = []
        prompt_gradients: list[torch.Tensor] = []
        for held_out in range(10):
            leave_one_out = pairs[:held_out] + pairs[held_out + 1 :]
            prediction, gradients = self._prediction_and_gradients(
                _prompt(
                    leave_one_out,
                    task.inputs[held_out],
                    task.template,
                )
            )
            prompt_predictions.append(prediction)
            prompt_gradients.append(gradients)
        query_prediction, query_gradients = self._prediction_and_gradients(
            _prompt(pairs, task.query, task.template)
        )

        stacked = torch.stack(prompt_gradients, dim=1)
        kernels = torch.bmm(stacked, stacked.transpose(1, 2))
        couplings = torch.einsum("bnp,bp->bn", stacked, query_gradients)
        return (
            np.asarray(prompt_predictions, dtype=np.float64),
            query_prediction,
            kernels.numpy().astype(np.float64),
            couplings.numpy().astype(np.float64),
        )


def _spectral_actions(
    kernel: np.ndarray,
    coupling: np.ndarray,
    residual: np.ndarray,
    rho: float,
    horizon: int,
) -> tuple[float, np.ndarray]:
    symmetric = (kernel + kernel.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    factors = np.clip(1.0 - rho * eigenvalues, 0.0, 1.0)
    spectral_filter = np.divide(
        1.0 - factors**horizon,
        eigenvalues,
        out=np.full_like(eigenvalues, rho * horizon),
        where=eigenvalues > 1e-14,
    )
    rotated_residual = eigenvectors.T @ residual
    filtered_residual = eigenvectors @ (spectral_filter * rotated_residual)
    query_correction = float(coupling @ filtered_residual)
    prompt_correction = kernel @ filtered_residual
    return query_correction, prompt_correction


def _evaluate_selection(
    *,
    selected: list[int],
    block_kernels: np.ndarray,
    block_couplings: np.ndarray,
    residual: np.ndarray,
    rho: float,
    horizon: int,
    base_query_prediction: float,
    query_target: float,
) -> dict[str, float]:
    kernel = np.sum(block_kernels[selected], axis=0)
    coupling = np.sum(block_couplings[selected], axis=0)
    query_correction, prompt_correction = _spectral_actions(
        kernel,
        coupling,
        residual,
        rho,
        horizon,
    )
    adapted_query = float(
        np.clip(base_query_prediction + query_correction, 0.0, 1.0)
    )
    return {
        "query_mse": float((adapted_query - query_target) ** 2),
        "prompt_mse": float(
            np.mean(np.square(residual - prompt_correction))
        ),
    }


def _query_aware_order(
    *,
    block_kernels: np.ndarray,
    block_couplings: np.ndarray,
    residual: np.ndarray,
    rho: float,
    horizon: int,
    maximum_budget: int,
) -> list[int]:
    selected: list[int] = []
    remaining = set(range(len(block_kernels)))
    for _ in range(maximum_budget):
        scored: list[tuple[float, int]] = []
        for block_index in sorted(remaining):
            trial = selected + [block_index]
            kernel = np.sum(block_kernels[trial], axis=0)
            coupling = np.sum(block_couplings[trial], axis=0)
            correction, _ = _spectral_actions(
                kernel,
                coupling,
                residual,
                rho,
                horizon,
            )
            scored.append((correction * correction, block_index))
        # Explicit smallest-index tie break avoids set-order dependence.
        best_score = max(score for score, _ in scored)
        chosen = min(
            index
            for score, index in scored
            if math.isclose(score, best_score, rel_tol=0.0, abs_tol=1e-18)
        )
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def _random_selections(
    *,
    task_index: int,
    budgets: list[int],
    repeats: int,
    seed: int,
    blocks: int,
) -> dict[int, list[list[int]]]:
    selections: dict[int, list[list[int]]] = {}
    for budget in budgets:
        per_budget: list[list[int]] = []
        for repeat in range(repeats):
            sequence = np.random.SeedSequence(
                [seed, task_index, budget, repeat]
            )
            rng = np.random.default_rng(sequence)
            per_budget.append(
                [
                    int(index)
                    for index in rng.choice(
                        blocks,
                        size=budget,
                        replace=False,
                    )
                ]
            )
        selections[budget] = per_budget
    return selections


def _trace_order(
    block_kernels: np.ndarray,
    residual: np.ndarray,
) -> tuple[list[int], list[int], np.ndarray]:
    full_kernel = np.sum(block_kernels, axis=0)
    sigma_squared = max(float(np.mean(np.square(residual))), 1e-12)
    inverse = np.linalg.inv(
        (full_kernel + full_kernel.T) / 2.0
        + sigma_squared * np.eye(full_kernel.shape[0])
    )
    scores = np.asarray(
        [float(np.trace(kernel @ inverse)) for kernel in block_kernels],
        dtype=np.float64,
    )
    top = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    bottom = sorted(range(len(scores)), key=lambda index: (scores[index], index))
    return top, bottom, scores


def _full_kernel_rho(
    block_kernels: np.ndarray,
    step_scale: float,
) -> float:
    full_kernel = np.sum(block_kernels, axis=0)
    eigenvalues = np.linalg.eigvalsh((full_kernel + full_kernel.T) / 2.0)
    largest = max(float(eigenvalues[-1]), 1e-15)
    return step_scale / largest


def _evaluate_task(
    *,
    task: Task,
    task_index: int,
    extractor: HeadKernelExtractor,
    step_scales: list[float],
    budgets: list[int],
    horizon: int,
    random_repeats: int,
    random_seed: int,
) -> dict[str, Any]:
    prompt_predictions, base_query, block_kernels, block_couplings = (
        extractor.task_features(task)
    )
    residual = (
        np.asarray(task.observed_labels, dtype=np.float64) / 9.0
        - prompt_predictions
    )
    query_target = task.query_label / 9.0
    trace_top, trace_bottom, trace_scores = _trace_order(
        block_kernels,
        residual,
    )
    random_by_budget = _random_selections(
        task_index=task_index,
        budgets=budgets,
        repeats=random_repeats,
        seed=random_seed,
        blocks=len(block_kernels),
    )

    variants: dict[str, Any] = {}
    for step_scale in step_scales:
        rho = _full_kernel_rho(block_kernels, step_scale)
        query_order = _query_aware_order(
            block_kernels=block_kernels,
            block_couplings=block_couplings,
            residual=residual,
            rho=rho,
            horizon=horizon,
            maximum_budget=max(budgets),
        )
        budget_results: dict[str, Any] = {}
        for budget in budgets:
            methods: dict[str, Any] = {}
            for method, selected in (
                ("query_aware", query_order[:budget]),
                ("trace_topk", trace_top[:budget]),
                ("trace_bottomk", trace_bottom[:budget]),
            ):
                methods[method] = _evaluate_selection(
                    selected=selected,
                    block_kernels=block_kernels,
                    block_couplings=block_couplings,
                    residual=residual,
                    rho=rho,
                    horizon=horizon,
                    base_query_prediction=base_query,
                    query_target=query_target,
                )
            random_results = [
                _evaluate_selection(
                    selected=selected,
                    block_kernels=block_kernels,
                    block_couplings=block_couplings,
                    residual=residual,
                    rho=rho,
                    horizon=horizon,
                    base_query_prediction=base_query,
                    query_target=query_target,
                )
                for selected in random_by_budget[budget]
            ]
            methods["random"] = {
                "query_mse": float(
                    np.mean([result["query_mse"] for result in random_results])
                ),
                "prompt_mse": float(
                    np.mean([result["prompt_mse"] for result in random_results])
                ),
                "repeat_query_mse": [
                    result["query_mse"] for result in random_results
                ],
                "repeat_prompt_mse": [
                    result["prompt_mse"] for result in random_results
                ],
            }
            budget_results[str(budget)] = methods
        variants[f"c{step_scale:.2f}".replace(".", "p")] = {
            "rho": rho,
            "query_aware_order": query_order,
            "budgets": budget_results,
        }

    return {
        "task": task_index,
        "noise": task.noise,
        "shift": task.shift,
        "template": task.template,
        "inputs": list(task.inputs),
        "observed_labels": list(task.observed_labels),
        "query": task.query,
        "query_label": task.query_label,
        "trace_top_order": trace_top,
        "trace_bottom_order": trace_bottom,
        "trace_scores": trace_scores.tolist(),
        "variants": variants,
    }


def _basic_stats(values: np.ndarray) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)),
        "standard_error": float(
            np.std(values, ddof=1) / math.sqrt(values.size)
        ),
        "n": int(values.size),
    }


def _paired_stats(
    *,
    values: np.ndarray,
    bootstrap_indices: np.ndarray,
    permutation_rng: np.random.Generator,
    permutation_replicates: int,
) -> dict[str, Any]:
    observed = float(np.mean(values))
    bootstrap_means = np.mean(values[bootstrap_indices], axis=1)
    absolute_observed = abs(observed)
    extreme = 0
    batch = 1000
    for start in range(0, permutation_replicates, batch):
        count = min(batch, permutation_replicates - start)
        signs = permutation_rng.choice(
            np.array([-1.0, 1.0]),
            size=(count, values.size),
        )
        permuted = np.mean(signs * values[None, :], axis=1)
        extreme += int(np.count_nonzero(np.abs(permuted) >= absolute_observed))
    return {
        **_basic_stats(values),
        "bootstrap_95_interval": [
            float(np.quantile(bootstrap_means, 0.025)),
            float(np.quantile(bootstrap_means, 0.975)),
        ],
        "paired_sign_permutation_p_two_sided": (
            (extreme + 1) / (permutation_replicates + 1)
        ),
        "permutation_replicates": permutation_replicates,
    }


def _summarize(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    pilot_selected: float,
) -> dict[str, Any]:
    count = len(rows)
    bootstrap_rng = np.random.default_rng(int(config["bootstrap_seed"]))
    bootstrap_indices = bootstrap_rng.integers(
        0,
        count,
        size=(int(config["bootstrap_replicates"]), count),
    )
    permutation_rng = np.random.default_rng(int(config["permutation_seed"]))
    permutation_replicates = int(config["permutation_replicates"])
    variants: dict[str, Any] = {}
    for variant_key in sorted(rows[0]["variants"]):
        budget_summary: dict[str, Any] = {}
        for budget in config["budgets"]:
            budget_key = str(budget)

            def metric(method: str, name: str) -> np.ndarray:
                return np.asarray(
                    [
                        row["variants"][variant_key]["budgets"][budget_key][
                            method
                        ][name]
                        for row in rows
                    ],
                    dtype=np.float64,
                )

            query_aware_query = metric("query_aware", "query_mse")
            trace_query = metric("trace_topk", "query_mse")
            random_query = metric("random", "query_mse")
            query_aware_prompt = metric("query_aware", "prompt_mse")
            trace_prompt = metric("trace_topk", "prompt_mse")
            random_prompt = metric("random", "prompt_mse")
            query_difference = query_aware_query - trace_query
            prompt_difference = query_aware_prompt - trace_prompt
            query_paired = _paired_stats(
                values=query_difference,
                bootstrap_indices=bootstrap_indices,
                permutation_rng=permutation_rng,
                permutation_replicates=permutation_replicates,
            )
            prompt_paired = _paired_stats(
                values=prompt_difference,
                bootstrap_indices=bootstrap_indices,
                permutation_rng=permutation_rng,
                permutation_replicates=permutation_replicates,
            )
            budget_summary[budget_key] = {
                "query_mse": {
                    "query_aware": _basic_stats(query_aware_query),
                    "trace_topk": _basic_stats(trace_query),
                    "random": _basic_stats(random_query),
                    "query_aware_minus_trace_topk_paired": query_paired,
                    "query_aware_minus_random": _basic_stats(
                        query_aware_query - random_query
                    ),
                },
                "prompt_mse": {
                    "query_aware": _basic_stats(query_aware_prompt),
                    "trace_topk": _basic_stats(trace_prompt),
                    "random": _basic_stats(random_prompt),
                    "query_aware_minus_trace_topk_paired": prompt_paired,
                    "query_aware_minus_random": _basic_stats(
                        query_aware_prompt - random_prompt
                    ),
                },
                "query_aware_beats_trace_query_point": bool(
                    query_paired["mean"] < 0.0
                ),
                "query_aware_beats_trace_query_significantly": bool(
                    query_paired["bootstrap_95_interval"][1] < 0.0
                ),
                "trace_beats_query_aware_prompt_point": bool(
                    prompt_paired["mean"] > 0.0
                ),
                "trace_beats_query_aware_prompt_significantly": bool(
                    prompt_paired["bootstrap_95_interval"][0] > 0.0
                ),
            }
        variants[variant_key] = {
            "budgets": budget_summary,
            "query_aware_beats_trace_at_all_budgets": all(
                result["query_aware_beats_trace_query_point"]
                for result in budget_summary.values()
            ),
            "query_aware_significantly_beats_trace_at_all_budgets": all(
                result["query_aware_beats_trace_query_significantly"]
                for result in budget_summary.values()
            ),
            "trace_beats_query_aware_prompt_at_all_budgets": all(
                result["trace_beats_query_aware_prompt_point"]
                for result in budget_summary.values()
            ),
        }
    primary_key = f"c{pilot_selected:.2f}".replace(".", "p")
    return {
        "variants": variants,
        "primary_variant": primary_key,
        "primary_interpretation": (
            "last four layers with c selected by the independent fixed-T=8 pilot"
        ),
        "claim_consistent_query_superiority_reproduced_primary": variants[
            primary_key
        ]["query_aware_beats_trace_at_all_budgets"],
        "claim_prompt_fit_distinction_reproduced_primary": variants[primary_key][
            "trace_beats_query_aware_prompt_at_all_budgets"
        ],
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    started = time.time()
    extractor = HeadKernelExtractor(config)
    step_scales = [float(value) for value in config["step_scale_candidates"]]
    budgets = [int(value) for value in config["budgets"]]
    horizon = int(config["fixed_horizon"])

    # Re-run the paper-described independent pilot using the same last-four
    # layer candidate set as Experiment 2.
    pilot_rng = np.random.default_rng(int(config["pilot_seed"]))
    pilot_losses = {scale: [] for scale in step_scales}
    for task_index in range(int(config["pilot_tasks"])):
        task = _sample_task(pilot_rng)
        prompt_predictions, base_query, block_kernels, block_couplings = (
            extractor.task_features(task)
        )
        residual = (
            np.asarray(task.observed_labels, dtype=np.float64) / 9.0
            - prompt_predictions
        )
        query_target = task.query_label / 9.0
        all_blocks = list(range(len(block_kernels)))
        pilot_row: dict[str, Any] = {"task": task_index, "mse_by_c": {}}
        for scale in step_scales:
            result = _evaluate_selection(
                selected=all_blocks,
                block_kernels=block_kernels,
                block_couplings=block_couplings,
                residual=residual,
                rho=_full_kernel_rho(block_kernels, scale),
                horizon=horizon,
                base_query_prediction=base_query,
                query_target=query_target,
            )
            pilot_losses[scale].append(result["query_mse"])
            pilot_row["mse_by_c"][str(scale)] = result["query_mse"]
        print(
            "CLAIM6_PILOT_JSON="
            + json.dumps(pilot_row, sort_keys=True, separators=(",", ":")),
            flush=True,
        )
    pilot_means = {
        str(scale): float(np.mean(losses))
        for scale, losses in pilot_losses.items()
    }
    pilot_selected = min(
        step_scales,
        key=lambda scale: (pilot_means[str(scale)], scale),
    )
    print(
        "CLAIM6_PILOT_SELECTION="
        + json.dumps(
            {
                "mean_fixed_t8_query_mse_by_c": pilot_means,
                "selected_c": pilot_selected,
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        flush=True,
    )

    test_rng = np.random.default_rng(int(config["seed"]))
    rows: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    total_tasks = int(config["test_tasks"])
    for task_index in range(total_tasks):
        row = _evaluate_task(
            task=_sample_task(test_rng),
            task_index=task_index,
            extractor=extractor,
            step_scales=step_scales,
            budgets=budgets,
            horizon=horizon,
            random_repeats=int(config["random_repeats"]),
            random_seed=int(config["random_control_seed"]),
        )
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
        digest.update(canonical.encode("utf-8") + b"\n")
        rows.append(row)
        print(f"CLAIM6_TASK_JSON={canonical}", flush=True)
        if bool(config.get("advance_test_rng_through_random_controls", False)):
            # The disclosed peer protocol used one NumPy stream for both task
            # generation and its five Random selections at every budget.  The
            # selections below are intentionally discarded: this control
            # reproduces only that valid task-stream advancement while our
            # evaluated Random baseline remains independently seeded.
            candidate_heads = len(config["candidate_layers"]) * 12
            for budget in budgets:
                for _ in range(int(config["random_repeats"])):
                    test_rng.choice(
                        candidate_heads,
                        size=budget,
                        replace=False,
                    )
        if (task_index + 1) % 10 == 0:
            print(
                "CLAIM6_PROGRESS="
                + json.dumps(
                    {
                        "completed": task_index + 1,
                        "total": total_tasks,
                        "elapsed_seconds": round(time.time() - started, 3),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                flush=True,
            )

    summary = _summarize(rows, config, pilot_selected)
    primary = summary["variants"][summary["primary_variant"]]
    return {
        "paper": {
            "arxiv": "2606.15569",
            "revision": config["paper_revision"],
            "anchor": config["paper_anchor"],
        },
        "reproducibility": {
            "seed": int(config["seed"]),
            "pilot_seed": int(config["pilot_seed"]),
            "random_control_seed": int(config["random_control_seed"]),
            "bootstrap_seed": int(config["bootstrap_seed"]),
            "permutation_seed": int(config["permutation_seed"]),
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "threads": int(config["threads"]),
            "device": "cpu",
            "model_id": config["model_id"],
            "model_revision": config["model_revision"],
            "candidate_layers": config["candidate_layers"],
            "candidate_heads": len(config["candidate_layers"]) * 12,
            "test_tasks": total_tasks,
            "pilot_tasks": int(config["pilot_tasks"]),
            "random_repeats": int(config["random_repeats"]),
            "test_rng_advanced_through_random_controls": bool(
                config.get("advance_test_rng_through_random_controls", False)
            ),
            "task_rows_sha256": digest.hexdigest(),
        },
        "ambiguity_audit": {
            "pilot_candidates_stated": step_scales,
            "pilot_winning_scale_stated_in_paper": False,
            "independent_pilot_mean_fixed_t8_query_mse": pilot_means,
            "independent_pilot_selected_step_scale": pilot_selected,
        },
        "summary": summary,
        "verdict": {
            "full_scale_completed": len(rows) == 500,
            "consistent_query_superiority_reproduced": summary[
                "claim_consistent_query_superiority_reproduced_primary"
            ],
            "prompt_fit_distinction_reproduced": summary[
                "claim_prompt_fit_distinction_reproduced_primary"
            ],
            "anchored_claim_reproduced": bool(
                summary["claim_consistent_query_superiority_reproduced_primary"]
                and summary["claim_prompt_fit_distinction_reproduced_primary"]
            ),
            "query_budgets_won": [
                int(budget)
                for budget, result in primary["budgets"].items()
                if result["query_aware_beats_trace_query_point"]
            ],
            "query_budgets_lost_or_tied": [
                int(budget)
                for budget, result in primary["budgets"].items()
                if not result["query_aware_beats_trace_query_point"]
            ],
        },
        "elapsed_seconds": time.time() - started,
    }
