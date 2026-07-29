"""Full-scale, assumption-sensitive reproduction of Section 9 Experiment 1.

The paper does not state which of distilgpt2's six layers are adapted in
Experiment 1, nor which candidate step-scale won its 20-task pilot.  This
reproduction therefore evaluates both plausible layer sets and all stated
step-scale candidates on identical tasks.  It also performs the described
independent pilot and reports its selected scale without using test labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class Task:
    shift: int
    noise: float
    template: int
    inputs: tuple[int, ...]
    observed_labels: tuple[int, ...]
    query: int
    query_label: int


def _sample_task(rng: np.random.Generator) -> Task:
    shift = int(rng.integers(0, 10))
    noise = float(rng.choice(np.array([0.0, 0.55])))
    template = int(rng.integers(0, 2))
    inputs = tuple(int(x) for x in rng.integers(0, 10, size=10))
    query = int(rng.integers(0, 10))
    clean = tuple((x + shift) % 10 for x in inputs)
    observed = list(clean)
    for index in range(10):
        if float(rng.random()) < noise:
            observed[index] = int(rng.integers(0, 10))
    return Task(
        shift=shift,
        noise=noise,
        template=template,
        inputs=inputs,
        observed_labels=tuple(observed),
        query=query,
        query_label=(query + shift) % 10,
    )


def _prompt(
    pairs: list[tuple[int, int]],
    query: int,
    template: int,
) -> str:
    if template == 0:
        lines = [f"{x}->{y}" for x, y in pairs]
        lines.append(f"{query}->")
    else:
        lines = [f"{x}:{y}" for x, y in pairs]
        lines.append(f"{query}:")
    return "\n".join(lines)


class JacobianKernelExtractor:
    """Extract exact linearized Value-projection kernels for all six layers."""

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
        self.layers = tuple(range(int(self.model.config.n_layer)))
        self.value_parameters: list[torch.nn.Parameter] = []
        for layer_index in self.layers:
            parameter = self.model.transformer.h[layer_index].attn.c_attn.weight
            parameter.requires_grad_(True)
            self.value_parameters.append(parameter)

        digit_ids: list[int] = []
        for digit in range(10):
            token_ids = self.tokenizer.encode(
                str(digit),
                add_special_tokens=False,
            )
            if len(token_ids) != 1:
                raise RuntimeError(
                    f"Digit {digit} is not one token for pinned model: {token_ids}"
                )
            digit_ids.append(int(token_ids[0]))
        self.digit_ids = torch.tensor(digit_ids, device=self.device)
        self.digit_values = torch.arange(
            10,
            dtype=torch.float32,
            device=self.device,
        )

    def _prediction_and_gradients(self, text: str) -> tuple[float, torch.Tensor]:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits[0, -1, self.digit_ids]
        digit_probabilities = torch.softmax(logits, dim=0)
        prediction = torch.sum(digit_probabilities * self.digit_values) / 9.0
        raw_gradients = torch.autograd.grad(
            prediction,
            self.value_parameters,
            retain_graph=False,
            create_graph=False,
        )
        # GPT-2 Conv1D stores [input, output].  The Value projection occupies
        # the final d output columns of fused QKV.
        value_gradients = torch.stack(
            [
                gradient[:, 2 * self.dimension : 3 * self.dimension]
                .detach()
                .to(dtype=torch.float32, device="cpu")
                .reshape(-1)
                for gradient in raw_gradients
            ],
            dim=0,
        )
        return float(prediction.detach().cpu()), value_gradients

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
        # Shape: [layers, examples, parameters].  Kernel construction is
        # performed in float64 after exact float32 Jacobian dot products.
        stacked = torch.stack(prompt_gradients, dim=1)
        kernels = torch.matmul(stacked, stacked.transpose(1, 2))
        couplings = torch.einsum("lnp,lp->ln", stacked, query_gradients)
        return (
            np.asarray(prompt_predictions, dtype=np.float64),
            query_prediction,
            kernels.numpy().astype(np.float64),
            couplings.numpy().astype(np.float64),
        )


def _variant_key(layer_set: str, step_scale: float) -> str:
    return f"{layer_set}_c{step_scale:.2f}".replace(".", "p")


def _evaluate_variant(
    *,
    kernel: np.ndarray,
    coupling: np.ndarray,
    residual: np.ndarray,
    base_query_prediction: float,
    query_target: float,
    step_scale: float,
    horizons: np.ndarray,
) -> dict[str, float | int]:
    symmetric_kernel = (kernel + kernel.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric_kernel)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    largest = max(float(eigenvalues[-1]), 1e-15)
    rho = float(step_scale) / largest
    factors = np.clip(1.0 - rho * eigenvalues, 1e-12, 1.0)
    rotated_residual = eigenvectors.T @ residual
    rotated_coupling = coupling @ eigenvectors
    residual_energy = np.square(rotated_residual)
    sigma_squared = max(float(np.mean(np.square(residual))), 1e-12)
    log_factor_mean = float(np.mean(np.log(factors)))

    powers = factors[None, :] ** horizons[:, None]
    weighted_energy = np.mean(
        powers * residual_energy[None, :],
        axis=1,
    )
    fixed_scores = (
        -horizons * log_factor_mean + weighted_energy / sigma_squared
    )
    mle_scores = (
        np.log(np.maximum(weighted_energy, 1e-30))
        - horizons * log_factor_mean
    )
    selected_fixed = int(horizons[int(np.argmin(fixed_scores))])
    selected_mle = int(horizons[int(np.argmin(mle_scores))])

    def query_mse(horizon: int) -> float:
        if horizon == 0:
            correction = 0.0
        else:
            spectral_filter = np.divide(
                1.0 - factors**horizon,
                eigenvalues,
                out=np.full_like(eigenvalues, rho * horizon),
                where=eigenvalues > 1e-14,
            )
            correction = float(
                np.sum(
                    rotated_coupling
                    * spectral_filter
                    * rotated_residual
                )
            )
        prediction = float(np.clip(base_query_prediction + correction, 0.0, 1.0))
        return float((prediction - query_target) ** 2)

    return {
        "rho": rho,
        "lambda_max": largest,
        "t_fixed_sigma": selected_fixed,
        "t_mle_sigma": selected_mle,
        "mse_t8": query_mse(8),
        "mse_fixed_sigma": query_mse(selected_fixed),
        "mse_mle_sigma": query_mse(selected_mle),
    }


def _evaluate_task(
    *,
    task: Task,
    extractor: JacobianKernelExtractor,
    layer_sets: dict[str, list[int]],
    step_scales: list[float],
    horizons: np.ndarray,
) -> dict[str, Any]:
    prompt_predictions, query_prediction, layer_kernels, layer_couplings = (
        extractor.task_features(task)
    )
    residual = (
        np.asarray(task.observed_labels, dtype=np.float64) / 9.0
        - prompt_predictions
    )
    query_target = task.query_label / 9.0
    variants: dict[str, Any] = {}
    for layer_name, layer_indices in layer_sets.items():
        kernel = np.sum(layer_kernels[layer_indices], axis=0)
        coupling = np.sum(layer_couplings[layer_indices], axis=0)
        for step_scale in step_scales:
            variants[_variant_key(layer_name, step_scale)] = _evaluate_variant(
                kernel=kernel,
                coupling=coupling,
                residual=residual,
                base_query_prediction=query_prediction,
                query_target=query_target,
                step_scale=step_scale,
                horizons=horizons,
            )
    return {
        "noise": task.noise,
        "shift": task.shift,
        "template": task.template,
        "inputs": list(task.inputs),
        "observed_labels": list(task.observed_labels),
        "query": task.query,
        "query_label": task.query_label,
        "mse_icl": float((query_prediction - query_target) ** 2),
        "variants": variants,
    }


def _mean_interval(
    values: np.ndarray,
    rng: np.random.Generator,
    replicates: int,
) -> dict[str, Any]:
    count = int(values.size)
    mean = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1) / math.sqrt(count))
    bootstrap_means = np.empty(replicates, dtype=np.float64)
    batch = 100
    for start in range(0, replicates, batch):
        stop = min(start + batch, replicates)
        indices = rng.integers(0, count, size=(stop - start, count))
        bootstrap_means[start:stop] = np.mean(values[indices], axis=1)
    return {
        "mean": mean,
        "standard_error": standard_error,
        "bootstrap_95_interval": [
            float(np.quantile(bootstrap_means, 0.025)),
            float(np.quantile(bootstrap_means, 0.975)),
        ],
        "n": count,
    }


def _summarize(
    *,
    rows: list[dict[str, Any]],
    pilot_selected: dict[str, float],
    config: dict[str, Any],
) -> dict[str, Any]:
    bootstrap_rng = np.random.default_rng(int(config["bootstrap_seed"]))
    bootstrap_replicates = int(config["bootstrap_replicates"])
    icl = np.asarray([row["mse_icl"] for row in rows], dtype=np.float64)
    variants: dict[str, Any] = {}
    first_variants = rows[0]["variants"]
    for key in sorted(first_variants):
        t8 = np.asarray(
            [row["variants"][key]["mse_t8"] for row in rows],
            dtype=np.float64,
        )
        fixed = np.asarray(
            [row["variants"][key]["mse_fixed_sigma"] for row in rows],
            dtype=np.float64,
        )
        mle = np.asarray(
            [row["variants"][key]["mse_mle_sigma"] for row in rows],
            dtype=np.float64,
        )
        t_fixed = np.asarray(
            [row["variants"][key]["t_fixed_sigma"] for row in rows],
            dtype=np.float64,
        )
        t_mle = np.asarray(
            [row["variants"][key]["t_mle_sigma"] for row in rows],
            dtype=np.float64,
        )
        variants[key] = {
            "mse_t8": _mean_interval(
                t8,
                bootstrap_rng,
                bootstrap_replicates,
            ),
            "mse_fixed_sigma": _mean_interval(
                fixed,
                bootstrap_rng,
                bootstrap_replicates,
            ),
            "mse_mle_sigma": _mean_interval(
                mle,
                bootstrap_rng,
                bootstrap_replicates,
            ),
            "mle_minus_t8_paired": _mean_interval(
                mle - t8,
                bootstrap_rng,
                bootstrap_replicates,
            ),
            "mle_minus_icl_paired": _mean_interval(
                mle - icl,
                bootstrap_rng,
                bootstrap_replicates,
            ),
            "mean_t_fixed_sigma": float(np.mean(t_fixed)),
            "mean_t_mle_sigma": float(np.mean(t_mle)),
            "mle_beats_t8": bool(float(np.mean(mle - t8)) < 0.0),
            "mle_beats_icl": bool(float(np.mean(mle - icl)) < 0.0),
        }

    selected_keys = {
        layer_name: _variant_key(layer_name, scale)
        for layer_name, scale in pilot_selected.items()
    }
    targets = config["reported_targets"]
    primary_key = selected_keys["all6"]
    primary = variants[primary_key]
    target_differences = {
        "mse_icl": float(np.mean(icl) - float(targets["mse_icl"])),
        "mse_t8": float(
            primary["mse_t8"]["mean"] - float(targets["mse_t8"])
        ),
        "mse_mle_sigma": float(
            primary["mse_mle_sigma"]["mean"]
            - float(targets["mse_mle_sigma"])
        ),
        "mean_t_mle_sigma": float(
            primary["mean_t_mle_sigma"]
            - float(targets["mean_t_mle_sigma"])
        ),
    }
    reported_standard_errors = config["reported_standard_errors"]
    exact_value_checks = {
        "mse_icl_within_two_reported_se": bool(
            abs(target_differences["mse_icl"])
            <= 2.0 * float(reported_standard_errors["mse_icl"])
        ),
        "mse_t8_within_two_reported_se": bool(
            abs(target_differences["mse_t8"])
            <= 2.0 * float(reported_standard_errors["mse_t8"])
        ),
        "mse_mle_within_two_reported_se": bool(
            abs(target_differences["mse_mle_sigma"])
            <= 2.0 * float(reported_standard_errors["mse_mle_sigma"])
        ),
        "mean_t_within_0p5": bool(
            abs(target_differences["mean_t_mle_sigma"]) <= 0.5
        ),
    }
    return {
        "mse_icl": _mean_interval(
            icl,
            bootstrap_rng,
            bootstrap_replicates,
        ),
        "variants": variants,
        "pilot_selected_variant_by_layer_set": selected_keys,
        "primary_interpretation": (
            "all six layers with c selected on the independent 20-task pilot"
        ),
        "primary_variant": primary_key,
        "reported_targets": targets,
        "reported_standard_errors": reported_standard_errors,
        "primary_minus_reported": target_differences,
        "exact_value_checks": exact_value_checks,
        "claim_ordering_reproduced_primary": bool(
            float(np.mean(icl))
            > primary["mse_t8"]["mean"]
            > primary["mse_mle_sigma"]["mean"]
        ),
        "claim_mean_t_within_0p5_primary": bool(
            abs(target_differences["mean_t_mle_sigma"]) <= 0.5
        ),
        "specific_values_reproduced_primary": bool(
            all(exact_value_checks.values())
        ),
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    started = time.time()
    extractor = JacobianKernelExtractor(config)
    horizons = np.arange(
        int(config["candidate_horizons"]["start"]),
        int(config["candidate_horizons"]["stop"]) + 1,
        dtype=np.int64,
    )
    layer_sets = {
        name: [int(index) for index in indices]
        for name, indices in config["layer_sets"].items()
    }
    step_scales = [float(value) for value in config["step_scale_candidates"]]

    pilot_rng = np.random.default_rng(int(config["pilot_seed"]))
    pilot_rows: list[dict[str, Any]] = []
    for task_index in range(int(config["pilot_tasks"])):
        row = _evaluate_task(
            task=_sample_task(pilot_rng),
            extractor=extractor,
            layer_sets=layer_sets,
            step_scales=step_scales,
            horizons=horizons,
        )
        row["task"] = task_index
        pilot_rows.append(row)
        print(
            "CLAIM5_PILOT_JSON="
            + json.dumps(row, sort_keys=True, separators=(",", ":")),
            flush=True,
        )

    pilot_selected: dict[str, float] = {}
    pilot_means: dict[str, dict[str, float]] = {}
    for layer_name in layer_sets:
        means: dict[str, float] = {}
        for scale in step_scales:
            key = _variant_key(layer_name, scale)
            means[key] = float(
                np.mean(
                    [row["variants"][key]["mse_t8"] for row in pilot_rows]
                )
            )
        pilot_means[layer_name] = means
        best_key = min(means, key=means.get)
        pilot_selected[layer_name] = next(
            scale
            for scale in step_scales
            if _variant_key(layer_name, scale) == best_key
        )
    print(
        "CLAIM5_PILOT_SELECTION="
        + json.dumps(
            {
                "means": pilot_means,
                "selected_step_scales": pilot_selected,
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
            extractor=extractor,
            layer_sets=layer_sets,
            step_scales=step_scales,
            horizons=horizons,
        )
        row["task"] = task_index
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
        digest.update(canonical.encode("utf-8") + b"\n")
        rows.append(row)
        print(f"CLAIM5_TASK_JSON={canonical}", flush=True)
        if task_index < int(
            config.get("advance_test_rng_through_random_controls_first_tasks", 0)
        ):
            # Reproduce the disclosed valid task stream: its NumPy generator
            # was also advanced by five random 48-head selections at every
            # Experiment 2 budget during the first 500 shared tasks.  These
            # selections are discarded and do not affect any evaluated metric.
            for budget in config["disclosed_random_budgets"]:
                for _ in range(int(config["disclosed_random_repeats"])):
                    test_rng.choice(
                        48,
                        size=int(budget),
                        replace=False,
                    )
        if (task_index + 1) % 10 == 0:
            print(
                "CLAIM5_PROGRESS="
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

    summary = _summarize(
        rows=rows,
        pilot_selected=pilot_selected,
        config=config,
    )
    return {
        "paper": {
            "arxiv": "2606.15569",
            "revision": config["paper_revision"],
            "anchor": config["paper_anchor"],
        },
        "reproducibility": {
            "seed": int(config["seed"]),
            "pilot_seed": int(config["pilot_seed"]),
            "bootstrap_seed": int(config["bootstrap_seed"]),
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "threads": int(config["threads"]),
            "device": "cpu",
            "model_id": config["model_id"],
            "model_revision": config["model_revision"],
            "test_tasks": total_tasks,
            "pilot_tasks": int(config["pilot_tasks"]),
            "test_rng_advanced_through_random_controls_first_tasks": int(
                config.get(
                    "advance_test_rng_through_random_controls_first_tasks",
                    0,
                )
            ),
            "task_rows_sha256": digest.hexdigest(),
        },
        "ambiguity_audit": {
            "experiment_1_layer_set_stated_in_paper": False,
            "pilot_candidates_stated": step_scales,
            "pilot_winning_scale_stated_in_paper": False,
            "tested_layer_sets": layer_sets,
            "independent_pilot_means": pilot_means,
            "independent_pilot_selected_step_scales": pilot_selected,
        },
        "summary": summary,
        "verdict": {
            "full_scale_completed": len(rows) == 2000,
            "specific_values_reproduced": bool(
                summary["specific_values_reproduced_primary"]
            ),
            "claim_ordering_reproduced_primary": summary[
                "claim_ordering_reproduced_primary"
            ],
            "mean_t_reproduced_primary": summary[
                "claim_mean_t_within_0p5_primary"
            ],
            "interpretation": (
                "The exact verdict is determined by the independently selected "
                "primary variant and the predeclared assumption sensitivity."
            ),
        },
        "elapsed_seconds": time.time() - started,
    }
