#!/usr/bin/env python3
"""Render the five evidence figures used by the release report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUMMARIES = ROOT / "evidence" / "summaries"
OUTPUT = ROOT / "reports" / "falsification-campaign" / "images"
OUTPUT.mkdir(parents=True, exist_ok=True)

NAVY = "#17324D"
BLUE = "#3A78B5"
ORANGE = "#EF8354"
GREEN = "#2A9D8F"
RED = "#C44536"
GRAY = "#6B7280"
LIGHT = "#EEF3F7"


def load(stem: str) -> dict:
    return json.loads((SUMMARIES / f"{stem}.json").read_text())


def finish(fig: plt.Figure, name: str) -> None:
    fig.savefig(
        OUTPUT / name,
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def headline_claim5() -> None:
    independent = load("claim5_seed26061569")
    disclosed = load("claim5_seed2574_disclosed_stream")
    rows = [
        ("Paper", 0.0747, 0.0734, 0.0719),
        (
            "Independent\npilot-selected",
            independent["summary"]["mse_icl"]["mean"],
            independent["summary"]["variants"]["all6_c0p20"]["mse_t8"]["mean"],
            independent["summary"]["variants"]["all6_c0p20"][
                "mse_mle_sigma"
            ]["mean"],
        ),
        (
            "Disclosed-stream\ncross-check",
            disclosed["summary"]["mse_icl"]["mean"],
            disclosed["summary"]["variants"]["last4_c0p10"]["mse_t8"]["mean"],
            disclosed["summary"]["variants"]["last4_c0p10"][
                "mse_mle_sigma"
            ]["mean"],
        ),
    ]
    labels = [row[0] for row in rows]
    values = np.asarray([row[1:] for row in rows])
    x = np.arange(len(labels))
    width = 0.23
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    for index, (name, color) in enumerate(
        (("ICL", GRAY), ("Fixed T=8", BLUE), ("MLE evidence", ORANGE))
    ):
        bars = ax.bar(
            x + (index - 1) * width,
            values[:, index],
            width,
            label=name,
            color=color,
        )
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Query MSE (lower is better)")
    fig.suptitle(
        "Claim 5 reverses at full scale: fixed T=8 beats MLE evidence",
        x=0.08,
        y=0.98,
        ha="left",
        color=NAVY,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.92,
        "2,000 tasks per observed run; second row uses the independently "
        "pilot-selected primary configuration",
        color=GRAY,
        fontsize=9,
    )
    fig.subplots_adjust(top=0.84)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    finish(fig, "headline_claim5.png")


def claim6_budget() -> None:
    summary = load("claim6_seed2574_single_stream")
    variant = summary["summary"]["variants"]["c0p20"]["budgets"]
    budgets = [1, 2, 4, 8, 16, 32]
    means, lower, upper = [], [], []
    for budget in budgets:
        paired = variant[str(budget)]["query_mse"][
            "query_aware_minus_trace_topk_paired"
        ]
        means.append(paired["mean"])
        lower.append(paired["mean"] - paired["bootstrap_95_interval"][0])
        upper.append(paired["bootstrap_95_interval"][1] - paired["mean"])
    means_array = np.asarray(means)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    colors = [GREEN if value < 0 else RED for value in means_array]
    ax.bar(
        np.arange(len(budgets)),
        means_array,
        color=colors,
        yerr=np.asarray([lower, upper]),
        capsize=4,
    )
    ax.axhline(0, color=NAVY, linewidth=1)
    ax.set_xticks(np.arange(len(budgets)), budgets)
    ax.set_xlabel("Selected head budget")
    ax.set_ylabel("Query-Aware − Trace-TopK query MSE")
    fig.suptitle(
        "Claim 6 is not consistent: Trace-TopK wins five of six budgets",
        x=0.08,
        y=0.98,
        ha="left",
        color=NAVY,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.92,
        "Positive bars favor Trace-TopK; error bars are paired 95% bootstrap intervals",
        color=GRAY,
        fontsize=9,
    )
    fig.subplots_adjust(top=0.84)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    finish(fig, "claim6_budget.png")


def claim5_sensitivity() -> None:
    summary = load("claim5_seed26061569")
    variants = summary["summary"]["variants"]
    scales = [0.05, 0.10, 0.20]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for layer, color, marker in (
        ("all6", BLUE, "o"),
        ("last4", ORANGE, "s"),
    ):
        means = [
            variants[f"{layer}_c{scale:.2f}".replace(".", "p")][
                "mle_minus_t8_paired"
            ]["mean"]
            for scale in scales
        ]
        ax.plot(
            scales,
            means,
            color=color,
            marker=marker,
            linewidth=2,
            markersize=7,
            label=layer,
        )
    ax.axhline(0, color=NAVY, linewidth=1)
    ax.axvline(0.20, color=GREEN, linewidth=1, linestyle="--")
    ax.text(0.197, ax.get_ylim()[1] * 0.85, "pilot winner", ha="right", color=GREEN)
    ax.set_xticks(scales)
    ax.set_xlabel("Step-size scale c")
    ax.set_ylabel("MLE evidence − fixed T=8 MSE")
    ax.set_title(
        "Claim 5 sensitivity: the pilot-selected scale favors fixed T=8",
        loc="left",
        color=NAVY,
        fontweight="bold",
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    finish(fig, "claim5_sensitivity.png")


def claim6_objectives() -> None:
    summary = load("claim6_seed2574_single_stream")
    variant = summary["summary"]["variants"]["c0p20"]["budgets"]
    budgets = [1, 2, 4, 8, 16, 32]
    query = [
        variant[str(budget)]["query_mse"][
            "query_aware_minus_trace_topk_paired"
        ]["mean"]
        for budget in budgets
    ]
    prompt = [
        variant[str(budget)]["prompt_mse"][
            "query_aware_minus_trace_topk_paired"
        ]["mean"]
        for budget in budgets
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True)
    for ax, values, title in (
        (axes[0], query, "Query objective"),
        (axes[1], prompt, "Prompt-fit objective"),
    ):
        ax.plot(budgets, values, marker="o", linewidth=2, color=BLUE)
        ax.axhline(0, color=NAVY, linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, budgets)
        ax.set_title(title, color=NAVY, fontweight="bold")
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Head budget")
    axes[0].set_ylabel("Query-Aware − Trace-TopK MSE")
    fig.suptitle(
        "The objectives separate: Trace-TopK fits prompts better at every budget",
        x=0.06,
        ha="left",
        color=NAVY,
        fontweight="bold",
    )
    finish(fig, "claim6_prompt_query.png")


def claim6_rng_control() -> None:
    sources = [
        ("Seed 26061569\nseparated RNG", "claim6_seed26061569_separated_rng"),
        ("Seed 2574\nseparated RNG", "claim6_seed2574_separated_rng"),
        ("Seed 2574\nsingle stream", "claim6_seed2574_single_stream"),
    ]
    budgets = [1, 2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for (label, stem), color, marker in zip(
        sources,
        (BLUE, GREEN, ORANGE),
        ("o", "s", "^"),
        strict=True,
    ):
        summary = load(stem)
        variant = summary["summary"]["variants"]["c0p10"]["budgets"]
        values = [
            variant[str(budget)]["query_mse"][
                "query_aware_minus_trace_topk_paired"
            ]["mean"]
            for budget in budgets
        ]
        ax.plot(
            budgets,
            values,
            marker=marker,
            linewidth=2,
            label=label,
            color=color,
        )
    ax.axhline(0, color=NAVY, linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, budgets)
    ax.set_xlabel("Head budget")
    ax.set_ylabel("Query-Aware − Trace-TopK query MSE")
    fig.suptitle(
        "RNG control explains the imported failure pattern without hiding sensitivity",
        x=0.08,
        y=0.98,
        ha="left",
        color=NAVY,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.92,
        "At c=0.10, separated task/control streams favor Query-Aware; the disclosed "
        "single stream reverses budgets 2–32",
        color=GRAY,
        fontsize=9,
    )
    fig.subplots_adjust(top=0.82)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    finish(fig, "claim6_rng_control.png")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    headline_claim5()
    claim6_budget()
    claim5_sensitivity()
    claim6_objectives()
    claim6_rng_control()


if __name__ == "__main__":
    main()
