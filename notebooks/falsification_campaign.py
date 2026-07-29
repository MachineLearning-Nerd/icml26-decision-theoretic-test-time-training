# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo==0.23.15",
#     "matplotlib==3.10.3",
#     "numpy==2.3.1",
# ]
# ///

import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # When adaptive test-time training loses

    **Full-scale evidence first:** the paper reports that choosing the
    number of test-time gradient steps from prompt evidence beats a fixed
    eight-step baseline. Two 2,000-task CPU reproductions reverse that
    ordering. A separate 500-task experiment also shows that Query-Aware
    block selection does not beat Trace-TopK at every budget.

    This notebook embeds the observed summary numbers, so opening it does
    not rerun model Jacobians or depend on repository-relative artifacts.
    """)
    return


@app.cell
def _(np):
    claim5_labels = [
        "Paper",
        "Independent\npilot-selected",
        "Disclosed-stream\ncross-check",
    ]
    claim5_values = np.array(
        [
            [0.0747, 0.0734, 0.0719],
            [0.0819724, 0.0742650, 0.0766797],
            [0.0713974, 0.0663934, 0.0678322],
        ]
    )
    return claim5_labels, claim5_values


@app.cell
def _(claim5_labels, claim5_values, np, plt):
    figure_claim5, axis_claim5 = plt.subplots(figsize=(10, 4.8))
    positions = np.arange(len(claim5_labels))
    width = 0.23
    for index, (label, color) in enumerate(
        [
            ("ICL", "#6B7280"),
            ("Fixed T=8", "#3A78B5"),
            ("MLE evidence", "#EF8354"),
        ]
    ):
        bars = axis_claim5.bar(
            positions + (index - 1) * width,
            claim5_values[:, index],
            width,
            label=label,
            color=color,
        )
        axis_claim5.bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
    axis_claim5.set_xticks(positions, claim5_labels)
    axis_claim5.set_ylabel("Query MSE (lower is better)")
    axis_claim5.set_title(
        "Claim 5 reverses: fixed T=8 beats MLE evidence",
        loc="left",
        fontweight="bold",
    )
    axis_claim5.legend(frameon=False, ncol=3)
    axis_claim5.grid(axis="y", alpha=0.18)
    axis_claim5.spines[["top", "right"]].set_visible(False)
    figure_claim5
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What was held fixed

    Each task samples a hidden digit shift, ten prompt pairs, and one query.
    Half of the task distribution is clean and half uses 55% independent
    prompt-label corruption. Predictions are expected normalized digits
    from pinned `distilgpt2` next-token probabilities.

    The implementation computes exact leave-one-out Jacobians with respect
    to attention Value weights. For a prompt kernel \(K\), residual \(r\),
    query coupling \(k_x\), step scale \(\rho\), and horizon \(T\), the
    linearized correction is

    \[
    k_x^\top Q_T(K)r,\qquad
    Q_T(\lambda)=\frac{1-(1-\rho\lambda)^T}{\lambda}.
    \]

    The independent 20-task pilot evaluates the paper's stated
    \(c\in\{0.05,0.1,0.2\}\) candidates without seeing test labels. It
    selects \(c=0.20\). The primary Claim 5 paired difference,
    MLE-evidence minus fixed-T=8, is +0.002415 with 95% bootstrap interval
    [+0.000761, +0.004130].
    """)
    return


@app.cell
def _(np):
    budgets = np.array([1, 2, 4, 8, 16, 32])
    query_aware = np.array(
        [0.062357, 0.061810, 0.061853, 0.062504, 0.063354, 0.063727]
    )
    trace_topk = np.array(
        [0.062359, 0.061590, 0.061328, 0.061529, 0.062729, 0.063226]
    )
    query_difference = query_aware - trace_topk
    return budgets, query_difference


@app.cell
def _(budgets, np, plt, query_difference):
    figure_claim6, axis_claim6 = plt.subplots(figsize=(10, 4.6))
    claim6_colors = [
        "#2A9D8F" if value < 0 else "#C44536" for value in query_difference
    ]
    axis_claim6.bar(
        np.arange(len(budgets)),
        query_difference,
        color=claim6_colors,
    )
    axis_claim6.axhline(0, color="#17324D", linewidth=1)
    axis_claim6.set_xticks(np.arange(len(budgets)), budgets)
    axis_claim6.set_xlabel("Selected head budget")
    axis_claim6.set_ylabel("Query-Aware − Trace-TopK query MSE")
    axis_claim6.set_title(
        "Claim 6 is not consistent: Trace-TopK wins five budgets",
        loc="left",
        fontweight="bold",
    )
    axis_claim6.grid(axis="y", alpha=0.18)
    axis_claim6.spines[["top", "right"]].set_visible(False)
    figure_claim6
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## How to read the Claim 6 result

    Positive bars favor Trace-TopK. Under the disclosed single-stream
    protocol and pilot-selected \(c=0.20\), Query-Aware wins only budget 1;
    Trace-TopK wins budgets 2, 4, 8, 16, and 32. The paired reversals are
    statistically supported at budgets 8, 16, and 32.

    Trace-TopK also has significantly lower **prompt** MSE at all six
    budgets. That supports the paper's narrower mechanism: prompt fit and
    query prediction are different objectives. What the counterexample
    falsifies is the word **consistently**.

    ### Controls

    - Two separated-RNG task seeds recover Query-Aware point wins at every
      budget for \(c=0.10\), showing that the implementation can express
      the reported qualitative pattern.
    - Replaying the disclosed single random stream reproduces the proposed
      budget-2-through-32 reversal.
    - Trace-BottomK and five Random selections per task are stored in the
      raw rows.
    - A deterministic verifier cross-checks the spectral filter against
      eight explicit gradient iterations and validates every raw-row
      SHA-256 digest.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Evidence status

    | Target | Status | Scope |
    | --- | --- | --- |
    | Claim 5 | **FALSIFIED** | Two full 2,000-task runs; significant primary reversal |
    | Claim 6 | **FALSIFIED** | Consistent-superiority quantifier; full 500-task, six-budget run |
    | Prompt-fit/query distinction | **Supported** | Trace prompt fit wins at every budget |

    Formal reproduction command:

    ```bash
    python -m pip install -r requirements.txt && python -m repro.run
    ```

    The expensive evidence is already embedded and published. To inspect
    the complete report, raw gzip-compressed JSONL rows, pinned code, and
    verifier, use the links in the repository README.
    """)
    return


if __name__ == "__main__":
    app.run()
