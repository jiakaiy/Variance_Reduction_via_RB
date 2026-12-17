import csv
import json
from pathlib import Path


def _read(path, sources):
    path = Path(path).resolve()
    sources.append({"path": str(path)})
    return json.loads(path.read_text())


def _csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _bounds(interval):
    return interval if interval is not None else (None, None)


def _local_tables(summary, states):
    rows, components = [], []
    for state in states:
        stat = state["variance_attribution"]
        collision = state["retained_action_repetition"]
        lo, hi = _bounds(
            stat["paired_action_bootstrap95_descriptive"].get("fractional_variance_reduction")
        )
        row = {
            "state_id": state.get("state_id"),
            "visit_id": state.get("visit_id"),
            "task_id": state.get("task_id"),
            "origin": state.get("origin"),
            "space": state.get("space"),
            "block_index": state.get("block_index"),
            "active_count": state.get("active_count"),
            "commit_count": state.get("commit_count"),
            "within_block_fraction": state.get("within_block_fraction"),
            "collision_U_statistic": collision["collision_probability_U_statistic"],
            "collision_conservative_low": collision["conservative_confidence_interval"][0],
            "collision_conservative_high": collision["conservative_confidence_interval"][1],
            "approximate_probability_identity_estimate": state["probability_identity_check"][
                "mean_retained_probability"
            ],
            "A_covariance_trace": stat["covariance_trace"]["order_only"],
            "B_covariance_trace": stat["covariance_trace"]["retained"],
            "residual_covariance_trace": stat["covariance_trace"]["residual"],
            "twice_signed_retained_residual_covariance": stat[
                "twice_signed_retained_residual_covariance"
            ],
            "variance_reduction_fraction": stat["fractional_variance_reduction"],
            "variance_reduction_bootstrap_low": lo,
            "variance_reduction_bootstrap_high": hi,
            "action_draws": collision["draws"],
            "scored_actions": stat["independent_action_count"],
        }
        partition = state.get("scored_pair_distance_partition", {})
        for label, prefix in (
            ("identical_retained_actions", "same_action_pairs"),
            ("different_retained_actions", "different_action_pairs"),
        ):
            for key, value in partition.get(label, {}).items():
                row[prefix + "_" + key] = value
        rows.append(row)
        for name, energy in stat["component_second_moments"].items():
            components.append(
                {
                    "visit_id": row["visit_id"],
                    "component": name,
                    "covariance_trace": stat["covariance_trace"].get(name),
                    "second_moment_energy": energy,
                    "interpretation": "Correlated components; energies are not independent causal variances.",
                }
            )
        components.append(
            {
                "visit_id": row["visit_id"],
                "component": "twice_discarded_selection_correction_cross",
                "second_moment_energy": stat[
                    "twice_signed_discarded_selection_correction_second_moment"
                ],
                "interpretation": "Signed cross second moment; may be negative.",
            }
        )
    return rows, components, summary["stage_summary"]


def _efficiency_tables(summary):
    covariance, screen = summary["covariance"], summary["cost_variance_screen"]
    overview = []
    for method in ("order_only", "retained"):
        lo, hi = _bounds(covariance["trace_bootstrap95_exploratory"].get(method))
        overview.append(
            {
                "method": method,
                "covariance_trace": covariance[method + "_covariance_trace"],
                "trace_bootstrap_low": lo,
                "trace_bootstrap_high": hi,
                "mean_standalone_seconds": screen["mean_standalone_seconds"][method],
                "variance_times_seconds": screen["covariance_trace_times_seconds"][method],
                "independent_groups": covariance["independent_group_count"],
                "scope": "Full RLOO at one frozen checkpoint; variance-times-cost is only asymptotic screening.",
            }
        )
    rows = []
    for budget in summary["budget_comparisons"]:
        if budget["mode"] not in ("pilot_planned_fixed_count", "measured_cost_budget_replay"):
            raise ValueError("Unknown budget comparison mode")
        for j, method in enumerate(("order_only", "retained")):
            result = (budget.get("mse") or {}).get(method, {})
            lo, hi = _bounds(result.get("joint_reference_and_replicate_bootstrap95_exploratory"))
            row = {
                "mode": budget["mode"],
                "budget_seconds": budget["budget_seconds"],
                "status": budget["status"],
                "method": method,
                "signed_reference_corrected_mse": result.get("signed_reference_corrected_mse"),
                "mse_bootstrap_low": lo,
                "mse_bootstrap_high": hi,
                "retained_minus_order_mse": budget.get("retained_minus_order_mse"),
                "replicates": budget["replicates"],
                "groups_per_replicate": json.dumps([x[j] for x in budget["counts"]]),
                "realized_seconds_per_replicate": json.dumps(
                    [x[j] for x in budget.get("realized_standalone_seconds", [])]
                ),
                "budget_overrun_seconds_per_replicate": json.dumps(
                    [x[j] for x in budget.get("budget_overrun_seconds", [])]
                ),
                "claim": budget.get("claim", ""),
                "unavailable_reason": budget.get("reason", ""),
            }
            has_estimate = row["signed_reference_corrected_mse"] is not None
            if (budget["status"] == "available") != has_estimate:
                raise ValueError("Budget availability and MSE estimate disagree")
            rows.append(row)
    return overview, rows


def _plots(plt, output_dir, local_rows, stages, budget_rows):
    files = []

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "svg"):
            path = output_dir / (name + "." + ext)
            fig.savefig(path, dpi=180, bbox_inches="tight")
            files.append(path.name)
        plt.close(fig)

    if local_rows:
        fig, ax = plt.subplots(figsize=(7.4, 5.2))
        valid = [r for r in local_rows if r["variance_reduction_fraction"] is not None]
        intervals = [row for row in valid if row["variance_reduction_bootstrap_low"] is not None]
        ax.vlines(
            [r["collision_U_statistic"] for r in intervals],
            [r["variance_reduction_bootstrap_low"] for r in intervals],
            [r["variance_reduction_bootstrap_high"] for r in intervals],
            color="0.65", alpha=0.7,
        )
        if valid:
            active = sorted({r["active_count"] for r in valid})
            points = ax.scatter(
                [r["collision_U_statistic"] for r in valid],
                [r["variance_reduction_fraction"] for r in valid],
                c=[r["active_count"] for r in valid],
                cmap="viridis",
                zorder=3,
                vmin=min(active) - 0.5,
                vmax=max(active) + 0.5,
            )
            fig.colorbar(points, ax=ax, label="Active positions", ticks=active)
        ax.set_xscale("symlog", linthresh=1e-6)
        ax.set_xlim(
            0, max(1e-5, 1.15 * max((r["collision_U_statistic"] for r in local_rows), default=0))
        )
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set(
            xlabel="Within-state collision U-statistic (symlog; zero observed is not zero true)",
            ylabel="Fractional local-score variance reduction",
        )
        ax.set_title(
            f"Fixed-checkpoint conditional-state diagnostics\n{len(local_rows)} visits; {len(local_rows) - len(valid)} undefined ratios\nVertical intervals: descriptive paired-action bootstrap",
            fontsize=10,
        )
        save(fig, "local_collision_variance")
        selected = {r["stage"]: r for r in stages if r["grouping"] == "within_block_stage"}
        labels = [s for s in ("early", "middle", "late") if s in selected]
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for j, (method, color) in enumerate((("A", "#3969ac"), ("B", "#da7c30"))):
            ax.bar(
                [i + (j - 0.5) * 0.36 for i in range(len(labels))],
                [selected[s][f"mean_within_state_{method}_covariance_trace"] for s in labels],
                width=0.36,
                label=method,
                color=color,
            )
        ax.set_xticks(
            range(len(labels)),
            [f"{s}\n{selected[s]['cached_states']} cached visits" for s in labels],
        )
        ax.set(
            ylabel="Mean within-state covariance trace",
            title="Conditional stage summaries; equal cached-visit weights",
        )
        ax.legend()
        save(fig, "local_stage_variance")
    for mode in dict.fromkeys(row["mode"] for row in budget_rows):
        chosen = [r for r in budget_rows if r["mode"] == mode]
        fig, (ax, status_ax) = plt.subplots(
            2, 1, figsize=(8.2, 6.3), sharex=True, gridspec_kw={"height_ratios": [4, 1.6]}
        )
        for method, color in (("order_only", "#3969ac"), ("retained", "#da7c30")):
            available = [r for r in chosen if r["method"] == method and r["status"] == "available"]
            if available:
                ax.scatter(
                    [r["budget_seconds"] for r in available],
                    [r["signed_reference_corrected_mse"] for r in available],
                    label=method,
                    color=color,
                )
            intervals = [row for row in available if row["mse_bootstrap_low"] is not None]
            ax.vlines(
                [r["budget_seconds"] for r in intervals],
                [r["mse_bootstrap_low"] for r in intervals],
                [r["mse_bootstrap_high"] for r in intervals],
                color=color,
            )
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set(ylabel="Signed reference-corrected MSE estimate")
        ax.set_title(
            mode.replace("_", " ")
            + "\nNegative estimates retained; exploratory joint-reference bootstrap\nPlanned counts or measured-cost replay, not a live interrupted GPU race",
            fontsize=10,
        )
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best")
        statuses = {"available": 0, "infeasible_zero_groups": 1, "censored_by_group_cap": 2}
        for row in chosen[::2]:
            if row["status"] not in statuses:
                statuses[row["status"]] = len(statuses)
            status_ax.scatter(
                row["budget_seconds"],
                statuses[row["status"]],
                color="green" if row["status"] == "available" else "red",
                marker="o" if row["status"] == "available" else "x",
            )
        status_ax.set_yticks(
            list(statuses.values()), [s.replace("_", " ") for s in statuses], fontsize=8
        )
        status_ax.set(
            xlabel="Per-arm planned/charged time budget (seconds)", ylim=(-0.5, len(statuses) - 0.5)
        )
        save(fig, "efficiency_" + mode)
    return files


def make_report(output_dir, local_dir=None, efficiency_dir=None, plots=False):
    if local_dir is None and efficiency_dir is None:
        raise ValueError("At least one completed diagnostic directory is required")
    plt = None
    if plots:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError(
                "Optional plots require matplotlib; install it or use plots=False. No report files were written."
            ) from exc
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(p.name != "run.lock" for p in output_dir.iterdir())):
        raise FileExistsError(
            "Use a new report output directory; existing artifacts are not overwritten"
        )
    sources, tables, local_rows, stages, budgets = [], {}, [], [], []
    provenance = {}
    if local_dir is not None:
        root = Path(local_dir).resolve()
        summary = _read(root / "local_summary.json", sources)
        if summary.get("completed") is not True:
            raise ValueError("Local diagnostics are not complete")
        states = []
        for name in summary["state_results"]:
            path = (root / name).resolve()
            if path.parent != root:
                raise ValueError("State result path escapes local diagnostic directory")
            state = _read(path, sources)
            if state.get("run_identity") != summary["run_identity"]:
                raise ValueError("Local state identity differs from summary")
            states.append(state)
        if len(states) != summary["state_count"] or not states:
            raise ValueError("Incomplete local state list")
        local_rows, components, stages = _local_tables(summary, states)
        tables.update(
            {
                "local_states.csv": local_rows,
                "local_components.csv": components,
                "local_stages.csv": stages,
            }
        )
        provenance["local"] = {
            "run_identity": summary["run_identity"],
            "provenance": summary.get("provenance"),
            "scope": summary.get("scope"),
            "stage_definition": summary.get("stage_definition"),
        }
    if efficiency_dir is not None:
        summary = _read(Path(efficiency_dir) / "summary.json", sources)
        if summary.get("completed") is not True:
            raise ValueError(
                "Efficiency diagnostics are not complete; pilot-only output is insufficient"
            )
        overview, budgets = _efficiency_tables(summary)
        tables.update({"efficiency_overview.csv": overview, "efficiency_budgets.csv": budgets})
        provenance["efficiency"] = {
            key: summary.get(key)
            for key in (
                "run_id",
                "metadata",
                "checkpoint_adapter_sha256",
                "prompt_distribution",
                "reward_function",
                "reference",
                "cost_limitations",
                "numerical_B",
            )
        }
    if any(not rows for rows in tables.values()):
        raise ValueError("Expected nonempty completed diagnostic tables")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        _csv(output_dir / name, rows, list(dict.fromkeys(k for row in rows for k in row)))
    plot_files = _plots(plt, output_dir, local_rows, stages, budgets) if plots else []
    local_checkpoint = (
        (provenance.get("local", {}).get("provenance") or {}).get("metadata") or {}
    ).get("adapter_sha256")
    efficiency_checkpoint = provenance.get("efficiency", {}).get("checkpoint_adapter_sha256")
    checkpoint_status = (
        (
            "verified_same"
            if local_checkpoint == efficiency_checkpoint
            else "different_checkpoints_not_jointly_comparable"
        )
        if local_checkpoint and efficiency_checkpoint
        else "not_verified_or_only_one_analysis"
    )
    result = {
        "schema": 1,
        "completed": True,
        "tables": list(tables),
        "plots": plot_files,
        "shared_checkpoint_status": checkpoint_status,
        "source_files": sources,
        "provenance": provenance,
        "notes": [
            "Conditional local stage averages are not total rollout variance or an occupancy-weighted population estimate.",
            "Probability-identity estimates use finite numerical quadrature and are approximate.",
            "Component second moments include correlated and signed cross contributions.",
            "Signed MSE estimates, including negative values, are preserved. Invalid/censored budgets are listed explicitly.",
            "Figures and tables only summarize supplied completed diagnostics; no model or GPU experiments are executed by this report.",
        ],
    }
    (output_dir / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
