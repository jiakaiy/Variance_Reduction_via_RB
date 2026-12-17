#!/usr/bin/env python3
"""Read-only, NumPy-only residual audit of one saved paired R5 Gram file.

Run from the repository: python tools/audit_probe.py RUN/task_*/grams.npz
No model, checkpoint, GPU, or training access. Units are whole rollout groups.
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rb_diffusion_rl.diagnostics.statistics import paired


def centered_trace(matrix):
    """Signed trace of sample cross covariance; unlike a variance, never clamp."""
    n = len(matrix)
    return float((np.trace(matrix) - matrix.sum() / n) / (n - 1))


def audit(K, L, C, bootstrap=2000, seed=20261128, expected_groups=None):
    arrays = [np.asarray(v) for v in (K, L, C)]
    if any(v.dtype.kind not in "fiu" for v in arrays):
        raise ValueError("Real numeric Gram arrays required")
    K, L, C = [np.asarray(v, dtype=np.float64) for v in arrays]
    n = len(K) if K.ndim else 0
    if K.ndim != 2 or n < 2 or K.shape != (n, n) or L.shape != K.shape or C.shape != K.shape:
        raise ValueError("Three compatible square Grams for >=2 paired groups required")
    if not all(np.isfinite(v).all() for v in (K, L, C)):
        raise ValueError("Nonfinite Gram")
    if any(
        np.max(np.abs(v - v.T)) > 1e-10 * np.max(np.abs(v)) + np.finfo(float).tiny for v in (K, L)
    ):
        raise ValueError("Self Gram is not symmetric")
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 1:
        raise ValueError("bootstrap must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if expected_groups is not None:
        if (
            isinstance(expected_groups, bool)
            or not isinstance(expected_groups, int)
            or expected_groups < 2
        ):
            raise ValueError("expected_groups must be >=2")
        if n != expected_groups:
            raise ValueError(f"Expected {expected_groups} complete groups; Gram contains {n}")
    joint = np.block([[K, C], [C.T, L]])
    eigenvalues = np.linalg.eigvalsh((joint + joint.T) / 2)
    tolerance = 1e-9 * float(np.max(np.abs(eigenvalues))) + np.finfo(float).tiny
    if eigenvalues[0] < -tolerance:
        raise ValueError("Joint Gram is not positive semidefinite within roundoff tolerance")
    result = paired(K, L, C, bootstrap, seed)
    result["interpretation"] = (
        "Intended input: independent complete RLOO group gradients at one fixed prompt/checkpoint; intermediate retained states and actions vary. The Gram file alone cannot verify this provenance."
    )
    D = K + L - C - C.T
    cross = C - L
    va, vb, vd, cross_trace = map(centered_trace, (K, L, D, cross))
    center2 = np.diag(K) - 2 * K.mean(axis=1) + K.mean()
    total = float(center2.sum())
    top = np.argsort(center2)[::-1][: min(5, n)]
    result["residual_audit"] = {
        "residual_definition": "D_i = G_A,i - G_B,i for the same complete rollout group",
        "raw_A_trace": va,
        "raw_B_trace": vb,
        "raw_residual_trace": vd,
        "cross_trace_B_residual": cross_trace,
        "sample_trace_gap": va - vb,
        "sample_identity_rhs": vd + 2 * cross_trace,
        "sample_identity_error": va - vb - vd - 2 * cross_trace,
        "raw_residual_sample_mean_norm_squared": float(D.sum() / n**2),
        "unbiased_residual_population_mean_norm_squared_estimate": float(
            (D.sum() - np.trace(D)) / (n * (n - 1))
        ),
        "unbiased_B_population_mean_norm_squared_estimate": float(L.sum() / n**2 - vb / n),
        "joint_gram_min_eigenvalue": float(eigenvalues[0]),
        "joint_gram_roundoff_tolerance": tolerance,
        "expected_groups": expected_groups,
        "most_influential_groups_for_A_sample_variance": [
            {
                "group_index": int(i),
                "fraction_of_centered_sum_squares": float(center2[i] / total)
                if total > 0
                else None,
            }
            for i in top
        ],
    }
    leave_out = []
    if n >= 3:
        for i in range(n):
            ix = np.delete(np.arange(n), i)
            take = np.ix_(ix, ix)
            x, y = centered_trace(K[take]), centered_trace(L[take])
            leave_out.append(
                {
                    "omitted_group_index": i,
                    "A_trace": x,
                    "B_trace": y,
                    "fractional_reduction": 1 - y / x if x > 1e-24 else None,
                }
            )
    result["leave_one_group_out"] = leave_out if n >= 3 else None
    rng = np.random.default_rng(seed)
    cross_draws, gaps = [], []
    for _ in range(bootstrap):
        ix = rng.integers(n, size=n)
        take = np.ix_(ix, ix)
        cross_draws.append(centered_trace(cross[take]))
        gaps.append(centered_trace(K[take]) - centered_trace(L[take]))
    result["residual_audit"]["cross_trace_bootstrap95_descriptive"] = np.quantile(
        cross_draws, [0.025, 0.975]
    ).tolist()
    result["residual_audit"]["trace_gap_bootstrap95_descriptive"] = np.quantile(
        gaps, [0.025, 0.975]
    ).tolist()
    result["audit_scope"] = {
        "model_or_GPU_access": False,
        "checkpoint_rollout_provenance_verified": False,
        "independence_verified": False,
        "resampling_unit": "Whole independent rollout group; all zero groups retained",
        "collision_rate_available": False,
        "warning": "Grams cannot recover local states/actions or identify zero-advantage groups. Paired bootstrap is descriptive and assumes independent groups. A narrow interval or zero cross trace does not prove Rao-Blackwell correctness.",
        "mean_diagnostic": "The corrected squared-mean estimate may be negative; it is not clipped and is not an equivalence test.",
        "identity": "The sample variance decomposition is algebra, not an empirical test of the conditional-expectation theorem.",
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grams", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--expected-groups",
        type=int,
        help="Check against group_count in the original probe_identity.json",
    )
    args = parser.parse_args(argv)
    source = args.grams.resolve()
    if not source.is_file() or source.suffix.lower() != ".npz":
        raise ValueError("Input must be an existing NPZ Gram file")
    if args.out and args.out.resolve() == source:
        raise ValueError("Output must not overwrite input")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    start = time.perf_counter()
    with np.load(source, allow_pickle=False) as saved:
        if not {"order_only", "retained", "cross"}.issubset(saved.files):
            raise ValueError("Missing order_only, retained or cross Gram")
        result = audit(
            saved["order_only"],
            saved["retained"],
            saved["cross"],
            args.bootstrap,
            args.seed,
            args.expected_groups,
        )
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Input changed during read-only audit")
    result["source"] = {"path": str(source), "sha256": digest, "bytes": source.stat().st_size}
    result["audit_settings"] = {
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "expected_groups": args.expected_groups,
        "seconds": time.perf_counter() - start,
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")
    return result


if __name__ == "__main__":
    main()
