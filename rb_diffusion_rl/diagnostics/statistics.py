"""Paired GROUP-level statistics; no false precision for zero/informative-single groups."""

from __future__ import annotations
import numpy as np


def trace_from_gram(K):
    n = len(K)
    if n < 2:
        raise ValueError("At least two independent groups")
    return max(0.0, float((np.trace(K) - K.sum() / n) / (n - 1)))



def statistics_from_grams(K, L, C, bootstrap=2000, seed=20261102, include_intervals=False):
    K, L, C = map(lambda a: np.asarray(a, dtype=np.float64), (K, L, C))
    n = len(K)
    vx, vy = trace_from_gram(K), trace_from_gram(L)
    D = K + L - C - C.T
    vd = trace_from_gram(D)
    mx2 = max(0.0, float(K.sum() / n**2))
    my2 = max(0.0, float(L.sum() / n**2))
    dot = float(C.sum() / n**2)
    diff2 = max(0.0, mx2 + my2 - 2 * dot)
    nonzero = int(np.count_nonzero(np.maximum(np.diag(K), np.diag(L)) > 1e-24))
    frac = 1 - vy / vx if vx > 1e-24 else None
    rng = np.random.default_rng(seed)
    ratios, diffs, variances = [], [], []
    invalid = 0
    for _ in range(bootstrap):
        ix = rng.integers(n, size=n)
        a = trace_from_gram(K[np.ix_(ix, ix)])
        b = trace_from_gram(L[np.ix_(ix, ix)])
        if include_intervals:
            variances.append((a, b))
            d = D[np.ix_(ix, ix)]
            diffs.append(float(np.sqrt(max(0.0, d.sum() / n**2))))
        if a <= 1e-24:
            invalid += 1
        else:
            ratios.append(1 - b / a)
    ci = np.quantile(ratios, [0.025, 0.975]).tolist() if ratios and nonzero >= 2 else None
    result = {
        "independent_group_count": n,
        "groups_with_nonzero_parameter_gradient": nonzero,
        "zero_gradient_groups_retained": n - nonzero,
        "order_only_covariance_trace": vx,
        "retained_covariance_trace": vy,
        "fractional_variance_reduction": frac,
        "paired_bootstrap_percentile_interval_95_exploratory": ci,
        "bootstrap_invalid_denominator_count": invalid,
        "bootstrap_total": bootstrap,
        "uncertainty_status": (
            "insufficient_nonzero_groups"
            if nonzero < 2
            else (
                "exploratory_small_n_not_confirmatory"
                if n < 30
                else "paired_group_bootstrap_descriptive"
            )
        ),
        "order_only_mean_gradient_norm": float(np.sqrt(mx2)),
        "retained_mean_gradient_norm": float(np.sqrt(my2)),
        "paired_mean_gradient_difference_norm": float(np.sqrt(diff2)),
        "paired_mean_difference_sampling_noise_rms_estimate": float(np.sqrt(vd / n)),
        "mean_gradient_cosine": dot / np.sqrt(mx2 * my2) if mx2 * my2 > 1e-30 else None,
        "paired_difference_covariance_trace": vd,
        "interpretation": "Paired independent groups at one fixed prompt/checkpoint. No significance/success label. Mean differences are finite-sample diagnostics, not a proof of bias/unbiasedness.",
    }

    if include_intervals:
        invalid = invalid / bootstrap
        result["bootstrap_invalid_denominator_fraction"] = invalid
        if result["groups_with_nonzero_parameter_gradient"] < 2 or invalid > 0.10:
            result["paired_bootstrap_percentile_interval_95_exploratory"] = None
            result["uncertainty_status"] = (
                "unstable_or_degenerate; ratio CI withheld; retain ALL zero groups"
            )
        result["mean_difference_norm_bootstrap95_descriptive"] = np.quantile(
            diffs, [0.025, 0.975]
        ).tolist()
        result["order_trace_bootstrap95_descriptive"] = np.quantile(np.asarray(variances)[:, 0], [0.025, 0.975]).tolist()
        result["retained_trace_bootstrap95_descriptive"] = np.quantile(np.asarray(variances)[:, 1], [0.025, 0.975]).tolist()
        result["mean_difference_note"] = (
            "Norm CI is descriptive, biased upward, NOT a null test or proof of bias. RMS is not a p-value."
        )
    return result


def paired(K, L, C, bootstrap=2000, seed=17):
    K, L, C = [np.asarray(x, dtype=np.float64) for x in (K, L, C)]
    if (
        K.ndim != 2
        or K.shape[0] < 2
        or K.shape != L.shape
        or K.shape != C.shape
        or K.shape[0] != K.shape[1]
    ):
        raise ValueError("Paired square Gram matrices required")
    if not all(np.isfinite(x).all() for x in (K, L, C)):
        raise ValueError("Nonfinite Gram")
    return statistics_from_grams(K, L, C, bootstrap, seed, include_intervals=True)


def directional(x, y, bootstrap=2000, seed=17):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or len(x) < 2:
        raise ValueError("paired scalar samples")
    d = y - x
    rng = np.random.default_rng(seed)
    means = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(bootstrap)]
    return dict(
        order_variance=float(x.var(ddof=1)),
        retained_variance=float(y.var(ddof=1)),
        mean_difference=float(d.mean()),
        difference_mean_se=float(d.std(ddof=1) / np.sqrt(len(d))),
        paired_difference_mean_bootstrap95=np.quantile(means, [0.025, 0.975]).tolist(),
        note="Pre-specified random direction; no cherry-picking or multiple-test significance claim",
    )
