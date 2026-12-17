"""Action log probabilities and CPU FP64 scores on the frozen token support.

A integrates selection order, B also integrates discarded token proposals,
and C uses state-only selection rates. Only B can need numerical integration.
Tail bounds cover truncation in real arithmetic. Interior convergence checks
are empirical, and a failed recovery stops the update.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import itertools
import json
import logging
import math
import time

import numpy as np
import torch

from rb_diffusion_rl.policy.sampling import token_logp_and_rates

_recovery_stats = {}
logger = logging.getLogger(__name__)


def score_gradient(values: torch.Tensor, y, order, method, sampler, args):
    """Return log probability, its gradient w.r.t. the logits, and convergence data.

    The independent leaf protects the caller's tensor and model graph. Replay
    applies the returned score to the live LoRA graph in policy_gradient.py.
    """
    if (
        not isinstance(values, torch.Tensor)
        or values.dtype != torch.float64
        or values.device.type != "cpu"
    ):
        raise TypeError("score_gradient requires a CPU float64 Tensor")
    start = time.perf_counter()
    z = values.detach().clone().requires_grad_(True)
    kw = {
        "temperature": args["temperature"],
        "select_temp": args["selection_temperature"],
        "state_only": sampler == "state_only",
    }
    audit = {
        "nodes": 0,
        "checks": 0,
        "logp_difference": 0.0,
        "score_max_abs_difference": 0.0,
        "score_relative_l2_difference": 0.0,
    }
    if method == "order_only":
        v = selection_order_marginalized_logp(z, y, order, **kw)
        g = torch.autograd.grad(v, z)[0]
    elif method == "retained":
        # C has an exact PL sum. When all positions are selected, the
        # selection probability is one for both policies.
        if sampler == "state_only" or len(order) == len(y):
            v = retained_logp(z, y, order, nodes=args["quadrature_nodes"], **kw)
            g = torch.autograd.grad(v, z)[0]
        else:
            v, g, audit = _adaptive_quadrature(z, y, order, args, kw, audit, start)
    else:
        raise ValueError(method)
    if not torch.isfinite(v) or not torch.isfinite(g).all():
        raise FloatingPointError("Nonfinite action log probability or score")
    if float(v.detach()) > 1e-8:
        raise RuntimeError("Action log probability is positive")
    if float(g.sum(-1).abs().max()) > 1e-7:
        raise RuntimeError("Score does not obey logit shift invariance")
    audit["seconds"] = time.perf_counter() - start
    return float(v.detach()), g.detach(), audit


def selection_order_marginalized_logp(logits, y, order, temperature, select_temp, state_only=False):
    """For candidate rates (A), keep all proposals but sum over selection orderings."""
    lq, lr = token_logp_and_rates(logits, temperature, select_temp, state_only)
    ix = torch.arange(len(y))
    U = tuple(sorted(order))
    if len(U) > 6:
        raise ValueError("Exact order sum is limited to k<=6.")
    sel = torch.logsumexp(
        torch.stack([ordered_selection_logp(lr[ix, y], o) for o in itertools.permutations(U)]), 0
    )
    return lq[ix, y].sum() + sel


def retained_logp(logits, y, order, nodes, temperature, select_temp, state_only=False):
    """Log probability of only the selected set and its committed tokens.

    B integrates over the maximum selected exponential variate and sums out
    each discarded proposal inside its survival term. C uses an exact PL sum.
    """
    lq, lr = token_logp_and_rates(logits, temperature, select_temp, state_only)
    m = logits.shape[0]
    U = tuple(sorted(order))
    O = [j for j in range(m) if j not in U]
    retained_token_logp = torch.stack([lq[i, y[i]] for i in U]).sum()
    if not O:  # No outside competitors, so the selected set is certain.
        return retained_token_logp
    if state_only:
        return retained_token_logp + torch.logsumexp(
            torch.stack([ordered_selection_logp(lr[:, 0], o) for o in itertools.permutations(U)]), 0
        )
    # Parameter-independent-at-this-evaluation substitution. Any positive scale
    # gives the same exact integral. Detaching avoids numerical scale derivatives.
    sel = torch.stack([lr[i, y[i]].exp() for i in U])
    scale = sel.detach().min().clamp_min(1e-150)
    u, w = _quad(nodes)
    u = u.to(logits)
    w = w.to(logits)
    t = u / (1 - u) / scale
    log_jac = -2 * torch.log1p(-u) - torch.log(scale)
    a = sel[:, None] * t[None, :]
    logcdf = torch.log(-torch.expm1(-a))
    terms = []
    for i in range(len(U)):
        others = [j for j in range(len(U)) if j != i]
        z = sel[i].log() - a[i]
        if others:
            z = z + logcdf[others].sum(0)
        terms.append(z)
    logdens = torch.logsumexp(torch.stack(terms), 0)
    # Batch independent outside terms on CPU, retaining the original left-to-right
    # summation order. Limit each [outside, support, nodes] FP64 array to 8 MiB.
    if logits.device.type == "cpu" and len(O) * logits.size(1) * nodes <= 1_048_576:
        survival = torch.logsumexp(
            lq[O, :, None] - lr[O, :, None].exp() * t[None, None, :], dim=1
        )
        logout = survival.cumsum(dim=0)[-1]
    else:
        logout = logits.new_zeros(t.shape)
        for j in O:
            logout = logout + torch.logsumexp(lq[j, :, None] - lr[j, :, None].exp() * t[None, :], dim=0)
    return retained_token_logp + torch.logsumexp(w.log() + log_jac + logdens + logout, dim=0)


def latent_logp(logits, y, order, temperature, select_temp, state_only=False):
    """Joint log probability of every token proposal and the ordered selection."""
    lq, lr = token_logp_and_rates(logits, temperature, select_temp, state_only)
    ix = torch.arange(len(y))
    return lq[ix, y].sum() + ordered_selection_logp(lr[ix, y], order)


def ordered_selection_logp(logrates, order):
    """Log probability of one ordered PL prefix, removing each chosen position."""
    remaining = list(range(len(logrates)))
    out = logrates.new_zeros(())
    for i in order:
        out = out + logrates[i] - torch.logsumexp(logrates[remaining], 0)
        remaining.remove(i)
    return out


@lru_cache(maxsize=16)
def _quad(n: int):
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.as_tensor((x + 1) / 2, dtype=torch.float64), torch.as_tensor(
        w / 2, dtype=torch.float64
    )


def _adaptive_quadrature(z, y, order, args, kw, audit, start):
    """Double the node count until both logp and score pass, or run recovery."""
    nodes = int(args["quadrature_nodes"])
    previous = None
    while nodes <= args["max_quadrature_nodes"]:
        v = retained_logp(z, y, order, nodes=nodes, **kw)
        g = torch.autograd.grad(v, z)[0]
        current = (float(v.detach()), g.detach(), {})
        if previous is not None:
            audit.update(nodes=nodes, checks=audit["checks"] + 1)
            audit.update(_difference(previous, current))
            if _passes(audit, args):
                return v, g, audit
        previous = current
        nodes *= 2

    primary = dict(audit, upper_logp=float(v.detach()))
    event = {
        "shape": list(z.shape),
        "selected_positions": [int(i) for i in order],
        "selected_tokens": [int(y[i]) for i in order],
        "logit_min": float(z.detach().min()),
        "logit_max": float(z.detach().max()),
        "primary": primary,
    }
    try:
        value, g, audit = rescue(z.detach(), y, order, args)
    except Exception as exc:
        logger.error(
            "quadrature_rescue %s",
            json.dumps(dict(event, status="failed", error=str(exc))),
        )
        raise QuadratureRecoveryError(
            f"Numerical recovery failed; no update or sample skip allowed. {exc}"
        ) from exc
    logger.warning(
        "quadrature_rescue %s",
        json.dumps({
            **event,
            "status": "recovered",
            "logp": value,
            "score_l2": float(g.norm()),
            "correction": _difference(current, (value, g, {})),
            "rescue": audit,
        }),
    )
    v = z.new_tensor(value)
    audit["primary_last_comparison"] = primary
    if _recovery_stats:
        _recovery_stats["quadrature_recovery_calls"] += 1
        _recovery_stats["quadrature_recovery_seconds"] += time.perf_counter() - start
    return v, g, audit


def _difference(first, second):
    v, g, _ = first
    w, h, _ = second
    return {
        "logp_difference": abs(w - v),
        "score_max_abs_difference": float((h - g).abs().max()),
        "score_relative_l2_difference": float((h - g).norm() / (h.norm() + 1e-14)),
    }


def _passes(d, args, factor=1.0):
    return d["logp_difference"] <= factor * args["quadrature_logp_tolerance"] and (
        d["score_max_abs_difference"] <= factor * args["quadrature_score_abs_tolerance"]
        or d["score_relative_l2_difference"] <= factor * args["quadrature_score_rel_tolerance"]
    )


@dataclass(frozen=True)
class RescueLimits:
    max_log_panels: int = 2048
    max_nodes_per_evaluation: int = 65536
    chunk_nodes: int = 128
    max_refinements: int = 4
    max_log_rate_range: float = 600.0


class QuadratureRecoveryError(RuntimeError):
    pass


@lru_cache(maxsize=8)
def _legendre(degree):
    if not 1 <= degree <= 64:
        raise ValueError("Rescue uses small-degree composite rules only")
    return np.polynomial.legendre.leggauss(degree)


def _tail_bounds(lo, hi, log_b, log_lower, T, Ts, k, dimension):
    # f(t)=density(max selected exponential variates)*prod competitor survivals.
    # Per-logit derivative envelope <= [1/T + C(1+t)] f_envelope,
    # with C=1/(T*Ts) and normalized max rate <=1.
    C = 1.0 / (T * Ts)
    Q = 1.0 / T
    log_low = sum(log_b) + k * lo
    tl = math.exp(lo)
    log_low_n = log_low + math.log(Q + C * (1 + tl))
    upp = []
    upp_n = []
    for lb in log_b:
        a = math.exp(lb + hi)
        upp.append(-a)
        log_coeff = float(np.logaddexp.reduce([math.log(Q + C), math.log(C) + hi, math.log(C) - lb]))
        upp_n.append(-a + log_coeff)
    log_p = float(np.logaddexp.reduce([log_low, *upp]))
    log_n = float(np.logaddexp.reduce([log_low_n, *upp_n]))
    p = math.exp(log_p - log_lower) if log_p - log_lower < 700 else math.inf
    n = math.exp(log_n - log_lower) if log_n - log_lower < 700 else math.inf
    # Exact full selection score is bounded by 2/T+2*k*C per coordinate:
    # complete joint score bounded by 1/T+2*k*C, then remove selected-token prefix.
    G = 2 * Q + 2 * k * C
    ab = (n + G * p) / (1 - p) if p < 1 else math.inf
    return {
        "tail_probability_relative_upper_bound": p,
        "tail_logp_upper_bound": -math.log1p(-p) if p < 1 else math.inf,
        "tail_score_abs_upper_bound": ab,
        "tail_score_l2_upper_bound": math.sqrt(dimension) * ab,
        "lower_limit_log_t": lo,
        "upper_limit_log_t": hi,
        "selection_probability_log_lower_bound": log_lower,
        "bound_scope": "real-arithmetic truncation only; not a certified interior quadrature bound",
    }


def logtime_logp_score(values, y, order, args, lo, hi, panel_width, degree, limits=RescueLimits()):
    """Chunked differentiable composite Gauss-Legendre, x=log(t), dt=e^x dx.

    Scale, mesh and integration bounds are held fixed during this evaluation;
    the integrand differentiates BOTH q and candidate-dependent rates.
    Chunk contributions are combined by their normalized integral masses.
    """
    vals = torch.as_tensor(values, dtype=torch.float64).detach()
    m, K = vals.shape
    U = tuple(sorted(order))
    O = [j for j in range(m) if j not in U]
    panels = max(1, math.ceil((hi - lo) / panel_width))
    nodes = panels * degree
    if panels > limits.max_log_panels or nodes > limits.max_nodes_per_evaluation:
        raise QuadratureRecoveryError("Rescue computation cap reached; no tolerance was relaxed")
    xi, wi = _legendre(degree)
    edges = np.linspace(lo, hi, panels + 1)
    center = (edges[:-1] + edges[1:]) / 2
    half = (edges[1:] - edges[:-1]) / 2
    xs = (center[:, None] + half[:, None] * xi[None, :]).reshape(-1)
    lw = np.log((half[:, None] * wi[None, :]).reshape(-1))
    total = -math.inf
    g_total = torch.zeros((m, K), dtype=torch.float64)
    # Every chunk builds a fresh graph on the same leaf. autograd.grad
    # returns its own derivative and never accumulates gradients in z.grad.
    z = vals.clone().requires_grad_(True)
    for start in range(0, nodes, limits.chunk_nodes):
        lq, lr = token_logp_and_rates(z, args["temperature"], args["selection_temperature"], False)
        x = torch.from_numpy(xs[start : start + limits.chunk_nodes])
        weights = torch.from_numpy(lw[start : start + limits.chunk_nodes])
        selected = torch.stack([lr[i, y[i]] for i in U])
        loga = selected[:, None] + x[None, :]
        a = torch.exp(loga)
        cdf = torch.log(-torch.expm1(-a))
        terms = []
        for i in range(len(U)):
            others = [j for j in range(len(U)) if j != i]
            term = selected[i] - a[i]
            if others:
                term = term + cdf[others].sum(0)
            terms.append(term)
        log_density = torch.logsumexp(torch.stack(terms), 0)
        survival = torch.zeros_like(x)
        for j in O:
            survival = survival + torch.logsumexp(
                lq[j, :, None] - torch.exp(lr[j, :, None] + x[None, :]), 0
            )
        li = torch.logsumexp(weights + x + log_density + survival, 0)
        gi = torch.autograd.grad(li, z)[0].detach()
        value = float(li.detach())
        if not math.isfinite(value) or not torch.isfinite(gi).all():
            raise QuadratureRecoveryError(
                "Nonfinite rescue integrand or derivative; refusing update"
            )
        combined = float(np.logaddexp(total, value))
        g_total = math.exp(total - combined) * g_total + math.exp(value - combined) * gi
        total = combined
    lq, _ = token_logp_and_rates(z, args["temperature"], args["selection_temperature"], False)
    prefix = torch.stack([lq[i, y[i]] for i in U]).sum()
    prefix_score = torch.autograd.grad(prefix, z)[0].detach()
    return (
        float(prefix.detach()) + total,
        g_total + prefix_score,
        {
            "nodes": nodes,
            "panels": panels,
            "degree": degree,
            "panel_width": panel_width,
            "log_selection_integral": total,
            "lo": lo,
            "hi": hi,
        },
    )


def rescue(values, y, order, args, limits=RescueLimits()):
    start = time.perf_counter()
    z = torch.as_tensor(values, dtype=torch.float64).detach()
    _, lr = token_logp_and_rates(z, args["temperature"], args["selection_temperature"], False)
    m = z.shape[0]
    U = tuple(sorted(order))
    O = [j for j in range(m) if j not in U]
    if not O:
        raise ValueError("No discarded candidates: use existing exact branch")
    if len(set(U)) != len(U) or not U or min(U) < 0 or max(U) >= m:
        raise ValueError("Invalid selected positions")
    b = [float(lr[i, y[i]]) for i in U]
    # Worst outside total rate gives a rigorous lower bound on event probability.
    outside_max = torch.logsumexp(torch.stack([lr[j].max() for j in O]), 0)
    logs = torch.tensor(b + [float(outside_max)], dtype=torch.float64)
    lower = float(
        torch.logsumexp(
            torch.stack(
                [ordered_selection_logp(logs, o) for o in itertools.permutations(range(len(U)))]
            ),
            0,
        )
    )
    if not torch.isfinite(z).all() or not torch.isfinite(lr).all():
        raise QuadratureRecoveryError("Nonfinite input/rate")
    if float(lr.min()) < -limits.max_log_rate_range:
        raise QuadratureRecoveryError(
            "Rate range beyond validated rescue envelope; saved action needed"
        )
    tol = min(float(args["quadrature_logp_tolerance"]), float(args["quadrature_score_abs_tolerance"]))
    if tol <= 0:
        raise ValueError("Tolerances must be positive")
    target = tol / 128
    lo = (lower + math.log(target) - sum(b)) / len(U)
    hi = math.log(max(2.0, math.log(len(U)) - lower - math.log(target))) - min(b)
    for _ in range(32):
        tail = _tail_bounds(
            lo,
            hi,
            b,
            lower,
            args["temperature"],
            args["selection_temperature"],
            len(U),
            z.numel(),
        )
        if (
            tail["tail_logp_upper_bound"] <= args["quadrature_logp_tolerance"] / 16
            and tail["tail_score_abs_upper_bound"] <= args["quadrature_score_abs_tolerance"] / 16
        ):
            break
        lo -= 2.0
        hi += 0.5
    else:
        raise QuadratureRecoveryError("Tail bounds did not meet original tolerances")
    if lo < -690 - float(lr.min()) or hi > 650:
        raise QuadratureRecoveryError("Transformed interval outside validated FP64 envelope")
    history = []
    previous = None
    # Two successive passing refinements; use only modest-degree polynomials.
    consecutive = 0
    totalnodes = 0
    schedules = [(1.0, 16), (1.0, 32), (0.5, 32), (0.5, 64), (0.25, 64)]
    for width, degree in schedules[: limits.max_refinements + 1]:
        current = logtime_logp_score(values, y, order, args, lo, hi, width, degree, limits)
        totalnodes += current[2]["nodes"]
        item = dict(current[2], value=current[0])
        if previous is not None:
            d = _difference(previous, current)
            item.update(d)
            # Strictly STRONGER inner convergence than the original acceptance.
            if _passes(d, args, 0.25):
                consecutive += 1
            else:
                consecutive = 0
        history.append(item)
        if consecutive >= 2:
            # Separate expanded-window and nonmatching-panel check; no new model forward.
            check = logtime_logp_score(
                values, y, order, args, lo - 1.25, hi + 0.75, width, degree, limits
            )
            totalnodes += check[2]["nodes"]
            d = _difference(current, check)
            history.append(dict(check[2], value=check[0], check="expanded-window", **d))
            if _passes(d, args, 0.25):
                v, g, _ = check
                if not math.isfinite(v) or not torch.isfinite(g).all() or v > 1e-8:
                    raise QuadratureRecoveryError("Invalid rescued probability/gradient")
                if float(g.sum(-1).abs().max()) > 1e-7:
                    raise QuadratureRecoveryError("Rescue violates logit shift invariance")
                audit = {
                    "backend": "logtime_composite_gauss_legendre_v1",
                    "rescued": True,
                    "nodes": check[2]["nodes"],
                    "checks": len(history) - 1,
                    "total_integrand_nodes": totalnodes,
                    "max_quadrature_nodes": args["max_quadrature_nodes"],
                    "tolerances_unchanged": True,
                    "history": history,
                    "tail_bounds": tail,
                    "limits": asdict(limits),
                    "seconds": time.perf_counter() - start,
                    **d,
                }
                return v, g, audit
            consecutive = 0
        previous = current
    raise QuadratureRecoveryError(
        "Log-time refinements failed ORIGINAL tolerances; no trajectory dropped. "
        + json.dumps(history)
    )


def reset_quadrature_stats():
    _recovery_stats.update(quadrature_recovery_calls=0, quadrature_recovery_seconds=0.0)


def get_quadrature_stats():
    return dict(_recovery_stats)
