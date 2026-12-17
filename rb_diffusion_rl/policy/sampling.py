"""Frozen token support, token proposals, and Plackett–Luce position sampling.

The sampler consumes one multinomial draw per active position, then one vector
of uniforms for the Gumbel ranking. Keep this order when reproducing a run.
"""

from __future__ import annotations
import torch


def token_logp_and_rates(
    logits: torch.Tensor,
    temperature: float,
    select_temp: float,
    state_only: bool = False,
):
    """Return token log probabilities and PL log rates on an (active, support) grid.

    Candidate rates depend on the proposed token. State-only rates use each
    position's maximum token probability, so every token at that position shares
    one rate. The common detached shift keeps rates numerically well scaled.
    """

    logp = torch.log_softmax(logits / temperature, dim=-1)
    if state_only:
        log_rates = logp.max(-1, keepdim=True).values.expand_as(logp) / select_temp
    else:
        log_rates = logp / select_temp
    # All rates may be rescaled by one common constant without changing ranks.
    log_rates = log_rates - log_rates.detach().max()
    return logp, log_rates


def sample_action(logits, num_tokens, generator, temperature, select_temp, state_only=False):
    """Draw all token proposals, then the first k positions in a PL ordering.

    Both returned lists use local indices: y indexes the frozen token support;
    order indexes the currently active positions. Vocabulary IDs are looked up
    by rollout.generate_completions only when the selected proposals are committed.
    """
    with torch.no_grad():
        logp, log_rates = token_logp_and_rates(logits, temperature, select_temp, state_only)
        y = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(-1)
        sampled_log_rates = log_rates[torch.arange(len(y)), y]
        u = torch.rand(len(y), dtype=logits.dtype, generator=generator).clamp(1e-15, 1 - 1e-15)
        order = torch.argsort(sampled_log_rates - torch.log(-torch.log(u)), descending=True)[:num_tokens]
    return y.tolist(), order.tolist()


@torch.no_grad()
def topk_candidates(logits, args, mask_id):
    """Freeze top-K non-MASK tokens per position, plus mass/gap diagnostics.

    Input is [..., active positions, full vocabulary]. Returned values, vocabulary
    IDs, retained probability mass, and cutoff gaps are detached CPU tensors.
    """
    # One private copy also protects callers that already supply FP64 logits.
    no_mask_logits = logits.to(dtype=torch.float64, copy=True)
    no_mask_logits[..., mask_id] = -torch.inf
    cand_logits, cand_ids = torch.topk(no_mask_logits, args.top_k + 1, dim=-1)
    gap = cand_logits[..., args.top_k - 1] - cand_logits[..., args.top_k]
    cand_logits, cand_ids = cand_logits[..., : args.top_k], cand_ids[..., : args.top_k]
    mass = torch.exp(
        torch.logsumexp(cand_logits / args.temperature, -1)
        - torch.logsumexp(no_mask_logits.div_(args.temperature), -1)
    )
    return cand_logits.cpu(), cand_ids.cpu(), mass.cpu(), gap.cpu()
