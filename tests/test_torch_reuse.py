import math

import pytest
import torch

from rb_diffusion_rl.models.lora import add_lora
from rb_diffusion_rl.runtime import flat_grad
from tests.helpers import Tiny, config


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_flat_grad_preserves_values_order_and_inputs(dtype):
    named = [
        ("z", torch.nn.Parameter(torch.ones(3, 4, dtype=dtype))),
        ("missing", torch.nn.Parameter(torch.full((2,), 7.0, dtype=dtype))),
        ("a", torch.nn.Parameter(torch.zeros(3, dtype=dtype))),
    ]
    named[0][1].grad = torch.arange(12, dtype=dtype).reshape(4, 3).t()
    named[2][1].grad = torch.tensor([-0.25, 0.5, 1.75], dtype=dtype)
    assert not named[0][1].grad.is_contiguous()
    before = [(p.detach().clone(), p.grad, None if p.grad is None else p.grad.clone())
              for _, p in named]
    rng = torch.get_rng_state().clone()
    expected = torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p))
        .detach().float().cpu().reshape(-1)
        for _, p in named
    ])

    actual = flat_grad(named)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.dtype == torch.float32 and actual.device.type == "cpu"
    assert not actual.requires_grad
    assert torch.equal(torch.get_rng_state(), rng)
    for (_, p), (value, gradient, gradient_value) in zip(named, before):
        torch.testing.assert_close(p, value, atol=0, rtol=0)
        assert p.grad is gradient and p.requires_grad
        if gradient is not None:
            torch.testing.assert_close(p.grad, gradient_value, atol=0, rtol=0)
    assert not named[0][1].grad.is_contiguous()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_add_lora_preserves_base_initialization_and_rng(dtype):
    model = Tiny().to(dtype=dtype).eval()
    args = config()
    base = [(p, p.detach().clone()) for p in model.parameters()]
    input_ids = torch.tensor([[1, 2, 3]])
    expected_logits = model(input_ids).logits.detach()
    rng = torch.get_rng_state().clone()

    named, targets = add_lora(model, args)

    assert targets == ["q_proj", "v_proj"]
    assert [name for name, _ in named] == [
        "q_proj.lora_A", "q_proj.lora_B", "v_proj.lora_A", "v_proj.lora_B"
    ]
    assert all(p.requires_grad and p.dtype == torch.float32 for _, p in named)
    assert all(not module.training for module in model.modules())
    current_ids = {id(p) for p in model.parameters()}
    for parameter, value in base:
        assert id(parameter) in current_ids and not parameter.requires_grad
        torch.testing.assert_close(parameter, value, atol=0, rtol=0)
    generator = torch.Generator().manual_seed(args.seed)
    for name in targets:
        layer = model.get_submodule(name)
        bound = 1 / math.sqrt(layer.in_features)
        expected = torch.empty_like(layer.lora_A).uniform_(-bound, bound, generator=generator)
        torch.testing.assert_close(layer.lora_A, expected, atol=0, rtol=0)
        assert layer.lora_B.count_nonzero() == 0
        assert layer.scale == args.lora_alpha / args.lora_r
    torch.testing.assert_close(model(input_ids).logits, expected_logits, atol=0, rtol=0)
    assert torch.equal(torch.get_rng_state(), rng)
