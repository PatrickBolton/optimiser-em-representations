import pytest
import torch

from src.lion import Lion
from src.muon import SingleDeviceMuonWithAuxAdam


def muon(params, lr=0.1, weight_decay=0.0):
    return SingleDeviceMuonWithAuxAdam(
        [{"params": params, "lr": lr, "momentum": 0.95, "weight_decay": weight_decay, "use_muon": True}])


def one_step_change(optimizer_fn, start, grad):
    p = torch.nn.Parameter(start.clone())
    p.grad = grad.clone()
    optimizer_fn([p]).step()
    return p.detach() - start


def test_lion_by_hand():
    """Two steps worked out by hand, with lr 0.1 and betas (0.9, 0.99)."""
    p = torch.nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))
    opt = Lion([p], lr=0.1)

    p.grad = torch.tensor([2.0, -3.0, 0.0])
    opt.step()  # m = 0, so the update is sign(g); a zero gradient gives no movement
    assert torch.allclose(p, torch.tensor([0.9, 1.1, 1.0]))
    assert torch.allclose(opt.state[p]["momentum"], torch.tensor([0.02, -0.03, 0.0]))

    # Entry 0: 0.9 * 0.02 + 0.1 * (-0.1) = +0.008, so the old momentum still wins over the new gradient.
    # Entry 1: 0.9 * (-0.03) + 0.1 * 1.0 = +0.073, so the new gradient wins.
    p.grad = torch.tensor([-0.1, 1.0, -5.0])
    opt.step()
    assert torch.allclose(p, torch.tensor([0.8, 1.0, 1.1]))
    assert torch.allclose(opt.state[p]["momentum"], torch.tensor([0.0188, -0.0197, -0.05]))


def test_lion_updates_weights_before_momentum():
    """A case where the two orders give opposite signs: m = -1, g = 8.95.
    Weights first (right): 0.9 * (-1) + 0.1 * 8.95 = -0.005, so p goes up.
    Momentum first (wrong): m = -0.9005, then 0.9 * m + 0.1 * 8.95 = +0.085, so p would go down."""
    p = torch.nn.Parameter(torch.tensor([0.0]))
    opt = Lion([p], lr=1.0)
    opt.state[p]["momentum"] = torch.tensor([-1.0])
    p.grad = torch.tensor([8.95])
    opt.step()
    assert p.item() == 1.0


def test_lion_weight_decay():
    p = torch.nn.Parameter(torch.tensor([2.0]))
    p.grad = torch.tensor([0.0])
    Lion([p], lr=0.1, weight_decay=0.5).step()
    assert p.item() == pytest.approx(2.0 * (1 - 0.1 * 0.5))


def test_muon_flattens_the_spectrum():
    """The gradient's singular values span a factor 10; those of the update are all close to 1
    (Muon's approximation puts them roughly between 0.5 and 1.5, not exactly at 1)."""
    torch.manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(8, 8))
    V, _ = torch.linalg.qr(torch.randn(50, 8))
    grad = U @ torch.diag(torch.linspace(1.0, 0.1, 8)) @ V.T
    change = one_step_change(lambda p: muon(p, lr=1.0), torch.zeros(8, 50), grad)
    s = torch.linalg.svdvals(change)
    assert s.min() > 0.5 and s.max() < 1.5
    assert (change * grad).sum() < 0  # it moves against the gradient


def test_muon_step_does_not_depend_on_gradient_size():
    torch.manual_seed(0)
    grad = torch.randn(8, 50)
    small = one_step_change(muon, torch.zeros(8, 50), grad * 1e-3)
    large = one_step_change(muon, torch.zeros(8, 50), grad * 1e3)
    # Gradients a million times apart give the same step up to rounding: the library does this
    # calculation in bf16, which leaves differences of a few percent.
    assert (small - large).norm() / large.norm() < 0.05


def test_muon_moves_tall_matrices_further():
    """The library multiplies updates of tall matrices by sqrt(rows / cols). LoRA B is tall (d_out x r)
    and A is wide (r x d_in), so B moves further per step than A."""
    torch.manual_seed(0)
    grad = torch.randn(8, 128)
    wide = one_step_change(muon, torch.zeros(8, 128), grad)
    tall = one_step_change(muon, torch.zeros(128, 8), grad.T)
    assert (tall.norm() / wide.norm()).item() == pytest.approx((128 / 8) ** 0.5, rel=0.02)


def test_muon_zero_gradient_and_weight_decay():
    """LoRA A has zero gradient while B = 0. That must give no movement (and no NaN), only weight decay."""
    start = torch.ones(4, 6)
    assert torch.equal(one_step_change(muon, start, torch.zeros(4, 6)), torch.zeros(4, 6))
    change = one_step_change(lambda p: muon(p, lr=0.1, weight_decay=0.5), start, torch.zeros(4, 6))
    assert torch.allclose(change, torch.full((4, 6), -0.05))
