import os, sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.chiral_se3_gt import ChiralSE3GraphTransformer


def _proper_rotations(batch: int, device: str = "cpu") -> torch.Tensor:
    A = torch.randn(batch, 3, 3, device=device)
    Q, R = torch.linalg.qr(A)
    d = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    d[d == 0] = 1.0
    Q = Q * d.unsqueeze(-2)
    neg = torch.linalg.det(Q) < 0
    Q[neg, :, 0] *= -1.0
    return Q


@pytest.mark.parametrize(
    "num_beads,nf,n_layers,multiscale,expected_params",
    [
        (5, 96, 2, False, 521400),
        (10, 64, 3, False, 551928),
        (10, 64, 3, True, 556293),
    ],
)
def test_parameter_counts(num_beads, nf, n_layers, multiscale, expected_params):
    m = ChiralSE3GraphTransformer(num_beads, nf, n_layers=n_layers, multiscale=multiscale)
    assert sum(p.numel() for p in m.parameters()) == expected_params


@pytest.mark.parametrize("multiscale", [False, True])
def test_so3_equivariance_translation_and_torque(multiscale):
    torch.manual_seed(42)
    B, N = 8, 5
    m = ChiralSE3GraphTransformer(N, 96, n_layers=2, multiscale=multiscale)
    x = torch.randn(B, N, 3)
    h = torch.eye(N)
    t = torch.full((B,), 0.02)

    m.eval()
    f0 = m(x, h, t).detach()

    # Exact translation invariance
    shift = torch.tensor([12.5, -7.25, 31.0]).view(1, 1, 3)
    f_sh = m(x + shift, h, t).detach()
    assert ((f_sh - f0).norm() / f0.norm()).item() < 1e-4

    # Net force and torque in eval mode
    assert f0.sum(dim=1).norm(dim=-1).max().item() < 1e-5
    x0 = x - x.mean(dim=1, keepdim=True)
    assert torch.linalg.cross(x0, f0, dim=-1).sum(dim=1).norm(dim=-1).max().item() < 1e-5

    # SO(3) rotational equivariance across 10 random proper rotations
    for _ in range(10):
        R = _proper_rotations(B)
        xR = torch.einsum("b i j, b n j -> b n i", R, x)
        fR = m(xR, h, t).detach()
        Rf0 = torch.einsum("b i j, b n j -> b n i", R, f0)
        rse = ((fR - Rf0).norm(dim=(-1, -2)) / (f0.norm(dim=(-1, -2)) + 1e-12)).mean().item()
        assert rse < 1e-4


def test_all_t_chirality_and_o3_ablation():
    torch.manual_seed(0)
    B, N = 8, 5
    x = torch.randn(B, N, 3)
    h = torch.eye(N)
    xm = x.clone()
    xm[..., 2] *= -1.0

    m_chiral = ChiralSE3GraphTransformer(N, 64, n_layers=2, ablation=None).eval()
    m_o3 = ChiralSE3GraphTransformer(N, 64, n_layers=2, ablation="wo_chirality_o3").eval()

    for tv in [0.02, 0.60]:
        t = torch.full((B,), tv)
        f1 = m_chiral(x, h, t).detach()
        f2 = m_chiral(xm, h, t).detach()
        f1r = f1.clone()
        f1r[..., 2] *= -1.0
        gap_chiral = ((f2 - f1r).norm() / f1.norm()).item()
        assert gap_chiral > 0.02, f"Expected active chirality at t={tv}, got {gap_chiral}"

        g1 = m_o3(x, h, t).detach()
        g2 = m_o3(xm, h, t).detach()
        g1r = g1.clone()
        g1r[..., 2] *= -1.0
        gap_o3 = ((g2 - g1r).norm() / g1.norm()).item()
        assert gap_o3 < 1e-5, f"O(3) ablation should be reflection-equivariant, got {gap_o3}"


def test_conservative_fd_and_c2_hessian():
    torch.manual_seed(7)
    B, N = 4, 10
    m = ChiralSE3GraphTransformer(N, 64, n_layers=3, multiscale=True)
    x = torch.randn(B, N, 3)
    x = (x - x.mean(dim=1, keepdim=True)).requires_grad_(True)
    h = torch.eye(N)
    t = torch.full((B,), 0.02)

    m.train()
    f = m(x, h, t)
    u = torch.randn_like(f)
    hvp = torch.autograd.grad((f * u).sum(), x)[0]
    assert torch.isfinite(hvp).all()

    m.eval()
    v = torch.randn(B, N, 3)
    v = v - v.mean(dim=1, keepdim=True)
    v = v / (v.norm(dim=(-1, -2), keepdim=True) + 1e-12)
    f_ev = m(x.detach(), h, t).detach()
    df = -(f_ev * v).sum(dim=(-1, -2))
    eps = 1e-2
    ep = m((x.detach() + eps * v), h, t, return_energy=True).sum(dim=(1, 2)).detach()
    em = m((x.detach() - eps * v), h, t, return_energy=True).sum(dim=(1, 2)).detach()
    fd = (ep - em) / (2.0 * eps)
    rel = ((fd - df).norm() / (df.norm() + 1e-12)).item()
    assert rel < 5e-3
