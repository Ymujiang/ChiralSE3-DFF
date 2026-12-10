import os, sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.chiral_se3_gt import ChiralSE3GraphTransformer
from models.baselines_equiv import ChiralEGNNDFF, PaiNNDFF
from dynamics.bond_wall import FlatBottomBondWall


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


def test_bond_prior_and_unprojected_conservativeness():
    torch.manual_seed(11)
    B, N = 4, 10
    m = ChiralSE3GraphTransformer(
        N, 64, n_layers=3, bond_prior=(1.18, 0.02), project_torque=False
    ).eval()
    x = torch.randn(B, N, 3)
    h = torch.eye(N)
    t = torch.full((B,), 0.01)

    f0 = m(x, h, t).detach()
    R = _proper_rotations(B)
    xR = torch.einsum("b i j, b n j -> b n i", R, x)
    fR = m(xR, h, t).detach()
    Rf0 = torch.einsum("b i j, b n j -> b n i", R, f0)
    rse = ((fR - Rf0).norm(dim=(-1, -2)) / (f0.norm(dim=(-1, -2)) + 1e-12)).mean().item()
    assert rse < 1e-4

    # Exact curl-free finite difference without inertia torque projection
    v = torch.randn(B, N, 3)
    v = v - v.mean(dim=1, keepdim=True)
    v = v / (v.norm(dim=(-1, -2), keepdim=True) + 1e-12)
    df = -(f0 * v).sum(dim=(-1, -2))
    eps = 1e-3
    ep = m(x + eps * v, h, t, return_energy=True).sum(dim=(1, 2)).detach()
    em = m(x - eps * v, h, t, return_energy=True).sum(dim=(1, 2)).detach()
    fd = (ep - em) / (2.0 * eps)
    rel = ((fd - df).norm() / (df.norm() + 1e-12)).item()
    assert rel < 5e-3


def test_equivariant_baselines_symmetry_and_chirality():
    torch.manual_seed(21)
    B, N = 6, 5
    x = torch.randn(B, N, 3)
    xm = x.clone()
    xm[..., 2] *= -1.0
    h = torch.eye(N)
    t = torch.full((B,), 0.60)

    painn = PaiNNDFF(N, hidden_nf=64, n_layers=2, use_chirality=False).eval()
    chiral_painn = PaiNNDFF(N, hidden_nf=64, n_layers=2, use_chirality=True).eval()
    chiral_egnn = ChiralEGNNDFF(N, hidden_nf=64, n_layers=2).eval()

    R = _proper_rotations(B)
    for mdl in (painn, chiral_painn, chiral_egnn):
        f0 = mdl(x, h, t).detach()
        xR = torch.einsum("b i j, b n j -> b n i", R, x)
        fR = mdl(xR, h, t).detach()
        Rf0 = torch.einsum("b i j, b n j -> b n i", R, f0)
        rse = ((fR - Rf0).norm(dim=(-1, -2)) / (f0.norm(dim=(-1, -2)) + 1e-12)).mean().item()
        assert rse < 1e-4

    # O(3) PaiNN must be mirror-degenerate; Chiral models must break reflection symmetry
    f1 = painn(x, h, t).detach()
    f2 = painn(xm, h, t).detach()
    f1r = f1.clone()
    f1r[..., 2] *= -1.0
    assert ((f2 - f1r).norm() / f1.norm()).item() < 1e-5

    for cmdl in (chiral_painn, chiral_egnn):
        g1 = cmdl(x, h, t).detach()
        g2 = cmdl(xm, h, t).detach()
        g1r = g1.clone()
        g1r[..., 2] *= -1.0
        assert ((g2 - g1r).norm() / g1.norm()).item() > 1e-3


def test_flat_bottom_bond_wall_conservativeness_and_se3():
    torch.manual_seed(33)

    class _DummyBaseForces(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kbt_inv = 0.037433

        def forward(self, x_old, embeddings=None):
            return torch.zeros(x_old.shape[0], device=x_old.device), torch.zeros_like(x_old)

    B, N = 4, 10
    r_min_s, r_max_s = 1.118, 1.245
    wall = FlatBottomBondWall(_DummyBaseForces(), r_min_s=r_min_s, r_max_s=r_max_s, k_wall_kt=1000.0, beta=60.0)

    # Interior equilibrium chain: bonds at 1.18 (strictly inside [1.118, 1.245])
    x_eq = torch.zeros(B, N, 3)
    x_eq[:, :, 0] = torch.arange(N, dtype=torch.float32) * 1.18
    x_eq = x_eq - x_eq.mean(dim=1, keepdim=True)
    _, f_eq = wall(x_eq)
    assert f_eq.abs().max().item() < 1.5

    # Stretched first bond (+0.25 scaled): strong restoring force, exact finite-diff curl-free, SE(3) equivariant
    x_st = x_eq.clone()
    x_st[:, 1:, 0] += 0.25
    x_st = x_st - x_st.mean(dim=1, keepdim=True)
    _, f_st = wall(x_st)
    assert (f_st[:, 1, 0] - f_st[:, 0, 0]).min().item() < -1000.0
    assert f_st.sum(dim=1).abs().max().item() < 1e-4
    assert torch.linalg.cross(x_st, f_st, dim=-1).sum(dim=1).abs().max().item() < 1e-4

    # SE(3) rotation equivariance of wall forces
    R = _proper_rotations(B)
    xR = torch.einsum("b i j, b n j -> b n i", R, x_st)
    _, fR = wall(xR)
    Rf = torch.einsum("b i j, b n j -> b n i", R, f_st)
    rse = ((fR - Rf).norm(dim=(-1, -2)) / (f_st.norm(dim=(-1, -2)) + 1e-12)).mean().item()
    assert rse < 1e-5

    # Finite-difference conservativeness: -dU/dx == wall.kbt_inv * f_st
    v = torch.randn_like(x_st)
    v = v - v.mean(dim=1, keepdim=True)
    v = v / v.norm(dim=(-1, -2), keepdim=True)
    df = -(wall.kbt_inv * f_st * v).sum(dim=(-1, -2))
    eps = 1e-3
    fd = (wall.wall_energy_kt(x_st + eps * v) - wall.wall_energy_kt(x_st - eps * v)) / (2.0 * eps)
    rel = ((fd - df).norm() / (df.norm() + 1e-12)).item()
    assert rel < 5e-3
