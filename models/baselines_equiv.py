"""
Cross-family control architectures for DFF benchmarking:
  1. BaselineWithPriors: Canonical Arts et al. (2023) GraphTransformer wrapped with
     the identical time-gated analytical boundary priors (V_bowl, V_quad).
  2. PaiNNDFF: Literature-faithful O(3)-equivariant Polar Vector-Scalar PaiNN
     (Schutt et al., ICML 2021) with Fourier+FiLM time conditioning and V_bowl/V_quad.
  3. ChiralEGNNDFF: Scalar-distance EGNN (Satorras et al., ICML 2021) augmented with
     all-t parity-odd dihedral triple products (w_tors >= 0.20), Fourier+FiLM, and V_bowl/V_quad.
  4. ChiralPaiNNDFF: PaiNNDFF augmented with the same all-t parity-odd dihedral
     triple products (w_tors >= 0.20), Fourier+FiLM, and V_bowl/V_quad.
"""
import math
from contextlib import nullcontext
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .chiral_se3_gt import compute_forces, smooth_dist

_EPS = 1e-6
_D_CAP = 24.0


def _alpha_cumprod(t: torch.Tensor) -> torch.Tensor:
    s = 0.008
    ang = ((t + s) / (1.0 + s)) * (math.pi * 0.5)
    ac = torch.cos(ang) ** 2
    ac0 = math.cos((s / (1.0 + s)) * (math.pi * 0.5)) ** 2
    return ac / ac0


def _fourier_time(t: torch.Tensor) -> torch.Tensor:
    ts = t.reshape(t.shape[0], -1)[:, :1]
    k = torch.arange(1, 17, device=ts.device, dtype=ts.dtype)
    ang = 2.0 * math.pi * k * ts
    return torch.cat([ts, torch.sin(ang), torch.cos(ang)], dim=-1)


def _torsion_features(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[1]
    if n < 4:
        return x.new_zeros(x.shape[0], 0)
    r = x[:, 1:] - x[:, :-1]
    n1 = torch.cross(r[:, :-2], r[:, 1:-1], dim=-1)
    n2 = torch.cross(r[:, 1:-1], r[:, 2:], dim=-1)
    m = r[:, 1:-1]
    nn1 = torch.sqrt((n1 * n1).sum(-1) + _EPS)
    nn2 = torch.sqrt((n2 * n2).sum(-1) + _EPS)
    nm = torch.sqrt((m * m).sum(-1) + _EPS)
    denom = nn1 * nn2 + _EPS
    cos_phi = (n1 * n2).sum(-1) / denom
    sin_phi = (m * torch.cross(n1, n2, dim=-1)).sum(-1) / (denom * nm + _EPS)
    return torch.cat([cos_phi, sin_phi], dim=-1)


class _AnalyticPriorsMixin(nn.Module):
    """Shared time-gated V_bowl & V_quad analytical energy priors matching ChiralSE3-DFF."""

    def _init_priors(self):
        self.bowl_lambda = 0.5
        self.bowl_r2 = 49.0
        gw = torch.tensor([[-1.0 / 0.05, 1.0 / 0.10, -1.0 / 0.12]], dtype=torch.float32)
        gb = torch.tensor([[0.25 / 0.05, -0.45 / 0.10, 0.55 / 0.12]], dtype=torch.float32)
        self.register_buffer("gate_w", gw)
        self.register_buffer("gate_b", gb)
        self.w_tors_floor = 0.2
        self.w_tors_center = 0.45
        self.w_tors_width = 0.1

    def _apply_priors(
        self,
        output: torch.Tensor,
        x: torch.Tensor,
        t_b: torch.Tensor,
        r2_pair: torch.Tensor,
        alphas: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gates = torch.sigmoid(t_b @ self.gate_w + self.gate_b)
        w_lo, w_hi, w_net = gates[:, :, 0:1], gates[:, :, 1:2], gates[:, :, 2:3]
        bowl = self.bowl_lambda * F.softplus(r2_pair - self.bowl_r2)
        bowl = bowl.triu(diagonal=1).sum(dim=(-1, -2), keepdim=True)
        ac = alphas.reshape(x.shape[0], 1, 1).to(x.dtype) if alphas is not None else _alpha_cumprod(t_b)
        quad = (x * x).sum(dim=-1, keepdim=True) * (torch.sqrt(1.0 - ac + 1e-6) * 0.5)
        return w_net * output - w_lo * bowl - w_hi * quad


class BaselineWithPriors(_AnalyticPriorsMixin):
    """Canonical Arts et al. (2023) GraphTransformer wrapped with V_bowl + V_quad priors."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self._init_priors()

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        t: torch.Tensor,
        return_energy: bool = False,
        alphas: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x64 = x.double()
        x = (x64 - x64.mean(dim=1, keepdim=True)).float().requires_grad_(True)
        with torch.enable_grad():
            bs = x.shape[0]
            t_b = t.reshape(bs, -1)[:, :1].reshape(bs, 1, 1)
            output = self.base_model(x, h, t, return_energy=True, alphas=alphas)
            r_ij = x.unsqueeze(1) - x.unsqueeze(2)
            r2_pair = (r_ij * r_ij).sum(dim=-1)
            energy = self._apply_priors(output, x, t_b, r2_pair, alphas=alphas)
            if return_energy:
                return energy
            gradient = torch.autograd.grad(
                outputs=energy,
                inputs=x,
                grad_outputs=torch.ones_like(energy),
                retain_graph=self.training,
                create_graph=self.training,
                only_inputs=True,
                allow_unused=True,
            )[0]
            if gradient is None:
                raise RuntimeError("Gradient is None in BaselineWithPriors.")
            return -1.0 * gradient


class _PaiNNLayer(nn.Module):
    """Literature-faithful PaiNN message + gated update block with FiLM time conditioning."""

    def __init__(self, dim: int, n_rbf: int, n_time: int):
        super().__init__()
        self.dim = dim
        self.phi_s = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 3 * dim),
        )
        self.W_rbf = nn.Linear(n_rbf, 3 * dim)
        self.U = nn.Linear(dim, dim, bias=False)
        self.V = nn.Linear(dim, dim, bias=False)
        self.upd_mlp = nn.Sequential(
            nn.Linear(2 * dim + n_time, dim),
            nn.SiLU(),
            nn.Linear(dim, 3 * dim),
        )
        self.ln = nn.LayerNorm(dim)

    def forward(self, s, v, rbf, env, r_hat, t_feat):
        # Message block (i <- j)
        bs, n, _ = s.shape
        phi = self.phi_s(self.ln(s))  # (bs, n, 3D)
        W = self.W_rbf(rbf) * env.unsqueeze(-1)  # (bs, n, n, 3D)
        phi_j = phi.unsqueeze(1) * W  # source neighbor j on dim=2
        phi_1, phi_2, phi_3 = phi_j.chunk(3, dim=-1)  # (bs, n, n, D)

        # Mask self-interaction i == j cleanly via env (or eye mask)
        eye = 1.0 - torch.eye(n, device=s.device, dtype=s.dtype).unsqueeze(0).unsqueeze(-1)
        phi_1 = phi_1 * eye
        phi_2 = phi_2 * eye
        phi_3 = phi_3 * eye

        ds = phi_1.sum(dim=2)
        dv = torch.einsum("b i j d, b j d c -> b i d c", phi_2, v) + torch.einsum(
            "b i j d, b i j c -> b i d c", phi_3, r_hat
        )
        s = s + ds
        v = v + dv

        # Update block (per atom)
        Uv = self.U(v.transpose(-1, -2)).transpose(-1, -2)  # (bs, n, D, 3)
        Vv = self.V(v.transpose(-1, -2)).transpose(-1, -2)  # (bs, n, D, 3)
        Vv_norm = smooth_dist((Vv * Vv).sum(dim=-1))  # (bs, n, D)
        dot_UV = (Uv * Vv).sum(dim=-1)  # (bs, n, D)

        t_exp = t_feat.unsqueeze(1).expand(bs, n, -1)
        a_out = self.upd_mlp(torch.cat([s, Vv_norm, t_exp], dim=-1))
        a_vv, a_sv, a_ss = a_out.chunk(3, dim=-1)

        dv_u = a_vv.unsqueeze(-1) * Uv
        ds_u = a_ss + a_sv * dot_UV
        return s + ds_u, v + dv_u


class PaiNNDFF(_AnalyticPriorsMixin):
    """O(3)-equivariant PaiNN (or chirality-augmented ChiralPaiNN when use_chirality=True)."""

    def __init__(
        self,
        num_beads: int,
        hidden_nf: int = 116,
        device: str = "cpu",
        n_layers: int = 3,
        use_chirality: bool = False,
        conservative: bool = True,
        project_torque: bool = True,
    ):
        super().__init__()
        self.device = device
        self.num_beads = num_beads
        self.hidden_nf = hidden_nf
        self.use_chirality = use_chirality
        self.conservative = conservative
        self.project_torque = project_torque
        self._init_priors()

        n_rbf = 48
        n_time = 33
        n_tors = (2 * max(num_beads - 3, 0)) if use_chirality else 0
        self.register_buffer("rbf_centers", torch.linspace(0.0, 8.0, n_rbf))
        self.rbf_sigma = 0.22
        self.r_cut = 10.0

        self.node_embedding = nn.Linear(num_beads + n_time + n_tors, hidden_nf)
        self.blocks = nn.ModuleList(
            [_PaiNNLayer(hidden_nf, n_rbf, n_time) for _ in range(n_layers)]
        )
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden_nf, hidden_nf),
            nn.SiLU(),
            nn.Linear(hidden_nf, 1),
        )
        self.to(device)

    def _cosine_env(self, d: torch.Tensor) -> torch.Tensor:
        u = (d / self.r_cut).clamp(max=1.0)
        # C^2 quintic smooth cutoff (0 at d >= r_cut with 0 1st and 2nd derivatives)
        return 1.0 - 10.0 * u**3 + 15.0 * u**4 - 6.0 * u**5

    def forward(self, x, h, t, return_energy=False, alphas=None):
        x64 = x.double()
        x = (x64 - x64.mean(dim=1, keepdim=True)).float().requires_grad_(True)
        with torch.enable_grad() if self.conservative else nullcontext():
            bs, n, _ = x.shape
            t_feat = _fourier_time(t)
            t_b = t_feat[:, :1].reshape(bs, 1, 1)
            h_rep = h.unsqueeze(0).repeat(bs, 1, 1).to(x.device)

            r_ij = x.unsqueeze(1) - x.unsqueeze(2)
            r2 = (r_ij * r_ij).sum(dim=3, keepdim=True)
            d = smooth_dist(r2)
            dc = _D_CAP * torch.tanh(d / _D_CAP)
            rbf = torch.exp(-((dc - self.rbf_centers) ** 2) / (2.0 * self.rbf_sigma**2))
            env = self._cosine_env(d.squeeze(-1))
            r_hat = r_ij / torch.sqrt(r2 + _EPS)

            t_nodes = t_feat.unsqueeze(1).expand(bs, n, -1)
            if self.use_chirality:
                w_tors = self.w_tors_floor + (1.0 - self.w_tors_floor) * torch.sigmoid(
                    (self.w_tors_center - t_b) / self.w_tors_width
                )
                tors = (_torsion_features(x).unsqueeze(1) * w_tors).expand(bs, n, -1)
                s_in = torch.cat([h_rep, t_nodes, tors], dim=-1)
            else:
                s_in = torch.cat([h_rep, t_nodes], dim=-1)

            s = self.node_embedding(s_in)
            v = s.new_zeros(bs, n, self.hidden_nf, 3)
            for blk in self.blocks:
                s, v = blk(s, v, rbf, env, r_hat, t_feat)

            vn = smooth_dist((v * v).sum(dim=-1))
            output = self.readout(torch.cat([s, vn], dim=-1))
            energy = self._apply_priors(output, x, t_b, r2.squeeze(-1), alphas=alphas)
            if return_energy:
                return energy
            return compute_forces(energy, x, self.training if self.project_torque else True)


class _EGNNLayer(nn.Module):
    """Invariant EGNN message-passing block with soft edge attention & FiLM time conditioning."""

    def __init__(self, dim: int, n_geo: int, n_time: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * dim + n_geo, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
        )
        self.att_mlp = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * dim + n_time, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.film = nn.Linear(n_time, 2 * dim)
        self.ln = nn.LayerNorm(dim)

    def forward(self, s, geo, t_feat):
        bs, n, _ = s.shape
        si = s.unsqueeze(2).expand(bs, n, n, -1)
        sj = s.unsqueeze(1).expand(bs, n, n, -1)
        m_ij = self.edge_mlp(torch.cat([si, sj, geo], dim=-1))
        e_ij = self.att_mlp(m_ij)
        eye = 1.0 - torch.eye(n, device=s.device, dtype=s.dtype).unsqueeze(0).unsqueeze(-1)
        m_agg = (m_ij * e_ij * eye).sum(dim=2)
        t_exp = t_feat.unsqueeze(1).expand(bs, n, -1)
        ds = self.node_mlp(torch.cat([self.ln(s), m_agg, t_exp], dim=-1))
        fs, ft = self.film(t_exp).chunk(2, dim=-1)
        return s * (1.0 + fs) + ft + ds


class ChiralEGNNDFF(_AnalyticPriorsMixin):
    """EGNN invariant backbone augmented with all-t chiral dihedrals + V_bowl/V_quad priors."""

    def __init__(
        self,
        num_beads: int,
        hidden_nf: int = 124,
        device: str = "cpu",
        n_layers: int = 3,
        conservative: bool = True,
    ):
        super().__init__()
        self.device = device
        self.num_beads = num_beads
        self.conservative = conservative
        self._init_priors()

        n_rbf = 48
        n_geo = n_rbf + 3
        n_time = 33
        n_tors = 2 * max(num_beads - 3, 0)
        self.register_buffer("rbf_centers", torch.linspace(0.0, 8.0, n_rbf))
        self.rbf_sigma = 0.22

        self.node_embedding = nn.Linear(num_beads + n_time + n_tors, hidden_nf)
        self.blocks = nn.ModuleList(
            [_EGNNLayer(hidden_nf, n_geo, n_time) for _ in range(n_layers)]
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_nf, hidden_nf),
            nn.SiLU(),
            nn.Linear(hidden_nf, 1),
        )
        self.to(device)

    def forward(self, x, h, t, return_energy=False, alphas=None):
        x64 = x.double()
        x = (x64 - x64.mean(dim=1, keepdim=True)).float().requires_grad_(True)
        with torch.enable_grad() if self.conservative else nullcontext():
            bs, n, _ = x.shape
            t_feat = _fourier_time(t)
            t_b = t_feat[:, :1].reshape(bs, 1, 1)
            h_rep = h.unsqueeze(0).repeat(bs, 1, 1).to(x.device)

            r_ij = x.unsqueeze(1) - x.unsqueeze(2)
            r2 = (r_ij * r_ij).sum(dim=3, keepdim=True)
            d = smooth_dist(r2)
            dc = _D_CAP * torch.tanh(d / _D_CAP)
            rbf = torch.exp(-((dc - self.rbf_centers) ** 2) / (2.0 * self.rbf_sigma**2))
            sep = torch.arange(n, device=x.device)
            sep = (sep[None, :] - sep[:, None]).float().unsqueeze(0).unsqueeze(-1).expand(bs, -1, -1, -1)
            d_norm = dc / 6.0
            geo = torch.cat([rbf, d_norm, d_norm * d_norm, sep], dim=-1)

            w_tors = self.w_tors_floor + (1.0 - self.w_tors_floor) * torch.sigmoid(
                (self.w_tors_center - t_b) / self.w_tors_width
            )
            t_nodes = t_feat.unsqueeze(1).expand(bs, n, -1)
            tors = (_torsion_features(x).unsqueeze(1) * w_tors).expand(bs, n, -1)
            s = self.node_embedding(torch.cat([h_rep, t_nodes, tors], dim=-1))

            for blk in self.blocks:
                s = blk(s, geo, t_feat)

            output = self.readout(s)
            energy = self._apply_priors(output, x, t_b, r2.squeeze(-1), alphas=alphas)
            if return_energy:
                return energy
            return compute_forces(energy, x, self.training)
