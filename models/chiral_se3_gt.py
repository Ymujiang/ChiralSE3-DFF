"""
Chiral SE(3)-Equivariant Vector-Scalar Denoising Force Field (ChiralSE3-DFF).

Exact SE(3)-invariant potential E(x, t) -> conservative forces f = -nabla_x E(x, t)
with all-diffusion-time parity-odd chirality sensitivity (O(3)\\SO(3) symmetry
breaking via regularized dihedral scalar triple products and SO(3) axial vector
transport v_j x r_hat_ij).

Supports:
  - Standard ChiralSE3-DFF (`multiscale=False`, exact match to evolved commit b0ccd13)
  - ChiralSE3-DFF-MS (`multiscale=True`, 24 fine sigma=0.06 + 24 coarse sigma=0.28 RBF
    bank + Layer-2 SO(3) vector transport when n_layers >= 3)
  - Modular ablations via `ablation` argument for reproducible sensitivity analysis.
"""
import math
from contextlib import nullcontext
from typing import Optional
import torch
from torch import nn
from torch.nn import functional as F

_EPS = 1e-6
_D_CAP = 24.0


def smooth_dist(r2: torch.Tensor) -> torch.Tensor:
    """C^inf smooth regularized norm: sqrt(r^2 + eps) - sqrt(eps)."""
    return torch.sqrt(r2 + _EPS) - math.sqrt(_EPS)


def compute_forces(
    energy: torch.Tensor,
    positions: torch.Tensor,
    training: bool = True,
    project_torque: bool = True,
) -> torch.Tensor:
    """Negative gradient f = -d(Phi)/dx with optional C^2 rigid-torque projection at eval."""
    gradient = torch.autograd.grad(
        outputs=energy,
        inputs=positions,
        grad_outputs=torch.ones_like(energy),
        retain_graph=training,
        create_graph=training,
        only_inputs=True,
        allow_unused=True,
    )[0]
    if gradient is None:
        raise RuntimeError("Gradient after computing forces is None.")
    f = -1.0 * gradient
    if (not training) and project_torque:
        tau = torch.linalg.cross(positions, f, dim=-1).sum(dim=1)
        eye = torch.eye(3, device=positions.device, dtype=positions.dtype)
        x2 = (positions * positions).sum(dim=-1)
        inertia = torch.einsum("b i, j k -> b j k", x2, eye) - torch.einsum(
            "b i j, b i k -> b j k", positions, positions
        )
        inertia = inertia + 1e-3 * torch.einsum(
            "b, j k -> b j k", x2.sum(dim=-1), eye
        )
        omega = torch.linalg.solve(inertia, tau.unsqueeze(-1)).squeeze(-1)
        f = f - torch.linalg.cross(
            omega.unsqueeze(1).expand(-1, positions.shape[1], -1), positions
        )
        f = f - f.mean(dim=1, keepdim=True)
    return f


class VectorScalarLayer(nn.Module):
    """Edge-conditioned scalar attention + optional SO(3) polar/axial vector transport."""

    def __init__(
        self,
        dim: int,
        hv: int,
        n_geo: int,
        n_time: int,
        inner: int,
        heads: int,
        transport: bool = True,
        ablation: Optional[str] = None,
    ):
        super().__init__()
        self.transport = transport
        self.ablation = ablation
        self.inner = inner
        self.heads = heads
        self.scale = (inner // heads) ** -0.5

        n_inv = n_geo + 3 * hv if transport else n_geo + 3 * hv
        self.node_lin = nn.Linear(dim + 2 * hv + n_time, 3 * inner + 3 * dim)
        self.edge_lin = nn.Linear(n_inv, inner + (3 * hv if transport else 0))
        self.out_w = nn.Linear(inner, dim)
        self.v_clamp = 4.0
        self.ff1 = nn.Linear(dim, 2 * dim)
        self.ff2 = nn.Linear(2 * dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, nodes, v, geo_or_edge, r_hat_or_tfeat, t_feat=None):
        bs, n, hv, _ = v.shape
        if self.transport:
            geo, r_hat, t_feat = geo_or_edge, r_hat_or_tfeat, t_feat
            vv = torch.einsum("b i v c, b j v c -> b i j v", v, v)
            vir = torch.einsum("b i v c, b i j c -> b i j v", v, r_hat)
            vj_cross_rh = torch.cross(
                v.unsqueeze(1).expand(bs, n, n, hv, 3),
                r_hat.unsqueeze(-2).expand(bs, n, n, hv, 3),
                dim=-1,
            )
            if self.ablation == "wo_chirality_o3":
                triple = torch.zeros_like(vv)
            else:
                triple = torch.einsum("b i v c, b i j v c -> b i j v", v, vj_cross_rh)
            edge_inv = torch.cat([geo, vv, vir, triple], dim=-1)
        else:
            edge_inv = geo_or_edge
            t_feat = r_hat_or_tfeat

        e_out = self.edge_lin(edge_inv)
        e_kv = e_out[..., : self.inner]

        v2_i = (v * v).sum(-1)
        vn_i = smooth_dist(v2_i)
        n_norm = self.ln1(nodes)
        n_in = torch.cat(
            [n_norm, v2_i, vn_i, t_feat.unsqueeze(1).expand(bs, n, -1)], dim=-1
        )
        n_out = self.node_lin(n_in)
        q = n_out[..., : self.inner].view(bs, n, self.heads, -1)
        k = (n_out[..., self.inner : 2 * self.inner].unsqueeze(1) + e_kv).view(
            bs, n, n, self.heads, -1
        )
        val = (n_out[..., 2 * self.inner : 3 * self.inner].unsqueeze(1) + e_kv).view(
            bs, n, n, self.heads, -1
        )
        D = n_out.shape[-1] // 3 - self.inner
        node_shift = n_out[..., 3 * self.inner : 3 * self.inner + D]
        film_s = n_out[..., 3 * self.inner + D : 3 * self.inner + 2 * D]
        film_t = n_out[..., 3 * self.inner + 2 * D :]
        if self.ablation == "wo_fourier_film":
            film_s = torch.zeros_like(film_s)
            film_t = torch.zeros_like(film_t)

        sim = torch.einsum("b i h d, b i j h d -> b i j h", q, k) * self.scale
        attn = sim.softmax(dim=2)
        mix = torch.einsum("b i j h, b i j h d -> b i h d", attn, val).view(
            bs, n, self.inner
        )
        attn_out = self.out_w(mix)

        nodes = nodes * (1.0 + film_s) + film_t + node_shift + attn_out
        nodes = nodes + self.ff2(F.gelu(self.ff1(self.ln2(nodes))))

        if self.transport and self.ablation != "wo_vector_transport":
            coef = e_out[..., self.inner :]
            wr, wv, wx = coef.chunk(3, dim=-1)
            a = attn.mean(dim=-1).unsqueeze(-1)
            dv = torch.einsum("b i j v, b i j c -> b i v c", a * wr, r_hat)
            dv = dv + torch.einsum("b i j v, b j v c -> b i v c", a * wv, v)
            if self.ablation != "wo_chirality_o3":
                dv = dv + torch.einsum(
                    "b i j v, b i j v c -> b i v c", a * wx, vj_cross_rh
                )
            v = v + dv
            vn_c = smooth_dist((v * v).sum(-1, keepdim=True))
            v = v * (self.v_clamp / (vn_c + self.v_clamp))
        return nodes, v, edge_inv


class ChiralSE3GraphTransformer(nn.Module):
    """Exact SE(3)-invariant, chirality-preserving vector-scalar log-density potential.

    Outputs eps_hat = -nabla_x Phi_theta(x, t) = +nabla_x U_theta(x, t), so physical
    denoising force fields are obtained via f_CG = -(k_B T / (c_norm * sigma)) * eps_hat.
    """

    def __init__(
        self,
        num_beads: int,
        hidden_nf: int,
        device: str = "cpu",
        n_layers: int = 2,
        use_intrinsic_coords: bool = True,
        use_abs_coords: bool = False,
        use_distances: bool = False,
        conservative: bool = True,
        multiscale: bool = False,
        bond_prior: Optional[tuple] = None,
        project_torque: bool = True,
        ablation: Optional[str] = None,
    ):
        super().__init__()
        self.device = device
        self.num_beads = num_beads
        self.use_intrinsic_coords = use_intrinsic_coords
        self.use_abs_coords = use_abs_coords
        self.use_distances = use_distances
        self.conservative = conservative
        self.multiscale = multiscale
        self.bond_prior = bond_prior
        self.project_torque = project_torque
        self.ablation = ablation

        n_time = 1 + 2 * 16
        n_tors = 2 * max(num_beads - 3, 0)
        n_rbf = 48
        n_geo = n_rbf + 3
        hv = 15
        heads = 8
        dim_head = 32

        self.hv = hv
        self.heads = heads
        self.inner = heads * dim_head
        self.scale = dim_head**-0.5

        self.node_embedding = nn.Linear(num_beads + n_time + n_tors, hidden_nf)
        with torch.no_grad():
            self.node_embedding.weight.mul_(0.3)
            self.node_embedding.bias.mul_(0.3)

        self.init_v = nn.Linear(n_geo, hv)
        eff_layers = 1 if ablation == "wo_layer2_attn" else n_layers

        self.layer1 = VectorScalarLayer(
            dim=hidden_nf,
            hv=hv,
            n_geo=n_geo,
            n_time=n_time,
            inner=self.inner,
            heads=heads,
            transport=True,
            ablation=ablation,
        )
        self.layers = nn.ModuleList(
            [
                VectorScalarLayer(
                    dim=hidden_nf,
                    hv=hv,
                    n_geo=n_geo,
                    n_time=n_time,
                    inner=self.inner,
                    heads=heads,
                    transport=bool(multiscale and eff_layers >= 3 and idx == 0),
                    ablation=ablation,
                )
                for idx in range(max(eff_layers - 1, 0))
            ]
        )

        out_dim = 1 if self.conservative else 3
        self.node_decoder = nn.Linear(hidden_nf + 2 * hv, out_dim)
        if self.conservative:
            with torch.no_grad():
                nn.init.zeros_(self.node_decoder.bias)
                self.node_decoder.weight.uniform_(-0.12, 0.12)

        self.register_buffer("rbf_centers", torch.linspace(0.0, 8.0, n_rbf))
        self.rbf_sigma = 0.22
        self.register_buffer("rbf_fine_centers", torch.linspace(0.5, 2.5, 24))
        self.register_buffer("rbf_coarse_centers", torch.linspace(0.0, 8.0, 24))
        self.sigma_fine = 0.06
        self.sigma_coarse = 0.28

        self.bowl_lambda = 0.0 if ablation == "wo_analytic_bowl_quad" else 0.5
        self.bowl_r2 = 49.0

        if ablation == "wo_analytic_bowl_quad":
            gw = torch.zeros(1, 3, dtype=torch.float32)
            gb = torch.tensor([[-20.0, -20.0, 20.0]], dtype=torch.float32)
        else:
            gw = torch.tensor([[-1.0 / 0.05, 1.0 / 0.10, -1.0 / 0.12]], dtype=torch.float32)
            gb = torch.tensor([[0.25 / 0.05, -0.45 / 0.10, 0.55 / 0.12]], dtype=torch.float32)
        self.register_buffer("gate_w", gw)
        self.register_buffer("gate_b", gb)

        self.w_tors_floor = 0.2
        self.w_tors_center = 0.45
        self.w_tors_width = 0.1
        self.to(self.device)

    def _time_features(self, t: torch.Tensor) -> torch.Tensor:
        ts = t.reshape(t.shape[0], -1)[:, :1]
        if self.ablation == "wo_fourier_film":
            out = ts.new_zeros(ts.shape[0], 33)
            out[:, :1] = ts
            return out
        k = torch.arange(1, 17, device=ts.device, dtype=ts.dtype)
        ang = 2.0 * math.pi * k * ts
        return torch.cat([ts, torch.sin(ang), torch.cos(ang)], dim=-1)

    def _alpha_cumprod(self, t: torch.Tensor) -> torch.Tensor:
        s = 0.008
        ang = ((t + s) / (1.0 + s)) * (math.pi * 0.5)
        ac = torch.cos(ang) ** 2
        ac0 = math.cos((s / (1.0 + s)) * (math.pi * 0.5)) ** 2
        return ac / ac0

    def _torsion_features(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        if n < 4:
            return x.new_zeros(x.shape[0], 0)
        if self.ablation == "wo_chirality_o3":
            return x.new_zeros(x.shape[0], 2 * (n - 3))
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

    def _geometry(self, x: torch.Tensor):
        bs, n_nodes, _ = x.shape
        r_ij = x.unsqueeze(1) - x.unsqueeze(2)
        r2 = (r_ij * r_ij).sum(dim=3, keepdim=True)
        d = smooth_dist(r2)
        dc = _D_CAP * torch.tanh(d / _D_CAP)
        if self.multiscale:
            rbf_f = torch.exp(-((dc - self.rbf_fine_centers) ** 2) / (2.0 * self.sigma_fine**2))
            rbf_c = torch.exp(-((dc - self.rbf_coarse_centers) ** 2) / (2.0 * self.sigma_coarse**2))
            rbf = torch.cat([rbf_f, rbf_c], dim=3)
        else:
            rbf = torch.exp(-((dc - self.rbf_centers) ** 2) / (2.0 * self.rbf_sigma**2))
        sep = torch.arange(n_nodes, device=x.device)
        sep = (sep[None, :] - sep[:, None]).float().unsqueeze(0).unsqueeze(-1).expand(bs, -1, -1, -1)
        d_norm = dc / 6.0
        geo = torch.cat([rbf, d_norm, d_norm * d_norm, sep], dim=3)
        r_hat = r_ij / torch.sqrt(r2 + _EPS)
        return geo, r_hat, r2.squeeze(-1)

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
        with torch.enable_grad() if self.conservative else nullcontext():
            bs, n_nodes, _ = x.shape
            t_feat = self._time_features(t)
            t_b = t_feat[:, :1].reshape(bs, 1, 1)
            h_rep = h.unsqueeze(0).repeat(bs, 1, 1).to(x.device)

            geo, r_hat, r2_pair = self._geometry(x)
            g = self.init_v(geo)
            v = torch.einsum("b i j c, b i j v -> b i v c", r_hat, g)

            w_tors = self.w_tors_floor + (1.0 - self.w_tors_floor) * torch.sigmoid(
                (self.w_tors_center - t_b) / self.w_tors_width
            )
            tors = self._torsion_features(x)
            t_nodes = t_feat.unsqueeze(1).expand(bs, n_nodes, -1)
            tors_nodes = (tors.unsqueeze(1) * w_tors).expand(bs, n_nodes, -1)
            nodes = self.node_embedding(torch.cat((h_rep, t_nodes, tors_nodes), dim=2))

            nodes, v, edge_inv = self.layer1(nodes, v, geo, r_hat, t_feat)
            for layer in self.layers:
                if layer.transport:
                    nodes, v, edge_inv = layer(nodes, v, geo, r_hat, t_feat)
                else:
                    nodes, v, edge_inv = layer(nodes, v, edge_inv, t_feat)

            v2_i = (v * v).sum(-1)
            vn_i = smooth_dist(v2_i)
            output = self.node_decoder(torch.cat([nodes, v2_i, vn_i], dim=-1))

            if self.conservative:
                gates = torch.sigmoid(t_b @ self.gate_w + self.gate_b)
                w_lo, w_hi, w_net = gates[:, :, 0:1], gates[:, :, 1:2], gates[:, :, 2:3]
                # bowl is summed once over i<j with shape (bs, 1, 1); broadcasting to (bs, N, 1)
                # yields effective coefficient N * bowl_lambda upon autograd summation over nodes.
                bowl = self.bowl_lambda * F.softplus(r2_pair - self.bowl_r2)
                bowl = bowl.triu(diagonal=1).sum(dim=(-1, -2), keepdim=True)
                ac = alphas.reshape(bs, 1, 1).to(x.dtype) if alphas is not None else self._alpha_cumprod(t_b)
                quad = (x * x).sum(dim=-1, keepdim=True) * (torch.sqrt(1.0 - ac + 1e-6) * 0.5)
                energy = w_net * output - w_lo * bowl - w_hi * quad
                if self.bond_prior is not None and n_nodes > 1:
                    r0_s, sig_s = self.bond_prior
                    dr_seq = x[:, 1:] - x[:, :-1]
                    d_seq = smooth_dist((dr_seq * dr_seq).sum(dim=-1))
                    mu_t = torch.sqrt(ac.squeeze(-1) + 1e-8) * float(r0_s)
                    var_t = ac.squeeze(-1) * (float(sig_s) ** 2) + 2.0 * (1.0 - ac.squeeze(-1)) + 1e-6
                    k_t = torch.sqrt(1.0 - ac.squeeze(-1) + 1e-6) / var_t
                    v_bond = (0.5 * k_t * ((d_seq - mu_t) ** 2).sum(dim=-1, keepdim=True)).unsqueeze(-1)
                    energy = energy - (v_bond / float(n_nodes))
                if return_energy:
                    return energy
                return compute_forces(energy, x, self.training, project_torque=self.project_torque)
            return output
