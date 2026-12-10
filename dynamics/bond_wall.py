import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlatBottomBondWall(nn.Module):
    """Conservative, SE(3)-invariant flat-bottom sequential bond restraint.

    Wraps an existing `ForcesWrapper` module without introducing trainable parameters.
    Inside `[r_min_s, r_max_s]` (scaled units `x_A / norm_factor`), the softplus gate
    decays exponentially (`beta`), preserving the learned free-energy surface; outside
    the calibrated envelope, a smooth `C^infinity` quadratic wall prevents sequential
    C_alpha-C_alpha bond stretching or compression artifacts during Langevin MD.
    """

    def __init__(
        self,
        base_forces_wrapper: nn.Module,
        r_min_s: float,
        r_max_s: float,
        k_wall_kt: float = 1000.0,
        beta: float = 60.0,
    ) -> None:
        super().__init__()
        self.base_forces_wrapper = base_forces_wrapper.eval()
        self.r_min_s = float(r_min_s)
        self.r_max_s = float(r_max_s)
        self.k_wall_kt = float(k_wall_kt)
        self.beta = float(beta)
        self.kbt_inv = float(getattr(base_forces_wrapper, "kbt_inv", 1.0))

    def wall_energy_kt(self, x_old: torch.Tensor) -> torch.Tensor:
        """Dimensionless U_wall(x) / (k_B T) summed over all sequential bonds in batch."""
        dr = x_old[:, 1:] - x_old[:, :-1]
        d = torch.sqrt((dr * dr).sum(dim=-1) + 1e-6) - math.sqrt(1e-6)
        u_hi = F.softplus(self.beta * (d - self.r_max_s)) / self.beta
        u_lo = F.softplus(self.beta * (self.r_min_s - d)) / self.beta
        return 0.5 * self.k_wall_kt * (u_hi.pow(2) + u_lo.pow(2)).sum(dim=-1)

    def wall_forces(self, x_old: torch.Tensor) -> torch.Tensor:
        """Conservative restoring force `-grad_x U_wall / kbt_inv` matching ForcesWrapper units."""
        with torch.enable_grad():
            x_w = x_old.detach().clone().requires_grad_(True)
            u_wall = self.wall_energy_kt(x_w).sum()
            g_wall = torch.autograd.grad(u_wall, x_w)[0]
        return -g_wall / self.kbt_inv

    def forward(
        self, x_old: torch.Tensor, embeddings: Optional[torch.Tensor] = None
    ):
        pot, f_base = self.base_forces_wrapper(x_old, embeddings)
        f_wall = self.wall_forces(x_old)
        return pot, f_base + f_wall
