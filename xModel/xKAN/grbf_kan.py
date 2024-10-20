import torch
import torch.nn as nn
from typing import List

# code modified from https://github.com/ZiyaoLi/fast-kan
# Basis function: Gaussian Radial Basis Functions
class RadialBasisFunction(nn.Module):
    def __init__(
        self,
        grid_min: float = -2.,
        grid_max: float = 2.,
        grid_size: int = 8,
    ):
        super().__init__()
        grid = torch.linspace(grid_min, grid_max, grid_size)
        self.grid = torch.nn.Parameter(grid, requires_grad=False)

    def forward(self, x):
        return torch.exp(-(x[..., None] - self.grid) ** 2)

class GRBFKANLayer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        grid_min: float = -2.,
        grid_max: float = 2.,
        grid_size: int = 8,
        base_activation = nn.SiLU,
        rbf_weight_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.rbf = RadialBasisFunction(grid_min, grid_max, grid_size)
        self.base_activation = base_activation()
        self.base_linear = nn.Linear(input_dim, output_dim)
        self.rbf_weight = torch.nn.Parameter(
            torch.Tensor(output_dim, input_dim, grid_size)
        )
        nn.init.trunc_normal_(self.rbf_weight, mean=0.0, std=rbf_weight_init_scale)

    def forward(self, x):
        base = self.base_linear(self.base_activation(x))
        rbf_basis = self.rbf(x)
        rbf = torch.einsum(
            "...in,oin->...o", rbf_basis, self.rbf_weight
        )
        return base + rbf