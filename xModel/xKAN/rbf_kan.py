import torch
import torch.nn as nn

# code modified from https://github.com/sidhu2690/RBF-KAN
class RBFLinear(nn.Module):
   def __init__(self, in_features, out_features, grid_min=-2., grid_max=2., grid_size=8, spline_weight_init_scale=0.1):
       super().__init__()
       self.grid_min = grid_min
       self.grid_max = grid_max
       self.num_grids = grid_size
       #  grid_size >= (grid_max-grid_min) ===> grid_size >= 4
       self.grid = nn.Parameter(torch.linspace(grid_min, grid_max, grid_size), requires_grad=False)
       self.spline_weight = nn.Parameter(torch.randn(in_features*grid_size, out_features)*spline_weight_init_scale)

   def forward(self, x):
       x = x.unsqueeze(-1)
       basis = torch.exp(-((x - self.grid) / ((self.grid_max - self.grid_min) / (self.num_grids - 1))) ** 2)
       return basis.view(basis.size(0), -1).matmul(self.spline_weight)

class RBFKANLayer(nn.Module):
   def __init__(self, 
                input_dim: int, 
                output_dim: int,
                grid_min: float = -2.,
                grid_max: float = 2.,
                grid_size: int = 8,
                base_activation = nn.SiLU,
                spline_weight_init_scale: float = 0.1,
                use_base_update=False):
       super().__init__()
       self.input_dim = input_dim
       self.output_dim = output_dim
       self.use_base_update = use_base_update
       self.base_activation = base_activation()
       self.spline_weight_init_scale = spline_weight_init_scale
       self.rbf_linear = RBFLinear(input_dim, output_dim, grid_min, grid_max, grid_size, spline_weight_init_scale)
       self.base_linear = nn.Linear(input_dim, output_dim) if use_base_update else None

   def forward(self, x):
       """
       x: [B. N]
       """
       ret = self.rbf_linear(x)
       if self.use_base_update:
           base = self.base_linear(self.base_activation(x))
           ret = ret + base
       return ret