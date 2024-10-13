import torch
import torch.nn as nn


class ReLUKANLayer(nn.Module):

    def __init__(self,
                 input_size: int,
                 output_size: int,
                 grid_size: int = 3,
                 k: int = 3,
                 train_ab: bool = True):
        super().__init__()
        self.g, self.k, self.r = grid_size, k, 4 * grid_size * grid_size / ((k + 1) * (k + 1))
        self.input_size, self.output_size = input_size, output_size
        # modification here
        phase_low = torch.arange(-k, grid_size) / grid_size
        phase_high = phase_low + (k + 1) / grid_size
        # modification here
        self.phase_low = nn.Parameter(phase_low[None, :].expand(input_size, -1),
                                      requires_grad=train_ab)
        # modification here, and: `phase_height` to `phase_high`
        self.phase_high = nn.Parameter(phase_high[None, :].expand(input_size, -1),
                                         requires_grad=train_ab)
        self.equal_size_conv = nn.Conv2d(1, output_size, (grid_size + k, input_size))

    def forward(self, x):
        """
        input x: [B, input_size]
        output y: [B, output_size]
        """
        # Expand dimensions of x to match the shape of self.phase_low
        B = x.shape[0]
        x_expanded = x.unsqueeze(2).expand(-1, -1, self.phase_low.size(1))
        
        # Perform the subtraction with broadcasting
        x1 = torch.relu(x_expanded - self.phase_low)
        x2 = torch.relu(self.phase_high - x_expanded)
        
        # Continue with the rest of the operations
        x = x1 * x2 * self.r
        x = x * x
        x = x.reshape((B, 1, self.g + self.k, self.input_size))
        x = self.equal_size_conv(x)

        x = x.reshape((B, self.output_size)) 
        return x

