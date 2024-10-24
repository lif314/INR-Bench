import torch
import torch.nn as nn
import numpy as np

# Epoch  PSNR
# 160    17.90
# 
class GaussianKANLayer(nn.Module):
    def __init__(self, inputdim=2, outdim=3, grid_size=10, addbias=False):
        super(GaussianKANLayer, self).__init__()
        self.gridsize = grid_size
        self.addbias = addbias
        self.inputdim = inputdim
        self.outdim = outdim

        self.means = nn.Parameter(2 * torch.rand(1, outdim, inputdim, grid_size) - 1)

        self.sigmas = nn.Parameter(torch.ones(1, outdim, inputdim, grid_size))
        self.coeffs = nn.Parameter(torch.randn(outdim, grid_size) /
                                   (np.sqrt(inputdim) * np.sqrt(self.gridsize)))

        if self.addbias:
            self.bias = nn.Parameter(torch.zeros(1, outdim))

    def forward(self, x):
        """
        x: [B, input_dim]
        y: [B, outdim]
        """
        batch_size, input_dim = x.shape
        assert input_dim == self.inputdim, "Input dimension mismatch!"

        dist = (x.unsqueeze(2).unsqueeze(1) - self.means) ** 2  # [B, outdim, inputdim, grid_size]

        gaussians = torch.exp(-0.5 * dist / (self.sigmas ** 2))  # [B, outdim, inputdim, grid_size]

        y = torch.einsum("bnik,ok->bo", gaussians, self.coeffs)

        if self.addbias:
            y += self.bias

        return y
