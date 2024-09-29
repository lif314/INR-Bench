import torch
from torch import nn

class SincActivation(nn.Module):
    def __init__(self, a=1., trainable=True):
        super().__init__()
        # self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))

    def forward(self, x):
        # Avoid division by zero
        x = torch.where(x == 0, torch.Tensor(1e-7), x)
        return torch.sin(torch.pi * x) / (torch.pi * x)

class GaussianActivation(nn.Module):
    def __init__(self, a=0.1, trainable=False):
        super().__init__()
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))

    def forward(self, x):
        return torch.exp(-x**2/(2* self.a**2))


class QuadraticActivation(nn.Module):
    def __init__(self, a=1., trainable=True):
        super().__init__()
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))

    def forward(self, x):
        return 1/(1+(self.a*x)**2)


class MultiQuadraticActivation(nn.Module):
    def __init__(self, a=1., trainable=True):
        super().__init__()
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))

    def forward(self, x):
        return 1/(1+(self.a*x)**2)**0.5


class LaplacianActivation(nn.Module):
    def __init__(self, a=1., trainable=True):
        super().__init__()
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))

    def forward(self, x):
        return torch.exp(-torch.abs(x)/self.a)


class SuperGaussianActivation(nn.Module):
    def __init__(self, a=1., b=1., trainable=True):
        super().__init__()
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))
        self.register_parameter('b', nn.Parameter(b*torch.ones(1), trainable))

    def forward(self, x):
        return torch.exp(-x**2/(2*self.a**2))**self.b


class ExpSinActivation(nn.Module):
    def __init__(self, a=1., trainable=True):
        super().__init__()
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))

    def forward(self, x):
        return torch.exp(-torch.sin(self.a*x))

# SIREN
class SirenActivation(nn.Module):
    def __init__(self, a=1., trainable=False):
        super().__init__()
        self.omega_0 = 30.
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))

    def forward(self, x):
        return torch.sin(self.a * self.omega_0 * x)

# WIRE
class WireActivation(nn.Module):
    def __init__(self, a=10., b=40., trainable=True):
        super().__init__()

        self.register_parameter('omega_0', nn.Parameter(a*torch.ones(1), trainable))
        self.register_parameter('scale_0', nn.Parameter(b*torch.ones(1), trainable))

    def forward(self, x):
        omega = self.omega_0 * x
        scale = self.scale_0 * x
        
        return torch.exp(1j*omega - scale.abs().square())

# INCODE
class IncodeActivation(nn.Module):
    def __init__(self, a=0.1993, b=0.0196, c=0.0588, d=0.0269, omega=30., trainable=True):
        super().__init__()
        self.omega_0 = omega
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))
        self.register_parameter('b', nn.Parameter(b*torch.ones(1), trainable))
        self.register_parameter('c', nn.Parameter(c*torch.ones(1), trainable))
        self.register_parameter('d', nn.Parameter(d*torch.ones(1), trainable))

    def forward(self, x):
        return torch.exp(self.a) * torch.sin(torch.exp(self.b) * self.omega_0 * x + self.c) + self.d