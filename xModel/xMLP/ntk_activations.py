import torch
from torch import nn
import numpy as np
import functools
import operator as op


class ABRelu(nn.Module):
    def __init__(self, a: float, b: float, trainable: bool = False):
        """
        ABReLU nonlinearity, i.e. `a * min(x, 0) + b * max(x, 0)`.

        Args:
            a: Initial slope for `x < 0`.
            b: Initial slope for `x > 0`.
            trainable: If True, the slopes `a` and `b` are learnable parameters.
        """
        super(ABRelu, self).__init__()
        if trainable:
            self.a = nn.Parameter(torch.tensor(a, dtype=torch.float32))
            self.b = nn.Parameter(torch.tensor(b, dtype=torch.float32))
        else:
            self.a = torch.tensor(a, dtype=torch.float32, requires_grad=False)
            self.b = torch.tensor(b, dtype=torch.float32, requires_grad=False)

    def forward(self, x):
        negative_part = torch.minimum(x, torch.tensor(0.0, device=x.device))
        positive_part = torch.maximum(x, torch.tensor(0.0, device=x.device))
        return self.a * negative_part + self.b * positive_part

# ReLU activation: Equivalent to ABRelu(0, 1)
def Relu(trainable: bool = False):
    """
    ReLU nonlinearity.
    Args:
        trainable: If True, allows the slope `b` to be trainable.
    """
    return ABRelu(0, 1, trainable)

# Leaky ReLU activation: Equivalent to ABRelu(alpha, 1)
def LeakyRelu(alpha: float, trainable: bool = False):
    """
    Leaky ReLU nonlinearity, i.e. `alpha * min(x, 0) + max(x, 0)`.
    
    Args:
        alpha: Slope for `x < 0`.
        trainable: If True, allows the slopes to be trainable.
    """
    return ABRelu(alpha, 1, trainable)

# Absolute value activation: Equivalent to ABRelu(-1, 1)
def Abs(trainable: bool = False):
    """
    Absolute value nonlinearity.
    
    Args:
        trainable: If True, allows the slopes to be trainable.
    """
    return ABRelu(-1, 1, trainable)


class Sign(nn.Module):
    def __init__(self):
        """
        Sign function.
        Returns -1 for negative numbers, 1 for positive numbers, and 0 for zeros.
        """
        super(Sign, self).__init__()

    def forward(self, x):
        return torch.sign(x)
    

class Exp(nn.Module):
    def __init__(self, a: float = 1.0, b: float = 1.0, trainable: bool = False):
        """
        Elementwise natural exponent function `a * exp(b * x)`.

        Args:
            a: Initial coefficient for the exponential function.
            b: Initial coefficient for the input scaling.
            trainable: If True, `a` and `b` are learnable parameters.
        """
        super(Exp, self).__init__()
        if trainable:
            self.a = nn.Parameter(torch.tensor(a, dtype=torch.float32))
            self.b = nn.Parameter(torch.tensor(b, dtype=torch.float32))
        else:
            self.a = torch.tensor(a, dtype=torch.float32, requires_grad=False)
            self.b = torch.tensor(b, dtype=torch.float32, requires_grad=False)

    def forward(self, x):
        # Apply the elementwise exponential function
        return self.a * torch.exp(self.b * x)
    

class GaussianActivation(nn.Module):
    def __init__(self, a: float = 1.0, b: float = -1.0, trainable: bool = False):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(a), requires_grad=trainable)
        self.b = nn.Parameter(torch.tensor(b), requires_grad=trainable)

    def forward(self, x):
        return self.a * torch.exp(self.b * x ** 2)
    

class HermiteActivation(nn.Module):
    def __init__(self, degree: int, trainable: bool = False):
        """
        Hermite polynomial activation with optional trainable coefficients.
        
        Args:
            degree (int): Degree of the Hermite polynomial.
            trainable (bool): If True, make the polynomial coefficients trainable.
        """
        super().__init__()
        if degree < 0:
            raise ValueError("`degree` must be a non-negative integer.")
        
        # Generate the Hermite polynomial coefficients
        p = np.polynomial.hermite_e.herme2poly([0] * degree + [1])[::-1]
        self.p = nn.Parameter(torch.tensor(p, dtype=torch.float32), requires_grad=trainable) 
    
        # Coefficient for normalizing the output
        self.coeff = torch.sqrt(torch.tensor(float(functools.reduce(op.mul, range(1, degree + 1), 1))))

    def forward(self, x):
        # Manually evaluate the polynomial since torch.polyval doesn't exist
        result = self.p[0] * torch.ones_like(x)
        for coeff in self.p[1:]:
            result = result * x + coeff
        
        return result / self.coeff
    

class Monomial(nn.Module):
    def __init__(self, degree: int):
        """
        Monomial activation function, i.e., `x^degree`.
        
        Args:
            degree (int): An integer between 0 and 5.
        """
        super().__init__()
        if degree not in [0, 1, 2, 3, 4, 5]:
            raise NotImplementedError('The `degree` must be an integer between 0 and 5.')
        
        self.degree = degree

    def forward(self, x):
        """
        Forward pass that applies the monomial function.
        
        Args:
            x (torch.Tensor): Input tensor.
        
        Returns:
            torch.Tensor: Output tensor after applying `x^degree`.
        """
        return x ** self.degree


class RectifiedMonomial(nn.Module):
    def __init__(self, degree: int):
        """
        Rectified monomial activation function, i.e., `(x >= 0) * x^degree`.
        
        Args:
            degree (int): A non-negative integer power.
        """
        super().__init__()
        if degree < 0:
            raise ValueError('`degree` must be a non-negative integer.')
        
        self.degree = degree

    def forward(self, x):
        """
        Forward pass that applies the rectified monomial function.
        
        Args:
            x (torch.Tensor): Input tensor.
        
        Returns:
            torch.Tensor: Output tensor after applying `(x >= 0) * x^degree`.
        """
        return torch.where(x >= 0, x ** self.degree, torch.zeros_like(x))
    

class Sine(nn.Module):
    def __init__(self, a: float = 1.0, b: float = 1.0, c: float = 0.0, trainable: bool = True):
        """
        Affine transform of the sine nonlinearity, i.e., `a * sin(b * x + c)`.

        Args:
            a (float): Output scale.
            b (float): Input scale.
            c (float): Input phase shift.
            trainable (bool): If True, make the parameters trainable.
        """
        super().__init__()
        # Register parameters as trainable if specified
        self.a = nn.Parameter(torch.tensor(a), requires_grad=trainable)
        self.b = nn.Parameter(torch.tensor(b), requires_grad=trainable)
        self.c = nn.Parameter(torch.tensor(c), requires_grad=trainable)

    def forward(self, x):
        """
        Forward pass that applies the sine function with affine transformation.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the affine sine transformation.
        """
        return self.a * torch.sin(self.b * x + self.c)
    
class Erf(nn.Module):
    def __init__(self, a: float = 1.0, b: float = 1.0, c: float = 0.0, trainable: bool = True):
        """
        Affine transform of the Erf nonlinearity, i.e., `a * Erf(b * x) + c`.

        Args:
            a (float): Output scale.
            b (float): Input scale.
            c (float): Output shift.
            trainable (bool): If True, make the parameters trainable.
        """
        super().__init__()
        # Register parameters as trainable if specified
        self.a = nn.Parameter(torch.tensor(a), requires_grad=trainable)
        self.b = nn.Parameter(torch.tensor(b), requires_grad=trainable)
        self.c = nn.Parameter(torch.tensor(c), requires_grad=trainable)

    def forward(self, x):
        """
        Forward pass that applies the Erf function with affine transformation.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the affine Erf transformation.
        """
        return self.a * torch.erf(self.b * x) + self.c
    
def Sigmoid_like():
  """A sigmoid like function `f(x) = .5 * erf(x / 2.4020563531719796) + .5`.

  The constant `2.4020563531719796` is chosen so that the squared loss between
  this function and the ground truth sigmoid is minimized on the interval
  `[-5, 5]`; see
  https://gist.github.com/SiuMath/679e8bb4bce13d5f2383a27eca649575.

  Returns:
    `(init_fn, apply_fn, kernel_fn)`.
  """
  return Erf(a=0.5, b=1/2.4020563531719796, c=0.5)


class Gabor(nn.Module):
    def __init__(self):
        """
        Gabor function defined as `exp(-x^2) * sin(x)`.
        """
        super(Gabor, self).__init__()

    def forward(self, x):
        """
        Forward pass that applies the Gabor function.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the Gabor function.
        """
        return torch.exp(-x ** 2) * torch.sin(x)
    

class Gelu(nn.Module):
    def __init__(self, approximate: bool = False):
        """
        GELU activation function.

        Args:
            approximate (bool): If True, computes an approximation via tanh.
        """
        super(Gelu, self).__init__()
        self.approximate = approximate

    def forward(self, x):
        """
        Forward pass that applies the GELU function.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the GELU function.
        """
        if self.approximate:
            # Approximation of GELU using tanh
            return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2 / torch.pi)) * (x + 0.044715 * x ** 3)))
        else:
            # Exact GELU
            return 0.5 * x * (1 + torch.erf(x / torch.sqrt(torch.tensor(2.0))))
        
class Cos(nn.Module):
    def __init__(self, a: float = 1.0, b: float = 1.0, c: float = 0.0, trainable: bool = False):
        """
        Affine transform of `Cos` nonlinearity, i.e. `a * cos(b * x + c)`.

        Args:
            a (float): Output scale.
            b (float): Input scale.
            c (float): Input phase shift.
            trainable (bool): If True, make the parameters trainable.
        """
        super(Cos, self).__init__()
        self.a = nn.Parameter(torch.tensor(a), requires_grad=trainable)
        self.b = nn.Parameter(torch.tensor(b), requires_grad=trainable)
        self.c = nn.Parameter(torch.tensor(c), requires_grad=trainable)

    def forward(self, x):
        """
        Forward pass that applies the cosine transformation.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the cosine transformation.
        """
        return self.a * torch.cos(self.b * x + self.c)




class DualRbf(nn.Module):
    def __init__(self, gamma: float = 16.0, trainable: bool = False):
        """
        Dual activation function for normalized RBF or squared exponential kernel.
        
        Args:
            gamma (float): Related to characteristic length-scale (l) that controls width of the kernel,
                           where `gamma = 1 / (2 l^2)`.
            trainable (bool): If True, make gamma a trainable parameter.
        """
        super(DualRbf, self).__init__()
        if trainable:
            self.gamma = nn.Parameter(torch.tensor(gamma))
        else:
            self.gamma = torch.tensor(gamma, requires_grad=False)

    def forward(self, x):
        """
        Forward pass that applies the RBF transformation.
        
        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying the RBF transformation.
        """
        return torch.sqrt(torch.tensor(2.0)) * torch.sin(torch.sqrt(2 * self.gamma) * x + (torch.pi / 4))
