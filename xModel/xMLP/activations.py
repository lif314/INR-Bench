import torch
from torch import nn
import torch.nn.functional as F

class SincActivation(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.where(x == 0, torch.tensor(1e-7), x)
        return torch.sin(torch.pi * x) / (torch.pi * x)

class GaussianActivation(nn.Module):
    def __init__(self, a=1.0, trainable=False):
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
class SineActivation(nn.Module):
    def __init__(self, w=30., trainable=False):
        super().__init__()
        self.register_parameter('w', nn.Parameter(w*torch.ones(1), trainable))

    def forward(self, x):
        return torch.sin(self.w * x)
    
class MSoftplusActivation(nn.Module):
    def __init__(self):
        super().__init__()
        self.softplus = nn.Softplus()
        self.cst = torch.log(torch.tensor(2.))

    def forward(self, input):
        return self.softplus(input) - self.cst
    
class SwishActivation(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        return input*torch.sigmoid(input)

# WIRE
class WireActivation(nn.Module):
    def __init__(self, a=10., b=40., trainable=True):
        super().__init__()

        self.register_parameter('omega_0', nn.Parameter(a*torch.ones(1), trainable))
        self.register_parameter('scale_0', nn.Parameter(b*torch.ones(1), trainable))

    def forward(self, x):
        omega = self.omega_0 * x
        scale = self.scale_0 * x
        
        return torch.exp(1j* omega - scale.abs().square())
    

class RealGaborActivation(nn.Module):
    '''
    Real Gabor Activation Function
    
    This activation function applies a Gabor transformation 
    using learnable frequency and scaling parameters.
    
    Inputs:
        omega: Frequency of Gabor sinusoid term
        scale: Scaling of Gabor Gaussian term
    '''
    
    def __init__(self, a=1.0, b=1.0, trainable=True):
        super().__init__()
        # Define trainable parameters
        self.omega = nn.Parameter(a*torch.ones(1), requires_grad=trainable)
        self.scale = nn.Parameter(b*torch.ones(1), requires_grad=trainable)

    def forward(self, x):
        omega_term = self.omega * x
        scale_term = self.scale * x.abs()

        return torch.cos(omega_term) * torch.exp(-(scale_term**2))
    
class ComplexGaborActivation(nn.Module):
    '''
    Complex Gabor Activation Function
    
    This activation function applies a complex Gabor transformation 
    using learnable frequency and scaling parameters.
    
    Inputs:
        omega: Frequency of Gabor sinusoid term
        sigma: Scaling of Gabor Gaussian term
    '''
    
    def __init__(self, a=1.0, b=1.0, trainable=True):
        super().__init__()
        self.omega = nn.Parameter(a*torch.ones(1), requires_grad=trainable)
        self.sigma = nn.Parameter(b*torch.ones(1), requires_grad=trainable)

    def forward(self, x):
        omega_term = self.omega * x
        scale_term = self.sigma * x.abs().square()
        
        return torch.exp(1j * omega_term - scale_term)
    
# INCODE
class ScaledSineActivation(nn.Module):
    def __init__(self, a=0.1993, b=0.0196, c=0.0588, d=0.0269, w=30., trainable=True):
        super().__init__()
        self.w = torch.tensor(w)
        self.register_parameter('a', nn.Parameter(a*torch.ones(1), trainable))
        self.register_parameter('b', nn.Parameter(b*torch.ones(1), trainable))
        self.register_parameter('c', nn.Parameter(c*torch.ones(1), trainable))
        self.register_parameter('d', nn.Parameter(d*torch.ones(1), trainable))

    def forward(self, x):
        return torch.exp(self.a) * torch.sin(torch.exp(self.b) * self.w * x + self.c) + self.d


"""
Elementwise nonlinear tensor operations.

code from neuromancer: https://github.com/pnnl/neuromancer
"""
def soft_exp(alpha, x):
    """
    Helper function for SoftExponential learnable activation class. Also used in neuromancer.operators.InterpolateAddMultiply
    :param alpha: (float) Parameter controlling shape of the function.
    :param x: (torch.Tensor) Arbitrary shaped tensor input
    :return: (torch.Tensor) Result of the function applied elementwise on the tensor.
    """
    if alpha == 0.0:
        return x
    elif alpha < 0.0:
        return -torch.log(1 - alpha * (x + alpha)) / alpha
    else:
        return (torch.exp(alpha * x) - 1) / alpha + alpha


class SoftExponential(nn.Module):
    """
    Soft exponential activation: https://arxiv.org/pdf/1602.01321.pdf
    """

    def __init__(self, alpha=0.0, tune_alpha=True):
        """

        :param alpha: (float) Value to initialize parameter controlling the shape of the function
        :param tune_alpha: (bool) Whether alpha is a learnable parameter or fixed
        """
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha), requires_grad=tune_alpha)

    def forward(self, x):
        """

        :param x: (torch.Tensor) Arbitrary shaped tensor
        :return: (torch.Tensor) Tensor same shape as input after elementwise application of soft exponential function
        """
        return soft_exp(self.alpha, x)


class BLU(nn.Module):
    """
    Bendable Linear Units: https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8913972
    """

    def __init__(self, tune_alpha=False, tune_beta=True):
        """

        :param tune_alpha: (bool) Whether alpha is learnable parameter or fixed
        :param tune_beta: (bool) Whether beta is a learnable parameter of fixed
        """
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(1.0), requires_grad=tune_alpha)
        self.beta = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        self.epsilon = 1e-7 if tune_alpha else 0.0
        self.epsilon = nn.Parameter(torch.tensor(self.epsilon), requires_grad=tune_beta)

    def forward(self, x):
        """

        :param x: (torch.Tensor) Arbitrary shaped input tensor
        :return: (torch.Tensor) Tensor same shape as input after bendable linear unit adaptation
        """
        return (
            self.beta
            * (torch.sqrt(x * x + self.alpha * self.alpha + 1e-7) - self.alpha)
            + x
        )


class APLU(nn.Module):
    """
    Adaptive Piecewise Linear Units: https://arxiv.org/pdf/1412.6830.pdf
    """

    def __init__(
        self,
        nsegments=2,
        alpha_reg_weight=1e-3,
        beta_reg_weight=1e-3,
        tune_alpha=True,
        tune_beta=True,
    ):
        """

        :param nsegments: (int) Number of segments in piecewise linear unit activation function
        :param alpha_reg_weight: (float) Strength of regularization on alpha parameter vector
        :param beta_reg_weight: (float) Strength of regularization on beta parameter vector
        :param tune_alpha: (bool) Whether to tune alpha of piecewise linear functions
        :param tune_beta: (bool) Whether to tune beta of piecewise linear functions
        """
        super().__init__()
        self.nsegments = nsegments
        self.alpha_reg_weight = alpha_reg_weight
        self.beta_reg_weight = beta_reg_weight
        self.alpha = nn.Parameter(torch.rand(nsegments), requires_grad=tune_alpha)
        self.beta = nn.Parameter(torch.rand(nsegments), requires_grad=tune_beta)

    def reg_error(self):
        """
        L2 regularization on parameters of piecewise linear activation
        :return: (float) Regularization penalty
        """
        return self.alpha_reg_weight * torch.norm(
            self.alpha
        ) + self.beta_reg_weight * torch.norm(self.beta)

    def forward(self, x):
        """

        :param x: (torch.Tensor) Arbitrary shaped tensor
        :return: (torch.Tensor) Tensor same shape as input after elementwise application of piecewise linear activation
        """
        y = F.relu(x)
        for i in range(self.nsegments):
            y += self.alpha[i] * F.relu(-x + self.beta[i])
        return y


class PReLU(nn.Module):
    """
    Parametric ReLU: https://arxiv.org/pdf/1502.01852.pdf
    """

    def __init__(self, tune_alpha=True, tune_beta=True):
        """

        :param tune_alpha: (bool) Whether to tune slope on negative range elements
        :param tune_beta: (bool) Whether to tune slope on positive range elements
        """
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(1.0), requires_grad=tune_alpha)
        self.beta = nn.Parameter(torch.tensor(0.0), requires_grad=tune_beta)

    def forward(self, x):
        """

        :param x: (torch.Tensor) Arbitrary shaped input tensor
        :return: (torch.Tensor) Tensor same shape as input after parametric ReLU activation.
        """
        neg = self.alpha * -F.relu(-x)
        pos = self.beta * F.relu(x)
        return neg + pos


class PELU(nn.Module):
    """
    Parametric Exponential Linear Units: https://arxiv.org/pdf/1605.09332.pdf
    """

    def __init__(self, tune_alpha=True, tune_beta=True):
        """

        :param tune_alpha: (bool) Whether to tune alpha of parametric ELU functions
        :param tune_beta: (bool) Whether to tune beta of parametric ELU functions
        """
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(-1.), requires_grad=tune_alpha)
        self.beta = nn.Parameter(torch.tensor(-1.), requires_grad=tune_beta)

    def forward(self, x):
        """

        :param x: (torch.Tensor) Arbitrary shaped input tensor
        :return: (torch.Tensor) Tensor same shape as input after parametric ELU activation.
        """
        posx = F.relu(x)
        negx = F.relu(-x)
        return (self.alpha / self.beta) * posx + self.alpha * (
            torch.exp(negx / self.beta) - 1
        )


class RectifiedSoftExp(nn.Module):
    """
    Mysterious unexplained implementation of Soft Exponential ported from author's Keras code:
    https://github.com/thelukester92/2019-blu/blob/master/python/activations/softexp.py
    """

    def __init__(self, tune_alpha=True):
        """

        :param tune_alpha: (bool) Whether alpha is a learnable parameter or fixed
        """
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.0), requires_grad=tune_alpha)
        self.epsilon = 1e-7

    def forward(self, x):
        """

        :param x: (torch.Tensor) Arbitrary shaped tensor
        :return: (torch.Tensor) Tensor same shape as input after elementwise application of soft exponential function
        """
        neg_alpha = F.relu(-torch.clamp(self.alpha, -1, 1)) + self.epsilon()
        pos_alpha = F.relu(torch.clamp(self.alpha, -1, 1)) + self.epsilon()
        pos_x = F.relu(x) + self.epsilon()
        log = torch.log(neg_alpha * pos_x + 1) / neg_alpha
        exp = (torch.exp(pos_alpha * pos_x) - 1) / pos_alpha
        return log + exp


class SmoothedReLU(nn.Module):
    """
    ReLU with a quadratic region in [0,d]; Rectified Huber Unit;
    Used to make the Lyapunov function continuously differentiable
    https://arxiv.org/pdf/2001.06116.pdf
    """
    def __init__(self, d=1.0, tune_d=True):
        """

        :param d:
        :param tune_d:
        """
        super().__init__()
        self.d = nn.Parameter(torch.tensor(d), requires_grad=tune_d)

    def forward(self, x):
        alpha = 1.0 / F.softplus(self.d)
        beta = - F.softplus(self.d) / 2
        return torch.max(torch.clamp(torch.sign(x) * torch.div(alpha, 2.0) * x ** 2, min=0, max=-beta.item()), x + beta)