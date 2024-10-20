from functools import partial
from typing import Optional
from jaxtyping import Float
from torch import Tensor, nn
from xModel.xMLP.weight_init import *
from xModel.xMLP.activations import *
from xModel.normalization import norm_factory
from xModel.xMLP.ntk_activations import Gabor, DualRbf

class CoordinateMLP(nn.Module):
    def __init__(self,
                 in_features=1,
                 out_features=1,
                 hidden_layers=4,
                 hidden_features=256,
                 act='relu',
                 act_trainable=False,
                 outermost_linear=False,
                 norm_type = "none",
                 out_activation: Optional[nn.Module] = None,
                 **kwargs):
        super().__init__()
        self.out_activation = out_activation
        self.act = act

        nls_and_inits = \
        {
            # ReLU
            'relu':(nn.ReLU(inplace=True), init_weights_normal),
            'prelu':(nn.PReLU(), init_weights_normal),
            'selu':(nn.SELU(inplace=True), init_weights_normal), # normal('relu') is better than normal('selu')
            'gelu': (nn.GELU(), init_weights_normal),
            'elu':(nn.ELU(inplace=True), init_weights_elu),
            "blu": (BLU(), init_weights_normal),
            "pelu": (PELU(tune_alpha=act_trainable, tune_beta=act_trainable), init_weights_normal),
            "rrelu": (nn.RReLU(inplace=True), init_weights_normal),
            "relu6": (nn.ReLU6(inplace=True), init_weights_normal),
            "leakyrelu": (nn.LeakyReLU(), partial(init_weights_normal, nonlinearity='leaky_relu')),
            "smoothedrelu": (SmoothedReLU(), init_weights_normal),
            'silu':(nn.SiLU(inplace=True), init_weights_normal),
            # Sine
            'sine':(SineActivation(w=kwargs['sine_w'], trainable=act_trainable), partial(init_weights_sine, w=kwargs['sine_w'])),
            'scaled-sine':(ScaledSineActivation(w=kwargs['sine_w'],trainable=True), partial(init_weights_sine, w=kwargs['sine_w'])),
            "dualrbf": (DualRbf(trainable=act_trainable), None),
            # Gaussian
            'gaussian':(GaussianActivation(a=kwargs['gaussian_a'], trainable=act_trainable), init_weights_normal), # # normal init is more better than xavier
            'laplacian':(LaplacianActivation(a=kwargs['gaussian_a'], trainable=act_trainable), init_weights_normal),
            'super-gaussian':(SuperGaussianActivation(a=kwargs['gaussian_a'], b=kwargs['gaussian_b'], trainable=act_trainable), init_weights_normal),
            # Quadratic
            'quadratic':(QuadraticActivation(a=kwargs['quadratic_a'], trainable=act_trainable), init_weights_normal),
            'multi-quadratic':(MultiQuadraticActivation(a=kwargs['quadratic_a'], trainable=act_trainable), init_weights_normal),
            # Exp * Sine(Cos)
            'expsin':(ExpSinActivation(a=kwargs['gabor_a'], trainable=act_trainable), init_weights_normal), # a=1.0 is better
            'realgabor':(RealGaborActivation(a=kwargs['gabor_a'], b=kwargs['gabor_b'], trainable=act_trainable), init_weights_normal),
            "gabor": (Gabor(), None),
            'sinc':(SincActivation(), init_weights_normal),
            # complex need new model arch
            # 'complexgabor':(ComplexGaborActivation(trainable=False), init_weights_normal),
            # Others
            'sigmoid':(nn.Sigmoid(), partial(init_weights_normal, nonlinearity='sigmoid')),
            'tanh':(nn.Tanh(), init_weights_normal), # normal init is more better than xavier
            'softplus':(nn.Softplus(), init_weights_normal), # normal init is more better than xavier
            'swish': (SwishActivation(), init_weights_normal), # normal init is more better than init_weights_selu
            'msoftplus': (MSoftplusActivation(), init_weights_normal),
            "softexp": (SoftExponential(), None),
            "hardtanh": (nn.Hardtanh(inplace=True), init_weights_normal), # normal is better
        }

        nl,  self.weight_init = nls_and_inits[act]

        # First layer init for Sine-type activation functions
        self.first_sine_nl = None
        self.first_layer_init = None
        if(act == 'sine' or act == "scaled-sine"):
            self.first_layer_init = init_weights_sine_first
            if kwargs['sine_w0'] != kwargs['sine_w']:
                self.first_sine_nl = SineActivation(w=kwargs['sine_w0'])
    
        self.net = []
        if norm_type == 'none':
            self.net.append(nn.Sequential(
                nn.Linear(in_features, hidden_features),
                nl if self.first_sine_nl == None else self.first_sine_nl
            ))

            for _ in range(hidden_layers):
                self.net.append(nn.Sequential(
                    nn.Linear(hidden_features, hidden_features),
                    nl
                ))
        else:
            self.net.append(nn.Sequential(
                nn.Linear(in_features, hidden_features),
                norm_factory(norm_type, dim=hidden_features),
                nl if self.first_sine_nl == None else self.first_sine_nl
            ))

            for _ in range(hidden_layers):
                self.net.append(nn.Sequential(
                    nn.Linear(hidden_features, hidden_features),
                    norm_factory(norm_type, dim=hidden_features),
                    nl
                ))

        if outermost_linear:
            self.net.append(nn.Sequential(
                nn.Linear(hidden_features, out_features)))
        else:
            self.net.append(nn.Sequential(
                nn.Linear(hidden_features, out_features),
                nl
            ))

        self.net = nn.Sequential(*self.net)

        if self.weight_init is not None:
            self.net.apply(self.weight_init)

        if self.first_layer_init is not None: # Apply special initialization to first layer, if applicable.
            self.net[0].apply(self.first_layer_init)

    def forward(self, x: Float[Tensor, "*bs in_dim"]) -> Float[Tensor, "*bs out_dim"]:
        """Process input with a multilayer perceptron.

        Args:
            in_tensor: Network input

        Returns:
            MLP network output
        """
        x = self.net(x)
        if self.out_activation is not None:
            x = self.out_activation(x)
        if self.act == "complexgabor":
            return x.real
        return x

# from https://github.com/boschresearch/multiplicative-filter-networks/blob/main/mfn/mfn.py    
class MFNBase(nn.Module):

    def __init__(self, hidden_size, out_size, n_layers, weight_scale,
                 bias=True, output_act=False):
        super().__init__()

        self.linear = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias) for _ in range(n_layers)]
        )

        self.output_linear = nn.Linear(hidden_size, out_size)

        self.output_act = output_act

        self.linear.apply(mfn_weights_init)
        self.output_linear.apply(mfn_weights_init)

    def forward(self, x):

        out = self.filters[0](x)
        for i in range(1, len(self.filters)):
            out = self.filters[i](x) * self.linear[i - 1](out)
        out = self.output_linear(out)

        if self.output_act:
            out = torch.sin(out)

        return out
    
class FourierLayer(nn.Module):

    def __init__(self, in_features, out_features, weight_scale, quantization_interval=2*np.pi):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

        r = 2*weight_scale[0] / quantization_interval
        assert math.isclose(r, round(r)), \
               'weight_scale should be divisible by quantization interval'

        # sample discrete uniform distribution of frequencies
        for i in range(self.linear.weight.data.shape[1]):
            init = torch.randint_like(self.linear.weight.data[:, i],
                                      0, int(2*weight_scale[i] / quantization_interval)+1)
            init = init * quantization_interval - weight_scale[i]
            self.linear.weight.data[:, i] = init

        self.linear.weight.requires_grad = False
        self.linear.bias.data.uniform_(-np.pi, np.pi)
        return

    def forward(self, x):
        return torch.sin(self.linear(x))


class GaborLayer(nn.Module):
    """
    Gabor-like filter as used in GaborNet.
    """

    def __init__(self, in_features, out_features, weight_scale, alpha=1.0, beta=1.0):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.mu = nn.Parameter(2 * torch.rand(out_features, in_features) - 1)
        self.gamma = nn.Parameter(
            torch.distributions.gamma.Gamma(alpha, beta).sample((out_features,))
        )
        self.linear.weight.data *= weight_scale * torch.sqrt(self.gamma[:, None])
        self.linear.bias.data.uniform_(-np.pi, np.pi)
        return

    def forward(self, x):
        D = (
            (x ** 2).sum(-1)[..., None]
            + (self.mu ** 2).sum(-1)[None, :]
            - 2 * x @ self.mu.T
        )
        return torch.sin(self.linear(x)) * torch.exp(-0.5 * D * self.gamma[None, :])


class GaborNet(MFNBase):
    def __init__(
        self,
        in_size,
        out_size,
        hidden_size=256,
        n_layers=4,
        input_scale=256.0,
        weight_scale=1.0,
        alpha=6.0,
        beta=1.0,
        bias=True,
        output_act=False,
    ):
        super().__init__(
            hidden_size, out_size, n_layers, weight_scale, bias, output_act
        )
        self.filters = nn.ModuleList(
            [
                GaborLayer(
                    in_size,
                    hidden_size,
                    input_scale / np.sqrt(n_layers + 1),
                    alpha / (n_layers + 1),
                    beta,
                )
                for _ in range(n_layers + 1)
            ]
        )


class BACON(MFNBase):
    def __init__(self,
                 in_size,
                 hidden_size,
                 out_size,
                 hidden_layers=3,
                 weight_scale=1.0,
                 bias=True,
                 output_act=False,
                 frequency=(128, 128),
                 quantization_interval=2*np.pi,  # assumes data range [-.5,.5]
                 centered=True,
                 is_sdf=False,
                 reuse_filters=False,
                 **kwargs):

        super().__init__(hidden_size, out_size, hidden_layers,
                         weight_scale, bias, output_act)

        self.quantization_interval = quantization_interval
        self.hidden_layers = hidden_layers
        self.hidden_size = hidden_size
        self.centered = centered
        self.frequency = frequency
        self.is_sdf = is_sdf
        self.reuse_filters = reuse_filters
        self.in_size = in_size

        # we need to multiply by this to be able to fit the signal
        input_scale = [round((np.pi * freq / (hidden_layers + 1))
                       / quantization_interval) * quantization_interval for freq in frequency]

        self.filters = nn.ModuleList([
                FourierLayer(in_size, hidden_size, input_scale,
                             quantization_interval=quantization_interval)
                for i in range(hidden_layers + 1)])

    def forward_mfn(self, coords):

        if self.reuse_filters:
            filter_outputs = 3 * [self.filters[2](coords), ] + \
                             2 * [self.filters[4](coords), ] + \
                             2 * [self.filters[6](coords), ] + \
                             2 * [self.filters[8](coords), ]

            out = filter_outputs[0]
            for i in range(1, len(self.filters)):
                out = filter_outputs[i] * self.linear[i - 1](out)
        else:
            out = self.filters[0](coords)
            for i in range(1, len(self.filters)):
                out = self.filters[i](coords) * self.linear[i - 1](out)

        out = self.output_linear(out)

        if self.output_act:
            out = torch.sin(out)

        return out

    def forward(self, x):

        out = self.forward_mfn(x)

        return {'model_in': x, 'model_out': out}
