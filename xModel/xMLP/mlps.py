from functools import partial
from typing import Literal, Optional, Set, Tuple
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

        nls_and_inits = \
        {
            'relu':(nn.ReLU(inplace=True), init_weights_normal),
            'sigmoid':(nn.Sigmoid(), init_weights_xavier),
            'sine':(SineActivation(a=kwargs['a'], w0=kwargs['sine_w0'], trainable=False), partial(init_weights_sine, w0=kwargs['sine_w0'])),
            'scaled-sine':(ScaledSineActivation(w0=kwargs['sine_w0'],trainable=True), partial(init_weights_sine, w0=kwargs['sine_w0'])),
            'tanh':(nn.Tanh(), init_weights_xavier),
            'selu':(nn.SELU(inplace=True), init_weights_selu),
            'gelu': (nn.GELU(), None),
            'elu':(nn.ELU(inplace=True), init_weights_elu),
            'prelu':(nn.PReLU(), init_weights_normal),
            'silu':(nn.SiLU(inplace=True), init_weights_normal),
            'softplus':(nn.Softplus(), init_weights_normal),
            'swish': (SwishActivation(), init_weights_selu),
            'msoftplus': (MSoftplusActivation(), init_weights_normal),
            'sinc':(SincActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal),
            'gaussian':(GaussianActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal),
            'quadratic':(QuadraticActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal),
            'multi-quadratic':(MultiQuadraticActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal),
            'laplacian':(LaplacianActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal),
            'super-gaussian':(SuperGaussianActivation(a=kwargs['a'], b=kwargs['b'], trainable=act_trainable), init_weights_normal),
            'expsin':(ExpSinActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal),
            'gabor-wavelet':(WireActivation(trainable=True), init_weights_normal),
            "softexp": (SoftExponential(), None),
            "blu": (BLU(), None),
            "aplu": (APLU(), None),
            "pelu": (PELU(), None),
            "rrelu": (nn.RReLU(inplace=True), None),
            "hardtanh": (nn.Hardtanh(inplace=True), None),
            "relu6": (nn.ReLU6(inplace=True), None),
            "hardsigmoid": (nn.Hardsigmoid(), None),
            "hardswish": (nn.Hardswish(), None),
            "celu": (nn.CELU(), None),
            "hardshrink": (nn.Hardshrink(), None),
            "leakyrelu": (nn.LeakyReLU(), None),
            "logsigmoid": (nn.LogSigmoid(), None),
            "softshrink": (nn.Softshrink(), None),
            "softsign": (nn.Softsign(), None),
            "tanhshrink": (nn.Tanhshrink(), None),
            "smoothedrelu": (SmoothedReLU(), None),
            "gabor": (Gabor(), None),
            "dualrbf": (DualRbf(), None)
        }

        nl,  self.weight_init = nls_and_inits[act]
        if(act == 'sine' or act == "scaled-sine"):
                self.first_layer_init = init_weights_sine_first
        else:
            self.first_layer_init = None
    
        self.net = []
        if norm_type == 'none':
            self.net.append(nn.Sequential(
                nn.Linear(in_features, hidden_features),
                nl
            ))

            for i in range(hidden_layers):
                self.net.append(nn.Sequential(
                    nn.Linear(hidden_features, hidden_features),
                    nl
                ))
        else:
            self.net.append(nn.Sequential(
                nn.Linear(in_features, hidden_features),
                norm_factory(norm_type, dim=hidden_features),
                nl
            ))

            for i in range(hidden_layers):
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
