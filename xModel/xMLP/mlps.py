from torch import nn
from xModel.xMLP.weight_init import *
from xModel.xMLP.activations import *

class MLP(nn.Module):
    def __init__(self,
                 in_features=1,
                 out_features=1,
                 hidden_layers=4,
                 hidden_features=256,
                 act='relu',
                 act_trainable=False,
                 outermost_linear=True,
                 **kwargs):
        super().__init__()

        nls_and_inits = {
            'elu':(nn.ELU(inplace=True), init_weights_elu, None),
            'relu':(nn.ReLU(inplace=True), init_weights_normal, None),
            'prelu':(nn.PReLU(), init_weights_normal, None),
            'selu':(nn.SELU(inplace=True), init_weights_selu, None),
            'silu':(nn.SiLU(inplace=True), init_weights_normal, None),
            'tanh':(nn.Tanh(), init_weights_xavier, None),
            'sigmoid':(nn.Sigmoid(), init_weights_xavier, None),
            'softplus':(nn.Softplus(), init_weights_normal, None),
            'sinc':(SincActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal, None),
            'gaussian':(GaussianActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal, None),
            'quadratic':(QuadraticActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal, None),
            'multi-quadratic':(MultiQuadraticActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal, None),
            'laplacian':(LaplacianActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal, None),
            'super-gaussian':(SuperGaussianActivation(a=kwargs['a'], b=kwargs['b'], trainable=act_trainable), init_weights_normal, None),
            'expsin':(ExpSinActivation(a=kwargs['a'], trainable=act_trainable), init_weights_normal, None),
            'sine':(SirenActivation(a=kwargs['a'], trainable=False), init_weights_sine, init_weights_sine_first),
            'sine_normal':(SirenActivation(a=kwargs['a'], trainable=False), init_weights_normal, None),
            'sine_xavier':(SirenActivation(a=kwargs['a'], trainable=False), init_weights_xavier, None),
            'gabor-wavelet':(WireActivation(trainable=True), init_weights_normal, None),
            # 'learnable-sine':(IncodeActivation(omega=kwargs['hidden_omega_0'],trainable=True), init_weights_sine, init_weights_sine_first),
        }

        nl, nl_weight_init, first_layer_init = nls_and_inits[act]

        self.weight_init = nl_weight_init

        self.net = []
        self.net.append(MetaSequential(
            BatchLinear(in_features, hidden_features), nl
        ))

        for i in range(hidden_layers):
            self.net.append(MetaSequential(
                BatchLinear(hidden_features, hidden_features), nl
            ))

        if outermost_linear:
            self.net.append(MetaSequential(BatchLinear(hidden_features, out_features)))
        else:
            self.net.append(MetaSequential(
                BatchLinear(hidden_features, out_features), nl
            ))

        self.net = MetaSequential(*self.net)
        if self.weight_init is not None:
            self.net.apply(self.weight_init)

        if first_layer_init is not None: # Apply special initialization to first layer, if applicable.
            self.net[0].apply(first_layer_init)

    def forward(self, x):
        return self.net(x)
    