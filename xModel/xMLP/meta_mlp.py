from torch import nn
from xModel.xMLP.weight_init import *
from xModel.xMLP.activations import *

def get_meta_mlp(kwargs, act_trainable):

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
                'learnable-sine':(IncodeActivation(omega=kwargs['hidden_omega_0'],trainable=True), init_weights_sine, init_weights_sine_first),
            }
    
    return nls_and_inits