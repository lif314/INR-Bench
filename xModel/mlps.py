from torch import nn
from xModel.xMLP.weight_init import *
from xModel.xMLP.activations import *
from xPE import PosEncoding

# usually used in NeRF (3D task)
# from xPE import encodings as encoding

class MLP(nn.Module):
    def __init__(self,
                 in_features=1,
                 out_features=1,
                 hidden_layers=4,
                 hidden_features=256,
                 act='relu',
                 act_trainable=False,
                 outermost_linear=True,
                 pos_encode_configs={'type': None},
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

        # self.pos_encode = True
        # self.positional_encoding = encoding.NeRFEncoding(
        #     in_dim=in_features,
        #     num_frequencies=11,
        #     min_freq_exp=0,
        #     max_freq_exp=6,
        #     include_input=True
        # )

        # self.positional_encoding = encoding.RFFEncoding(
        #     in_dim=in_features,
        #     num_frequencies=8,
        #     scale=10
        # )

        # in_dim must 3
        # self.positional_encoding = encoding.HashEncoding(
        #     num_levels=8,
        #     min_res=2,
        #     max_res=128,
        #     log2_hashmap_size=4,
        #     features_per_level=3,
        #     hash_init_scale=0.001
        # )

        # Direction input should have three dimensions
        # self.positional_encoding = encoding.SHEncoding(
        #     levels=4
        # )

        # in_features = self.positional_encoding.get_out_dim()

        self.pos_encode = pos_encode_configs['type']
        if self.pos_encode in PosEncoding().encoding_dict.keys():
            self.positional_encoding = PosEncoding(self.pos_encode).run(in_features=in_features, pos_encode_configs=pos_encode_configs)
            in_features = self.positional_encoding.out_dim
        elif self.pos_encode == None:
            self.pos_encode = False
        else:
            assert "Invalid pos_encode. Choose from: [frequency, gaussian]"

        if self.pos_encode:
            print("PE Dim: ", self.positional_encoding.out_dim)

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
        # Enables us to compute gradients w.r.t. coordinates
        coords_org = x.clone().detach().requires_grad_(True)
        coords = coords_org
        
        output = None
        if x.dim() == 3:
            coords = coords.squeeze(0)
            if self.pos_encode:
                coords = self.positional_encoding(coords)
            output = self.net(coords).unsqueeze(0)
        else:
            if self.pos_encode:
                coords = self.positional_encoding(coords)
            output = self.net(coords)
        
        return {'model_in': coords_org, 'model_out':  output}


        # if self.pos_encode:
        #     x = self.positional_encoding(x)
        # return self.net(x)
    