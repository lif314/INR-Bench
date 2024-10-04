
import torch.nn as nn

def get_kan_layer(kan_basis_type='bspline'):
    if kan_basis_type == 'bspline':
        from xModel.xKAN.bspine_kan import SplineKANLayer
        return SplineKANLayer
    elif kan_basis_type == 'grbf':
        from xModel.xKAN.grbf_kan import GRBFKANLayer
        return GRBFKANLayer
    elif kan_basis_type == 'rbf':
        from xModel.xKAN.rbf_kan import RBFKANLayer
        return RBFKANLayer
    elif kan_basis_type == 'fourier':
        from xModel.xKAN.fourier_kan import FourierKANLayer
        return FourierKANLayer
    elif kan_basis_type == 'taylor':
        from xModel.xKAN.taylor_kan import TaylorLayer
        return TaylorLayer
    elif kan_basis_type == 'fcn':
        from xModel.xKAN.fcn_kan import FCNKANLayer
        return FCNKANLayer
    elif kan_basis_type == 'fcn_interpo':
        from xModel.xKAN.fcn_kan import FCNKANInterpoLayer
        return FCNKANInterpoLayer
    elif kan_basis_type == 'chebyshev':
        from xModel.xKAN.chebyshev_kan import ChebyKANLayer
        return ChebyKANLayer
    elif kan_basis_type == 'jacobi':
        from xModel.xKAN.jacobi_kan import JacobiKANLayer
        return JacobiKANLayer
    elif kan_basis_type == 'bessel':
        from xModel.xKAN.bessel_kan import BesselKANLayer
        return BesselKANLayer
    elif kan_basis_type == 'chebyshev2':
        from xModel.xKAN.chebyshev2_kan import Cheby2KANLayer
        return Cheby2KANLayer
    elif kan_basis_type == 'finonacci':
        from xModel.xKAN.fibonacci_kan import FibonacciKANLayer
        return FibonacciKANLayer
    elif kan_basis_type == 'hermite':
        from xModel.xKAN.hermite_kan import HermiteKANLayer
        return HermiteKANLayer
    elif kan_basis_type == 'legendre':
        from xModel.xKAN.legendre_kan import LegendreKANLayer
        return LegendreKANLayer
    elif kan_basis_type == 'gegenbauer':
        from xModel.xKAN.gegenbauer_kan import GegenbauerKANLayer
        return GegenbauerKANLayer
    elif kan_basis_type == 'lucas':
        from xModel.xKAN.lucas_kan import LucasKANLayer
        return LucasKANLayer
    elif kan_basis_type == 'laguerre':
        from xModel.xKAN.laguerre_kan import LaguerreKANLayer
        return LaguerreKANLayer
    # TODO add wavelet kans
    elif kan_basis_type == 'mexican_hat':
        from xModel.xKAN.wav_kan import MexicanHatKANLayer
        return MexicanHatKANLayer
    elif kan_basis_type == 'morlet':
        from xModel.xKAN.wav_kan import MorletKANLayer
        return MorletKANLayer
    elif kan_basis_type == 'dog':
        from xModel.xKAN.wav_kan import DoGKANLayer
        return DoGKANLayer
    elif kan_basis_type == 'meyer':
        from xModel.xKAN.wav_kan import MeyerKANLayer
        return MeyerKANLayer
    elif kan_basis_type == 'shannon':
        from xModel.xKAN.wav_kan import ShannonKANLayer
        return ShannonKANLayer
    elif kan_basis_type == 'bump':
        from xModel.xKAN.wav_kan import BumpKANLayer
        return BumpKANLayer
    elif kan_basis_type == 'relu':
        from xModel.xKAN.relu_kan import ReLUKANLayer
        return ReLUKANLayer
    elif kan_basis_type == 'sine':
        from xModel.xKAN.sine_kan import SineKANLayer
        return SineKANLayer
    elif kan_basis_type == 'bsrbf':
        from xModel.xKAN.bsrbf_kan import BSRBFKANLayer
        return BSRBFKANLayer
    else:
        print("Not Implemented!!!")

from xPE import PosEncoding

class KAN(nn.Module):
    def __init__(self,
                 in_features=1,
                 hidden_features=64,
                 hidden_layers=3,
                 out_features=1,
                 input_grid_size=256,
                 hidden_grid_size=5,
                 output_grid_size=3,
                 basis="fourier",
                pos_encode_configs={'type': None}):
        super().__init__()

        KANLayer = get_kan_layer(kan_basis_type=basis)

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
       
        self.net.append(KANLayer(in_features, hidden_features, grid_size=input_grid_size))
        
        for _ in range(hidden_layers):
             self.net.append(KANLayer(hidden_features, hidden_features, grid_size=hidden_grid_size))

        self.net.append(KANLayer(hidden_features, out_features, grid_size=output_grid_size))

        self.net = nn.Sequential(*self.net)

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