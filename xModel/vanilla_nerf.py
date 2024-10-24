import torch
import torch.nn as nn
from xModel.xMLP.mlps import CoordinateMLP
from xModel.xKAN.kans import CoordinateKAN

class Embedding(nn.Module):
    def __init__(self, in_channels, N_freqs, logscale=True):
        """
        Defines a function that embeds x to (x, sin(2^k x), cos(2^k x), ...)
        in_channels: number of input channels (3 for both xyz and direction)
        """
        super(Embedding, self).__init__()
        self.N_freqs = N_freqs
        self.in_channels = in_channels
        self.funcs = [torch.sin, torch.cos]
        self.out_channels = in_channels*(len(self.funcs)*N_freqs+1)

        if logscale:
            self.freq_bands = 2**torch.linspace(0, N_freqs-1, N_freqs)
        else:
            self.freq_bands = torch.linspace(1, 2**(N_freqs-1), N_freqs)

    def forward(self, x):
        """
        Embeds x to (x, sin(2^k x), cos(2^k x), ...) 
        Different from the paper, "x" is also in the output
        See https://github.com/bmild/nerf/issues/12

        Inputs:
            x: (B, self.in_channels)

        Outputs:
            out: (B, self.out_channels)
        """
        out = [x]
        for freq in self.freq_bands:
            for func in self.funcs:
                out += [func(freq*x)]

        return torch.cat(out, -1)


# class NeRF(nn.Module):
#     def __init__(self,
#                  D=8, W=256,
#                  in_channels_xyz=63, in_channels_dir=27, 
#                  skips=[4]):
#         """
#         D: number of layers for density (sigma) encoder
#         W: number of hidden units in each layer
#         in_channels_xyz: number of input channels for xyz (3+3*10*2=63 by default)
#         in_channels_dir: number of input channels for direction (3+3*4*2=27 by default)
#         skips: add skip connection in the Dth layer
#         """
#         super(NeRF, self).__init__()
#         self.D = D
#         self.W = W
#         self.in_channels_xyz = in_channels_xyz
#         self.in_channels_dir = in_channels_dir
#         self.skips = skips

#         # xyz encoding layers
#         for i in range(D):
#             if i == 0:
#                 layer = nn.Linear(in_channels_xyz, W)
#             elif i in skips:
#                 layer = nn.Linear(W+in_channels_xyz, W)
#             else:
#                 layer = nn.Linear(W, W)
#             layer = nn.Sequential(layer, nn.ReLU(True))
#             setattr(self, f"xyz_encoding_{i+1}", layer)
#         self.xyz_encoding_final = nn.Linear(W, W)

#         # direction encoding layers
#         self.dir_encoding = nn.Sequential(
#                                 nn.Linear(W+in_channels_dir, W//2),
#                                 nn.ReLU(True))

#         # output layers
#         self.sigma = nn.Linear(W, 1)
#         self.rgb = nn.Sequential(
#                         nn.Linear(W//2, 3),
#                         nn.Sigmoid())

#     def forward(self, x, sigma_only=False):
#         """
#         Encodes input (xyz+dir) to rgb+sigma (not ready to render yet).
#         For rendering this ray, please see rendering.py

#         Inputs:
#             x: (B, self.in_channels_xyz(+self.in_channels_dir))
#                the embedded vector of position and direction
#             sigma_only: whether to infer sigma only. If True,
#                         x is of shape (B, self.in_channels_xyz)

#         Outputs:
#             if sigma_ony:
#                 sigma: (B, 1) sigma
#             else:
#                 out: (B, 4), rgb and sigma
#         """
#         if not sigma_only:
#             input_xyz, input_dir = \
#                 torch.split(x, [self.in_channels_xyz, self.in_channels_dir], dim=-1)
#         else:
#             input_xyz = x

#         xyz_ = input_xyz
#         for i in range(self.D):
#             if i in self.skips:
#                 xyz_ = torch.cat([input_xyz, xyz_], -1)
#             xyz_ = getattr(self, f"xyz_encoding_{i+1}")(xyz_)

#         sigma = self.sigma(xyz_)
#         if sigma_only:
#             return sigma

#         xyz_encoding_final = self.xyz_encoding_final(xyz_)

#         dir_encoding_input = torch.cat([xyz_encoding_final, input_dir], -1)
#         dir_encoding = self.dir_encoding(dir_encoding_input)
#         rgb = self.rgb(dir_encoding)

#         out = torch.cat([rgb, sigma], -1)

#         return out
    
class NeRF(nn.Module):
    def __init__(self,
                 D=8, W=256,
                 in_channels_xyz=63, in_channels_dir=27, 
                 skips=[4],
                 hparams=None):
        """
        D: number of layers for density (sigma) encoder
        W: number of hidden units in each layer
        in_channels_xyz: number of input channels for xyz (3+3*10*2=63 by default)
        in_channels_dir: number of input channels for direction (3+3*4*2=27 by default)
        skips: add skip connection in the Dth layer
        """
        super(NeRF, self).__init__()
        self.D = D
        self.W = W
        self.in_channels_xyz = in_channels_xyz
        self.in_channels_dir = in_channels_dir
        self.skips = skips

        if hparams.arch == 'mlp':
            self.xyz_encoder = CoordinateMLP(
                in_dim=in_channels_xyz,
                out_dim=W,
                layer_width=W,
                num_layers=D,
                skip_connections=self.skips,
                act=hparams.act,
                out_activation=None,
            )
            self.xyz_encoder_final = CoordinateMLP(
                in_dim=W,
                out_dim=W,
                num_layers=1
            )
            self.dir_encoder = CoordinateMLP(
                in_dim=W+in_channels_dir,
                out_dim=W//2,
                layer_width=W//2,
                num_layers=1,
                act=hparams.act,
                out_activation=None
            )
            self.sigma = CoordinateMLP(
                in_dim=W,
                out_dim=1,
                num_layers=1,
                layer_width=W,
                act=hparams.act,
                out_activation=None
            )
            self.rgb = CoordinateMLP(
                in_dim=W//2,
                out_dim=3,
                num_layers=1,
                act=hparams.act,
                out_activation= nn.Sigmoid()
            )
        if hparams.arch == 'kan':
            kan_layer_with = 32
            kan_layer_depth= 8
            self.xyz_encoder = CoordinateKAN(
                in_dim=in_channels_xyz,
                out_dim=kan_layer_with,
                layer_width=kan_layer_with,
                num_layers=kan_layer_depth,
                skip_connections=self.skips,
                act=hparams.act,
                out_activation=None,
            )
            self.xyz_encoder_final = CoordinateKAN(
                in_dim=kan_layer_with,
                out_dim=kan_layer_with,
                num_layers=1
            )
            self.dir_encoder = CoordinateKAN(
                in_dim=kan_layer_with+in_channels_dir,
                out_dim=kan_layer_with//2,
                layer_width=kan_layer_with//2,
                num_layers=1,
                act=hparams.act,
                out_activation=None
            )
            self.sigma = CoordinateKAN(
                in_dim=kan_layer_with,
                out_dim=1,
                num_layers=1,
                layer_width=kan_layer_with,
                act=hparams.act,
                out_activation=None
            )
            self.rgb = CoordinateKAN(
                in_dim=kan_layer_with//2,
                out_dim=3,
                num_layers=1,
                act=hparams.act,
                out_activation= nn.Sigmoid()
            )
        
        # # xyz encoding layers
        # for i in range(D):
        #     if i == 0:
        #         layer = nn.Linear(in_channels_xyz, W)
        #     elif i in skips:
        #         layer = nn.Linear(W+in_channels_xyz, W)
        #     else:
        #         layer = nn.Linear(W, W)
        #     layer = nn.Sequential(layer, nn.ReLU(True))
        #     setattr(self, f"xyz_encoding_{i+1}", layer)
        # self.xyz_encoding_final = nn.Linear(W, W)

        # # direction encoding layers
        # self.dir_encoding = nn.Sequential(
        #                         nn.Linear(W+in_channels_dir, W//2),
        #                         nn.ReLU(True))

        # # output layers
        # self.sigma = nn.Linear(W, 1)
        # self.rgb = nn.Sequential(
        #                 nn.Linear(W//2, 3),
        #                 nn.Sigmoid())

    def forward(self, x, sigma_only=False):
        """
        Encodes input (xyz+dir) to rgb+sigma (not ready to render yet).
        For rendering this ray, please see rendering.py

        Inputs:
            x: (B, self.in_channels_xyz(+self.in_channels_dir))
               the embedded vector of position and direction
            sigma_only: whether to infer sigma only. If True,
                        x is of shape (B, self.in_channels_xyz)

        Outputs:
            if sigma_ony:
                sigma: (B, 1) sigma
            else:
                out: (B, 4), rgb and sigma
        """
        if not sigma_only:
            input_xyz, input_dir = \
                torch.split(x, [self.in_channels_xyz, self.in_channels_dir], dim=-1)
        else:
            input_xyz = x

        xyz_ = input_xyz
        xyz_ = self.xyz_encoder(xyz_)

        sigma = self.sigma(xyz_)

        if sigma_only:
            return sigma

        xyz_encoding = self.xyz_encoder_final(xyz_)

        dir_encoding_input = torch.cat([xyz_encoding, input_dir], -1)
        dir_encoding = self.dir_encoder(dir_encoding_input)
        rgb = self.rgb(dir_encoding)

        out = torch.cat([rgb, sigma], -1)

        return out