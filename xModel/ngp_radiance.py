import torch
from torch import nn
from xModel.ngp_model import (
    MLPWithHashEncoding, MLP,
    NGPWithHashEncoding, NGP_MLP,
    NGPKANWithHashEncoding, NGP_KAN)
from xModel.xMLP.mlps import CoordinateMLP
from xModel.xKAN.kans import CoordinateKAN

import vren
from einops import rearrange
from xModel.ngp_functions import TruncExp
import numpy as np

from xModel.ngp_render import NEAR_DISTANCE
from xPE.encodings import SHEncoding, HashEncoding


class NGP(nn.Module):
    def __init__(self, hparams=None):
        super(NGP, self).__init__()

        self.rgb_act = 'None' if hparams.use_exposure else 'Sigmoid'

        # scene bounding box
        self.scale = hparams.scale
        self.register_buffer('center', torch.zeros(1, 3))
        self.register_buffer('xyz_min', -torch.ones(1, 3)* self.scale)
        self.register_buffer('xyz_max', torch.ones(1, 3)* self.scale)
        self.register_buffer('half_size', (self.xyz_max-self.xyz_min)/2)

        # each density grid covers [-2^(k-1), 2^(k-1)]^3 for k in [0, C-1]
        self.cascades = max(1+int(np.ceil(np.log2(2* self.scale))), 1)
        self.grid_size = 128
        self.register_buffer('density_bitfield',
            torch.zeros(self.cascades*self.grid_size**3//8, dtype=torch.uint8))

        # constants
        L = 16; F = 2; log2_T = 19; N_min = 16; N_max = 1024
        b = np.exp(np.log(2048* self.scale/N_min)/(L-1))
        print(f'GridEncoding: Nmin={N_min} b={b:.5f} F={F} T=2^{log2_T} L={L}')

        # Hash Encoding
        self.pe_encoder = HashEncoding(
                num_levels=L,
                min_res=N_min,
                max_res=N_max,
                log2_hashmap_size=log2_T,
                features_per_level=F,
                hash_init_scale=b,
            )
        self.dir_encoder = SHEncoding(levels=hparams.sh_levels) # default 4
        
        # xyz net
        if hparams.arch == 'mlp':
            kwargs = {
                      'sine_w0': hparams.sine_w0,
                      'sine_w': hparams.sine_w,
                      'gaussian_a': hparams.gaussian_a,
                      'gaussian_b': hparams.gaussian_b,
                      'quadratic_a': hparams.quadratic_a,
                      'gabor_a': hparams.gabor_a,
                      'gabor_b': hparams.gabor_b,
                    }
            self.xyz_net = CoordinateMLP(
                in_dim=self.pe_encoder.get_out_dim(),
                out_dim=64,  # = hidden_features
                num_layers=2,
                layer_width=64,
                act=hparams.act,
                act_trainable=False,
                outermost_linear=True,
                norm_type = "none",
                out_activation=None,
                **kwargs
            )

            self.rgb_net = CoordinateMLP(
                in_dim=self.xyz_net.out_dim + self.dir_encoder.get_out_dim(),
                out_dim=3,
                num_layers=2,
                layer_width=32,
                act=hparams.act,
                act_trainable=False,
                outermost_linear=False,
                # outermost_linear=True,
                norm_type = "none",
                out_activation=nn.Sigmoid(),
                **kwargs
            )

            if self.rgb_act == 'None': # rgb_net output is log-radiance
                for i in range(3): # independent tonemappers for r,g,b
                    tonemapper_net = CoordinateMLP(
                        in_dim=1,
                        out_dim=1,
                        num_layers=1,
                        layer_width=64,
                        act=hparams.act,
                        act_trainable=False,
                        outermost_linear=False,
                        norm_type = "none",
                        out_activation=nn.Sigmoid(),
                        **kwargs
                    )

                    setattr(self, f'tonemapper_net_{i}', tonemapper_net)
        
        elif hparams.arch == 'kan':
            self.xyz_net = CoordinateKAN(
                in_dim=self.pe_encoder.get_out_dim(),
                out_dim=32, # hparams.kan_layer_width
                num_layers=1, # hparams.kan_num_layers
                layer_width=32, # hparams.kan_layer_width
                basis=hparams.act,
                norm_type=hparams.norm,
                input_grid_size=2, # hparams.input_grid_size
                hidden_grid_size=2, # hparams.hidden_grid_size
                output_grid_size=2,  # hparams.output_grid_size
                skip_connections=None,
                outermost_linear=False,
                out_activation=None
            )
            self.rgb_net = CoordinateKAN(
                in_dim=self.xyz_net.out_dim + self.dir_encoder.get_out_dim(),
                out_dim=3, # hparams.kan_layer_width
                num_layers=2, # hparams.kan_num_layers
                layer_width=32, # hparams.kan_layer_width
                basis=hparams.act,
                norm_type=hparams.norm,
                input_grid_size=2, # hparams.input_grid_size
                hidden_grid_size=2, # hparams.hidden_grid_size
                output_grid_size=2, # hparams.output_grid_size
                skip_connections=None,
                outermost_linear=False,
                out_activation=None
            )

        self.xyz_encoder = nn.Sequential(self.pe_encoder, self.xyz_net)


    def density(self, x, return_feat=False):
        """
        Inputs:
            x: (N, 3) xyz in [-scale, scale]
            return_feat: whether to return intermediate feature

        Outputs:
            sigmas: (N)
        """
        x = (x-self.xyz_min)/(self.xyz_max-self.xyz_min)
        h = self.xyz_encoder(x)
        sigmas = TruncExp.apply(h[:, 0])
        if return_feat: return sigmas, h
        return sigmas

    def log_radiance_to_rgb(self, log_radiances, **kwargs):
        """
        Convert log-radiance to rgb as the setting in HDR-NeRF.
        Called only when self.rgb_act == 'None' (with exposure)

        Inputs:
            log_radiances: (N, 3)

        Outputs:
            rgbs: (N, 3)
        """
        if 'exposure' in kwargs:
            log_exposure = torch.log(kwargs['exposure'])
        else: # unit exposure by default
            log_exposure = 0

        out = []
        for i in range(3):
            inp = log_radiances[:, i:i+1]+log_exposure
            out += [getattr(self, f'tonemapper_net_{i}')(inp)]
        rgbs = torch.cat(out, 1)
        return rgbs

    def forward(self, x, d, **kwargs):
        """
        Inputs:
            x: (N, 3) xyz in [-scale, scale]
            d: (N, 3) directions

        Outputs:
            sigmas: (N)
            rgbs: (N, 3)
        """
        sigmas, h = self.density(x, return_feat=True)
        d = d/torch.norm(d, dim=1, keepdim=True)
        d = self.dir_encoder((d+1)/2)
        rgbs = self.rgb_net(torch.cat([d, h], 1))

        if self.rgb_act == 'None': # rgbs is log-radiance
            if kwargs.get('output_radiance', False): # output HDR map
                rgbs = TruncExp.apply(rgbs)
            else: # convert to LDR using tonemapper networks
                rgbs = self.log_radiance_to_rgb(rgbs, **kwargs)

        return sigmas, rgbs

    @torch.no_grad()
    def get_all_cells(self):
        """
        Get all cells from the density grid.
        
        Outputs:
            cells: list (of length self.cascades) of indices and coords
                   selected at each cascade
        """
        indices = vren.morton3D(self.grid_coords).long()
        cells = [(indices, self.grid_coords)] * self.cascades

        return cells

    @torch.no_grad()
    def sample_uniform_and_occupied_cells(self, M, density_threshold):
        """
        Sample both M uniform and occupied cells (per cascade)
        occupied cells are sample from cells with density > @density_threshold
        
        Outputs:
            cells: list (of length self.cascades) of indices and coords
                   selected at each cascade
        """
        cells = []
        for c in range(self.cascades):
            # uniform cells
            coords1 = torch.randint(self.grid_size, (M, 3), dtype=torch.int32,
                                    device=self.density_grid.device)
            indices1 = vren.morton3D(coords1).long()
            # occupied cells
            # indices2 = torch.nonzero(self.density_grid[c]>density_threshold)[:, 0]
            indices2 = torch.nonzero(self.density_grid[c]>0)[:, 0]
            if len(indices2)>0:
                rand_idx = torch.randint(len(indices2), (M,),
                                         device=self.density_grid.device)
                indices2 = indices2[rand_idx]
            coords2 = vren.morton3D_invert(indices2.int())

            # torch.Size([524288]) torch.Size([0]) torch.Size([524288, 3]) torch.Size([0, 3])
            # print(indices1.shape, indices2.shape, coords1.shape, coords2.shape)
            # # concatenate
            # if indices2.numel() > 0 and coords2.numel() > 0:
            #     cells += [(torch.cat([indices1, indices2]), torch.cat([coords1, coords2]))]
            # else:
            #     # cells += [(indices1, coords1)]
            #     cells += [(None, None)]

            cells += [(torch.cat([indices1, indices2]), torch.cat([coords1, coords2]))]

        return cells

    @torch.no_grad()
    def mark_invisible_cells(self, K, poses, img_wh, chunk=64**3):
        """
        mark the cells that aren't covered by the cameras with density -1
        only executed once before training starts

        Inputs:
            K: (3, 3) camera intrinsics
            poses: (N, 3, 4) camera to world poses
            img_wh: image width and height
            chunk: the chunk size to split the cells (to avoid OOM)
        """
        N_cams = poses.shape[0]
        self.count_grid = torch.zeros_like(self.density_grid)
        w2c_R = rearrange(poses[:, :3, :3], 'n a b -> n b a') # (N_cams, 3, 3)
        w2c_T = -w2c_R@poses[:, :3, 3:] # (N_cams, 3, 1)
        cells = self.get_all_cells()
        for c in range(self.cascades):
            indices, coords = cells[c]
            for i in range(0, len(indices), chunk):
                xyzs = coords[i:i+chunk]/(self.grid_size-1)*2-1
                s = min(2**(c-1), self.scale)
                half_grid_size = s/self.grid_size
                xyzs_w = (xyzs*(s-half_grid_size)).T # (3, chunk)
                xyzs_c = w2c_R @ xyzs_w + w2c_T # (N_cams, 3, chunk)
                uvd = K @ xyzs_c # (N_cams, 3, chunk)
                uv = uvd[:, :2]/uvd[:, 2:] # (N_cams, 2, chunk)
                in_image = (uvd[:, 2]>=0)& \
                           (uv[:, 0]>=0)&(uv[:, 0]<img_wh[0])& \
                           (uv[:, 1]>=0)&(uv[:, 1]<img_wh[1])
                covered_by_cam = (uvd[:, 2]>=NEAR_DISTANCE)&in_image # (N_cams, chunk)
                # if the cell is visible by at least one camera
                self.count_grid[c, indices[i:i+chunk]] = \
                    count = covered_by_cam.sum(0)/N_cams

                too_near_to_cam = (uvd[:, 2]<NEAR_DISTANCE)&in_image # (N, chunk)
                # if the cell is too close (in front) to any camera
                too_near_to_any_cam = too_near_to_cam.any(0)
                # a valid cell should be visible by at least one camera and not too close to any camera
                valid_mask = (count>0)&(~too_near_to_any_cam)
                self.density_grid[c, indices[i:i+chunk]] = \
                    torch.where(valid_mask, 0., -1.)

    @torch.no_grad()
    def update_density_grid(self, density_threshold, warmup=False, decay=0.95, erode=False):
        density_grid_tmp = torch.zeros_like(self.density_grid)
        if warmup: # during the first steps
            cells = self.get_all_cells()
        else:
            cells = self.sample_uniform_and_occupied_cells(self.grid_size**3//4,
                                                           density_threshold)
        # infer sigmas
        for c in range(self.cascades):
            indices, coords = cells[c]
            s = min(2**(c-1), self.scale)
            half_grid_size = s/self.grid_size
            xyzs_w = (coords/(self.grid_size-1)*2-1)*(s-half_grid_size)
            # pick random position in the cell by adding noise in [-hgs, hgs]
            xyzs_w += (torch.rand_like(xyzs_w)*2-1) * half_grid_size
            density_grid_tmp[c, indices] = self.density(xyzs_w)

        if erode:
            # My own logic. decay more the cells that are visible to few cameras
            decay = torch.clamp(decay**(1/self.count_grid), 0.1, 0.95)
        self.density_grid = \
            torch.where(self.density_grid<0,
                        self.density_grid,
                        torch.maximum(self.density_grid*decay, density_grid_tmp))

        mean_density = self.density_grid[self.density_grid>0].mean().item()

        vren.packbits(self.density_grid, min(mean_density, density_threshold),
                      self.density_bitfield)