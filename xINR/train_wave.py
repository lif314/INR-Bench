import torch
from torch import nn
from einops import rearrange

from opt import *

# datasets
from dataset import WaveDataset
from torch.utils.data import DataLoader

# models
from models import PE, MLP, KAN, Siren, GaborNet, MultiscaleBACON

# metrics
from metrics import mse, psnr


# optimizer
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import TQDMProgressBar, ModelSummary
from pytorch_lightning.loggers import TensorBoardLogger
import ipdb


seed_everything(42, workers=True)


from torch.autograd import grad
import matplotlib.colors as colors
import math
import numpy as np
import cv2
import cmapy

from train_grayimg import CoordSystem_Base, run_main
import meta_modules, modules

class CoordSystem(CoordSystem_Base):
    def __init__(self, hparams):
        super().__init__()
        if hparams.arch == 'siren_org':
            self.mlp = modules.SingleBVPNet(in_features=3, out_features=1, type='sine', mode='mlp', final_layer_factor=1., hidden_features=512, num_hidden_layers=3)
    def setup(self, stage=None):
        self.train_dataset = self.val_dataset = WaveDataset()
    def jacobian(self, y, x):
        ''' jacobian of y wrt x '''
        meta_batch_size, num_observations = y.shape[:2]
        jac = torch.zeros(meta_batch_size, num_observations, y.shape[-1], x.shape[-1]).to(y.device) # (meta_batch_size*num_points, 2, 2)
        for i in range(y.shape[-1]):
            # calculate dydx over batches for each feature value of y
            y_flat = y[...,i].view(-1, 1)
            jac[:, :, i, :] = grad(y_flat, x, torch.ones_like(y_flat), create_graph=True)[0]

        status = 0
        if torch.any(torch.isnan(jac)):
            status = -1
        return jac, status
    
    def training_step(self, batch, batch_idx):
        model_output = self(batch['uv'])
        gt = batch
        source_boundary_values = gt['source_boundary_values']
        x = model_output['model_in']  # (meta_batch_size, num_points, 3)
        y = model_output['model_out']  # (meta_batch_size, num_points, 1)
        squared_slowness = gt['squared_slowness']
        dirichlet_mask = gt['dirichlet_mask']
        batch_size = x.shape[1]

        du, status = self.jacobian(y, x)
        dudt = du[..., 0]

        if torch.all(dirichlet_mask):
            diff_constraint_hom = torch.Tensor([0])
        else:
            hess, status = self.jacobian(du[..., 0, :], x)
            lap = hess[..., 1, 1, None] + hess[..., 2, 2, None]
            dudt2 = hess[..., 0, 0, None]
            diff_constraint_hom = dudt2 - 1 / squared_slowness * lap

        dirichlet = y[dirichlet_mask] - source_boundary_values[dirichlet_mask]
        neumann = dudt[dirichlet_mask]
        loss = torch.abs(dirichlet).sum() * batch_size / 1e1 + \
            torch.abs(neumann).sum() * batch_size / 1e2 + \
            torch.abs(diff_constraint_hom).sum()

        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        return loss
        
    @torch.enable_grad()
    def validation_step(self, batch, batch_idx):
        ipdb.set_trace()
        sl = 256
        def scale_percentile(pred, min_perc=1, max_perc=99):
            min = np.percentile(pred.cpu().numpy(),1)
            max = np.percentile(pred.cpu().numpy(),99)
            pred = torch.clamp(pred, min, max)
            return (pred - min) / (max-min)

        with torch.no_grad():
            frames = [0.0, 0.05, 0.1, 0.15, 0.25]
            coords = [dataio.get_mgrid((1, sl, sl), dim=3)[None,...].cuda() for f in frames]
            for idx, f in enumerate(frames):
                coords[idx][..., 0] = f
            coords = torch.cat(coords, dim=0)

            Nslice = 10
            output = torch.zeros(coords.shape[0], coords.shape[1], 1)
            split = int(coords.shape[1] / Nslice)
            for i in range(Nslice):
                pred = model({'coords':coords[:, i*split:(i+1)*split, :]})['model_out']
                output[:, i*split:(i+1)*split, :] =  pred.cpu()

        min_max_summary(prefix + 'pred', pred, writer, total_steps)
        pred = output.view(len(frames), 1, sl, sl)

        plt.switch_backend('agg')
        fig = plt.figure()
        plt.subplot(2,2,1)
        data = pred[0, :, sl//2, :].numpy().squeeze()
        plt.plot(np.linspace(-1, 1, sl), data)
        plt.ylim([-0.01, 0.02])

        plt.subplot(2,2,2)
        data = pred[1, :, sl//2, :].numpy().squeeze()
        plt.plot(np.linspace(-1, 1, sl), data)
        plt.ylim([-0.01, 0.02])

        plt.subplot(2,2,3)
        data = pred[2, :, sl//2, :].numpy().squeeze()
        plt.plot(np.linspace(-1, 1, sl), data)
        plt.ylim([-0.01, 0.02])

        plt.subplot(2,2,4)
        data = pred[3, :, sl//2, :].numpy().squeeze()
        plt.plot(np.linspace(-1, 1, sl), data)
        plt.ylim([-0.01, 0.02])

        writer.add_figure(prefix + 'center_slice', fig, global_step=total_steps)

        pred = torch.clamp(pred, -0.002, 0.002)
        writer.add_image(prefix + 'pred_img', make_grid(pred, scale_each=False, normalize=True),
                        global_step=total_steps)
    
    
    
        res = self(batch['uv'])
        pred_img = res['model_out']
        pred_gradient = self.gradient(pred_img, res['model_in'])
        pred_laplace = self.divergence(pred_gradient, res['model_in'])
        log = {}
        log['pred_img'] = pred_img.detach()
        log['gt_img'] = batch['img']
        log['pred_gradient'] = pred_gradient.detach()
        log['gt_gradient'] = batch['gradient']
        log['pred_laplace'] = pred_laplace.detach()
        log['gt_laplace'] = batch['laplace']
        self.validation_step_outputs.append(log)
        self.opt.zero_grad()
        
    def on_validation_epoch_end(self):
        ipdb.set_trace()
        gt_img = torch.cat([x['gt_img'] for x in self.validation_step_outputs])
        gt_img = rearrange(gt_img, '(h w) c -> c h w',
                           h=self.hparams.img_wh[1],
                           w=self.hparams.img_wh[0])
        gt_img = self.rescale_img((gt_img+1) / 2, mode='clamp')
                    
        pred_img = torch.cat([x['pred_img'] for x in self.validation_step_outputs])
        pred_img = rearrange(pred_img, '(h w) c -> c h w',
                           h=self.hparams.img_wh[1],
                           w=self.hparams.img_wh[0])
        pred_img = self.rescale_img((pred_img+1)/2, mode='clamp')
        
        pred_gradient = torch.cat([x['pred_gradient'] for x in self.validation_step_outputs])
        pred_gradient = self.grads2img(rearrange(pred_gradient, '(h w) c -> c h w',
                                        h=self.hparams.img_wh[1],
                                        w=self.hparams.img_wh[0]))

        gt_gradient = torch.cat([x['gt_gradient'] for x in self.validation_step_outputs])
        gt_gradient = self.grads2img(rearrange(gt_gradient, '(h w) c -> c h w',
                                        h=self.hparams.img_wh[1],
                                        w=self.hparams.img_wh[0]))

        pred_laplace = torch.cat([x['pred_laplace'] for x in self.validation_step_outputs])
        pred_laplace = rearrange(pred_laplace, '(h w) c -> c h w',
                           h=self.hparams.img_wh[1],
                           w=self.hparams.img_wh[0])
        pred_laplace = cv2.cvtColor(cv2.applyColorMap(self.to_uint8(self.rescale_img(
            pred_laplace, perc=2).permute(1,2,0).squeeze(0).detach().cpu().numpy()), cmapy.cmap('RdBu')), cv2.COLOR_BGR2RGB)
        pred_laplace = torch.from_numpy(pred_laplace).permute(2,0,1)/255
        
        
        gt_laplace = torch.cat([x['gt_laplace'] for x in self.validation_step_outputs])
        gt_laplace = rearrange(gt_laplace, '(h w) c -> c h w',
                           h=self.hparams.img_wh[1],
                           w=self.hparams.img_wh[0])
        gt_laplace = cv2.cvtColor(cv2.applyColorMap(self.to_uint8(self.rescale_img(
            gt_laplace, perc=2).permute(1,2,0).squeeze(0).detach().cpu().numpy()), cmapy.cmap('RdBu')), cv2.COLOR_BGR2RGB)
        gt_laplace = torch.from_numpy(gt_laplace).permute(2,0,1)/255
        
        # ipdb.set_trace()

        img_psnr = -10*torch.log10(((pred_img-gt_img)**2).mean()).item()
        gradient_psnr = -10*torch.log10(((pred_gradient-gt_gradient)**2).mean()).item()
        laplace_psnr = -10*torch.log10(((pred_laplace-gt_laplace)**2).mean()).item()

        self.logger.experiment.add_images('val/img_vs',
                                          torch.stack([pred_img, gt_img]),
                                          self.global_step)
        self.logger.experiment.add_images('val/grad_vs',
                                          torch.stack([pred_gradient, gt_gradient]),
                                          self.global_step)
        self.logger.experiment.add_images('val/laplace_vs',
                                          torch.stack([pred_laplace, gt_laplace]),
                                          self.global_step)
        self.log('val/img_psnr', img_psnr, prog_bar=True)
        self.log('val/gradient_psnr', gradient_psnr, prog_bar=True)
        self.log('val/laplace_psnr', laplace_psnr, prog_bar=True)
        
        self.validation_step_outputs.clear()  # free memory


if __name__ == '__main__':
    hparams = get_helmholtz_opts()
    system = CoordSystem(hparams)
    run_main(system, hparams)