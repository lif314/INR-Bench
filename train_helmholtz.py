import torch
from torch import nn
from einops import rearrange

from opt import *

# datasets
from dataset import HelmholtzDataset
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
            self.mlp = modules.SingleBVPNet(out_features=2, type='sine', mode='mlp', final_layer_factor=1.)
    def setup(self, stage=None):
        self.train_dataset = self.val_dataset = HelmholtzDataset()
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

        if 'rec_boundary_values' in gt:
            rec_boundary_values = gt['rec_boundary_values']

        wavenumber = gt['wavenumber'].float()
        x = model_output['model_in']  # (meta_batch_size, num_points, 2)
        y = model_output['model_out']  # (meta_batch_size, num_points, 2)
        squared_slowness = gt['squared_slowness'].repeat(1, 1, y.shape[-1] // 2)
        batch_size = x.shape[1]

        full_waveform_inversion = False
        if 'pretrain' in gt:
            pred_squared_slowness = y[:, :, -1] + 1.
            if torch.all(gt['pretrain'] == -1):
                full_waveform_inversion = True
                pred_squared_slowness = torch.clamp(y[:, :, -1], min=-0.999) + 1.
                squared_slowness_init = torch.stack((torch.ones_like(pred_squared_slowness),
                                                    torch.zeros_like(pred_squared_slowness)), dim=-1)
                squared_slowness = torch.stack((pred_squared_slowness, torch.zeros_like(pred_squared_slowness)), dim=-1)
                squared_slowness = torch.where((torch.abs(x[..., 0, None]) > 0.75) | (torch.abs(x[..., 1, None]) > 0.75),
                                            squared_slowness_init, squared_slowness)
            y = y[:, :, :-1]

        du, status = self.jacobian(y, x)
        dudx1 = du[..., 0]
        dudx2 = du[..., 1]

        a0 = 5.0

        # let pml extend from -1. to -1 + Lpml and 1 - Lpml to 1.0
        Lpml = 0.5
        dist_west = -torch.clamp(x[..., 0] + (1.0 - Lpml), max=0)
        dist_east = torch.clamp(x[..., 0] - (1.0 - Lpml), min=0)
        dist_south = -torch.clamp(x[..., 1] + (1.0 - Lpml), max=0)
        dist_north = torch.clamp(x[..., 1] - (1.0 - Lpml), min=0)

        sx = wavenumber * a0 * ((dist_west / Lpml) ** 2 + (dist_east / Lpml) ** 2)[..., None]
        sy = wavenumber * a0 * ((dist_north / Lpml) ** 2 + (dist_south / Lpml) ** 2)[..., None]

        ex = torch.cat((torch.ones_like(sx), -sx / wavenumber), dim=-1)
        ey = torch.cat((torch.ones_like(sy), -sy / wavenumber), dim=-1)

        A = modules.compl_div(ey, ex).repeat(1, 1, dudx1.shape[-1] // 2)
        B = modules.compl_div(ex, ey).repeat(1, 1, dudx1.shape[-1] // 2)
        C = modules.compl_mul(ex, ey).repeat(1, 1, dudx1.shape[-1] // 2)

        a, _ = self.jacobian(modules.compl_mul(A, dudx1), x)
        b, _ = self.jacobian(modules.compl_mul(B, dudx2), x)

        a = a[..., 0]
        b = b[..., 1]
        c = modules.compl_mul(modules.compl_mul(C, squared_slowness), wavenumber ** 2 * y)

        diff_constraint_hom = a + b + c
        diff_constraint_on = torch.where(source_boundary_values != 0.,
                                        diff_constraint_hom - source_boundary_values,
                                        torch.zeros_like(diff_constraint_hom))
        diff_constraint_off = torch.where(source_boundary_values == 0.,
                                        diff_constraint_hom,
                                        torch.zeros_like(diff_constraint_hom))
        if full_waveform_inversion:
            data_term = torch.where(rec_boundary_values != 0, y - rec_boundary_values, torch.Tensor([0.]).cuda())
        else:
            data_term = torch.Tensor([0.])

            if 'pretrain' in gt:  # we are not trying to solve for velocity
                data_term = pred_squared_slowness - squared_slowness[..., 0]
        loss = torch.abs(diff_constraint_on).sum() * batch_size / 1e3 + \
            torch.abs(diff_constraint_off).sum() + \
            torch.abs(data_term).sum() * batch_size / 1

        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        return loss
    
    @torch.enable_grad()
    def validation_step(self, batch, batch_idx):
        ipdb.set_trace()
        
        sl = 256
        coords = dataio.get_mgrid(sl)[None,...].cuda()

        def scale_percentile(pred, min_perc=1, max_perc=99):
            min = np.percentile(pred.cpu().numpy(),1)
            max = np.percentile(pred.cpu().numpy(),99)
            pred = torch.clamp(pred, min, max)
            return (pred - min) / (max-min)

        pred = model({'coords': coords})['model_out']
        pred = dataio.lin2img(pred)

        pred_cmpl = pred[...,0::2,:,:].cpu().numpy() + 1j * pred[...,1::2,:,:].cpu().numpy()
        pred_angle = torch.from_numpy(np.angle(pred_cmpl))
        pred_mag = torch.from_numpy(np.abs(pred_cmpl))


        pred = scale_percentile(pred)
        pred_angle = scale_percentile(pred_angle)
        pred_mag = scale_percentile(pred_mag)

        pred = pred.permute(1, 0, 2, 3)
        pred_mag = pred_mag.permute(1, 0, 2, 3)
        pred_angle = pred_angle.permute(1, 0, 2, 3)

        writer.add_image(prefix + 'pred_real', make_grid(pred[0::2, :, :, :], scale_each=False, normalize=True),
                        global_step=total_steps)
        writer.add_image(prefix + 'pred_imaginary', make_grid(pred[1::2, :, :, :], scale_each=False, normalize=True),
                        global_step=total_steps)
        writer.add_image(prefix + 'pred_angle', make_grid(pred_angle, scale_each=False, normalize=True),
                        global_step=total_steps)
        writer.add_image(prefix + 'pred_mag', make_grid(pred_mag, scale_each=False, normalize=True),
                        global_step=total_steps)

        if 'gt' in gt:
            gt_field = dataio.lin2img(gt['gt'])
            gt_field_cmpl = gt_field[...,0,:,:].cpu().numpy() + 1j * gt_field[...,1,:,:].cpu().numpy()
            gt_angle = torch.from_numpy(np.angle(gt_field_cmpl))
            gt_mag = torch.from_numpy(np.abs(gt_field_cmpl))

            gt_field = scale_percentile(gt_field)
            gt_angle = scale_percentile(gt_angle)
            gt_mag = scale_percentile(gt_mag)

            writer.add_image(prefix + 'gt_real', make_grid(gt_field[...,0,:,:], scale_each=False, normalize=True),
                            global_step=total_steps)
            writer.add_image(prefix + 'gt_imaginary', make_grid(gt_field[...,1,:,:], scale_each=False, normalize=True),
                            global_step=total_steps)
            writer.add_image(prefix + 'gt_angle', make_grid(gt_angle, scale_each=False, normalize=True),
                            global_step=total_steps)
            writer.add_image(prefix + 'gt_mag', make_grid(gt_mag, scale_each=False, normalize=True),
                            global_step=total_steps)
            min_max_summary(prefix + 'gt_real', gt_field[..., 0, :, :], writer, total_steps)

        velocity = torch.sqrt(1/dataio.lin2img(gt['squared_slowness_grid']))[:1]
        min_max_summary(prefix + 'velocity', velocity[..., 0, :, :], writer, total_steps)
        velocity = scale_percentile(velocity)
        writer.add_image(prefix + 'velocity', make_grid(velocity[...,0,:,:], scale_each=False, normalize=True),
                        global_step=total_steps)

        if 'squared_slowness_grid' in gt:
            writer.add_image(prefix + 'squared_slowness', make_grid(dataio.lin2img(gt['squared_slowness_grid'])[:2,:1],
                                                                    scale_each=False, normalize=True),
                            global_step=total_steps)

        if 'img_sub' in model_input:
            writer.add_image(prefix + 'img', make_grid(dataio.lin2img(model_input['img_sub'])[:2,:1],
                                                                    scale_each=False, normalize=True),
                            global_step=total_steps)

        if isinstance(model, meta_modules.NeuralProcessImplicit2DHypernet):
            hypernet_activation_summary(model, model_input, gt, model_output, writer, total_steps, prefix)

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