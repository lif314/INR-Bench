import torch
from einops import rearrange

# datasets
from xDataset.poisson_recon import PoissonDataset

# settings
from xConfig.poisson_recon import get_gray_opts

# metrics
from xMetric.common import mse
from xMetric.image import psnr

# utils
from torch.autograd import grad
import matplotlib.colors as colors
import math
import numpy as np
import cv2
import cmapy

from base_coord_system import BaseCoordSystem, run_main

class BasePoissonCoordSystem(BaseCoordSystem):
    def laplace(self, y, x):
        grad = self.gradient(y, x)
        return self.divergence(grad, x)

    def divergence(self, y, x):
        div = 0.
        for i in range(y.shape[-1]):
            div += grad(y[..., i], x, torch.ones_like(y[..., i]), create_graph=True)[0][..., i:i+1]
        return div

    def gradient(self, y, x, grad_outputs=None):
        if grad_outputs is None:
            grad_outputs = torch.ones_like(y)
        grad = torch.autograd.grad(y, [x], grad_outputs=grad_outputs, create_graph=True)[0]
        return grad
    
    def rescale_img(self, x, mode='scale', perc=None, tmax=1.0, tmin=0.0):
        if (mode == 'scale'):
            if perc is None:
                xmax = torch.max(x)
                xmin = torch.min(x)
            else:
                xmin = np.percentile(x.detach().cpu().numpy(), perc)
                xmax = np.percentile(x.detach().cpu().numpy(), 100 - perc)
                x = torch.clamp(x, xmin, xmax)
            if xmin == xmax:
                return 0.5 * torch.ones_like(x) * (tmax - tmin) + tmin
            x = ((x - xmin) / (xmax - xmin)) * (tmax - tmin) + tmin
        elif (mode == 'clamp'):
            x = torch.clamp(x, 0, 1)
        return x
    
    def grads2img(self, gradients):
        mG = gradients.detach().squeeze(0).permute(-2, -1, -3).cpu()

        # assumes mG is [row,cols,2]
        nRows = mG.shape[0]
        nCols = mG.shape[1]
        mGr = mG[:, :, 0]
        mGc = mG[:, :, 1]
        mGa = np.arctan2(mGc, mGr)
        mGm = np.hypot(mGc, mGr)
        mGhsv = np.zeros((nRows, nCols, 3), dtype=np.float32)
        mGhsv[:, :, 0] = (mGa + math.pi) / (2. * math.pi)
        mGhsv[:, :, 1] = 1.

        nPerMin = np.percentile(mGm, 5)
        nPerMax = np.percentile(mGm, 95)
        mGm = (mGm - nPerMin) / (nPerMax - nPerMin)
        mGm = np.clip(mGm, 0, 1)

        mGhsv[:, :, 2] = mGm
        mGrgb = colors.hsv_to_rgb(mGhsv)
        return torch.from_numpy(mGrgb).permute(2, 0, 1)

    def to_uint8(self, x):
        return (255. * x).astype(np.uint8)
    
    @torch.enable_grad()
    def validation_step(self, batch, batch_idx):
        # if (self.current_epoch+1) % 20 == 0 and self.global_step % self.current_epoch == self.iter_per_epoch-1:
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

        mean_loss = ((pred_img-gt_img)**2).mean()
        img_psnr = -10*torch.log10(mean_loss).item()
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
        
        self.log('val/loss', mean_loss, prog_bar=True)
        self.log('val/img_psnr', img_psnr, prog_bar=True)
        self.log('val/gradient_psnr', gradient_psnr, prog_bar=True)
        self.log('val/laplace_psnr', laplace_psnr, prog_bar=True)

        # if self.hparams.save_vis and  (self.current_epoch+1) % self.hparams.vis_every == 0:
        if self.hparams.save_vis:
            import os
            from torchvision.utils import save_image
            pred_img_path = os.path.join(self.logger.log_dir, "pred_img")
            pred_grad_path = os.path.join(self.logger.log_dir, "pred_grad")
            pred_lap_path = os.path.join(self.logger.log_dir, "pred_lap")
            os.makedirs(pred_img_path, exist_ok=True)
            os.makedirs(pred_grad_path, exist_ok=True)
            os.makedirs(pred_lap_path, exist_ok=True)
            
            metrics_txt = []
            metrics_txt.append(f"epoch: {self.current_epoch}\n")
            metrics_txt.append(f"val/img_psnr:  {img_psnr}\n")
            metrics_txt.append(f"val/gradient_psnr:  {gradient_psnr}\n")
            metrics_txt.append(f"val/laplace_psnr:  {laplace_psnr}\n\n")

            with open(os.path.join(self.logger.log_dir, "metrics.txt"), "a") as file:
                file.writelines(metrics_txt)

            save_image(pred_img, os.path.join(pred_img_path, f"pred_img_{self.current_epoch}.png"))
            save_image(pred_gradient, os.path.join(pred_grad_path, f"pred_grad_{self.current_epoch}.png"))
            save_image(pred_laplace, os.path.join(pred_lap_path, f"pred_lap_{self.current_epoch}.png"))

            if (self.current_epoch+1) == self.hparams.vis_every:
                save_image(gt_img, os.path.join(self.logger.log_dir, f"gt_img.png"))
                save_image(gt_gradient, os.path.join(self.logger.log_dir, f"gt_grad.png"))
                save_image(gt_laplace, os.path.join(self.logger.log_dir, f"gt_lap.png"))
        
        self.validation_step_outputs.clear()  # free memory
        

class PoissonGrayCoordSystem(BasePoissonCoordSystem):
    def setup(self, stage=None):
        self.dataset = PoissonDataset(img_path=hparams.data_path, type='img', sidelength=self.hparams.img_wh[0])

    def training_step(self, batch, batch_idx):
        res = self(batch['uv'])
        pred_img = res['model_out']
        loss = mse(pred_img, batch['img'])
        psnr_ = psnr(self.rescale_img((pred_img+1)/2, mode='clamp'), self.rescale_img((batch['img']+1) / 2, mode='clamp'))
        
        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/psnr', psnr_, prog_bar=True)
        return loss
    
if __name__ == '__main__':
    hparams = get_gray_opts()
    system = PoissonGrayCoordSystem(hparams)
    run_main(system, hparams)