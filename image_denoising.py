import torch
from einops import rearrange

# datasets
from xDataset.image_denoising import DenoiseImageDataset

# settings
from xConfig.image_denoising import get_denoising_opts

# metrics
from xMetric.common import mse
from xMetric.image import psnr

from base_coord_system import BaseCoordSystem, run_main

class ImgDenoiseCoordSystem(BaseCoordSystem):
    def setup(self, stage=None):
        self.dataset = DenoiseImageDataset(image_path=hparams.data_path,
                                           photon_tau=hparams.photon_tau,
                                           noise_snr=hparams.noise_snr
                                        )

        self.img_wh = self.dataset.img_wh
    def training_step(self, batch, batch_idx):
        rgb_pred = self(batch['uv'])['model_out']

        if hparams.arch=='bacon':
            loss = sum(mse(x, batch['gt_noise']) for x in rgb_pred)
            psnr_ = psnr(rgb_pred[-1], batch['gt_noise'])
        else:
            loss = mse(rgb_pred, batch['gt_noise'])
            psnr_ = psnr(rgb_pred, batch['gt_noise']) # [N. 3]

        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss)
        self.log('train/psnr', psnr_, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        rgb_pred = self(batch['uv'])['model_out']

        if hparams.arch=='bacon':
            loss = mse(rgb_pred[-1], batch['gt_noise'], reduction='none')
            # reconstruction PSNR
            rec_mse = mse(rgb_pred[-1], batch['gt_rgb'], reduction='none')
        else:
            loss = mse(rgb_pred, batch['gt_noise'], reduction='none')
            # reconstruction PSNR
            rec_mse = mse(rgb_pred, batch['gt_rgb'], reduction='none')

        log = {'val_loss': loss,
               'rec_mse': rec_mse,
               'gt_rgb': batch['gt_rgb'],
               'gt_noise': batch['gt_noise']}

        if hparams.arch=='bacon':
            log['rgb_pred'] = rgb_pred[-1]
        else:
            log['rgb_pred'] = rgb_pred

        self.validation_step_outputs.append(log)

    def on_validation_epoch_end(self):
        mean_loss = torch.cat([x['val_loss'] for x in self.validation_step_outputs]).mean()
        mean_psnr = -10*torch.log10(mean_loss)
        rec_mean_mse = torch.cat([x['rec_mse'] for x in self.validation_step_outputs]).mean()
        rec_mean_psnr = -10*torch.log10(rec_mean_mse)

        noise_gt = torch.cat([x['gt_noise'] for x in self.validation_step_outputs])
        noise_gt = rearrange(noise_gt, '(h w) c -> c h w',
                           h=self.img_wh[1],
                           w=self.img_wh[0])
        rgb_pred = torch.cat([x['rgb_pred'] for x in self.validation_step_outputs])
        rgb_pred = rearrange(rgb_pred, '(h w) c -> c h w',
                             h=self.img_wh[1],
                             w=self.img_wh[0])
        
        rgb_gt = torch.cat([x['gt_rgb'] for x in self.validation_step_outputs])
        rgb_gt = rearrange(rgb_gt, '(h w) c -> c h w',
                             h=self.img_wh[1],
                             w=self.img_wh[0])

        im_noisy = (noise_gt - noise_gt.min()) / (noise_gt.max() - noise_gt.min())
        im_denoised = (rgb_pred - rgb_pred.min()) / (rgb_pred.max() - rgb_pred.min()) # [3, H, W]

        # fig, axes = plt.subplots(1, 3, figsize=(10, 10))
        # axes[0].set_title('Ground Truth')
        # axes[0].imshow(rgb_gt.detach().permute(1, 2, 0).cpu().numpy())
        # axes[0].axis('off')
        # axes[1].set_title('Noisy Image')
        # axes[1].imshow(im_noisy.detach().permute(1, 2, 0).cpu().numpy())
        # axes[1].axis('off')
        # axes[2].set_title('Denoised')
        # axes[2].imshow(denoised_img.detach().permute(1, 2, 0).cpu().numpy())
        # axes[2].axis('off')
        # self.logger.experiment.add_figure('val/gt_noise_denoise',
        #                                   fig,
        #                                   self.global_step)
        
        self.logger.experiment.add_images('val/gt_noise_denoise',
                                          torch.stack([rgb_gt, im_noisy, im_denoised]),
                                          self.global_step)

        self.log('val/loss', mean_loss, prog_bar=True)
        self.log('val/psnr', mean_psnr, prog_bar=True)
        self.log('val/rec_psnr', rec_mean_psnr, prog_bar=True)
        
        self.validation_step_outputs.clear()  # free memory

if __name__ == '__main__':
    hparams = get_denoising_opts()
    system = ImgDenoiseCoordSystem(hparams)
    run_main(system, hparams)