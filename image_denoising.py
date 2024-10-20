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

        loss = mse(rgb_pred, batch['gt_noise'])
        psnr_ = psnr(rgb_pred, batch['gt_noise']) # [N. 3]

        self.log('train/loss', loss)
        self.log('train/psnr', psnr_, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        rgb_pred = self(batch['uv'])['model_out']

        # loss = mse(rgb_pred, batch['gt_noise'], reduction='none')
        
        # reconstruction PSNR
        rec_mse = mse(rgb_pred, batch['gt_rgb'], reduction='none')

        log = {'val_loss': rec_mse,
               'gt_rgb': batch['gt_rgb'],
               'gt_noise': batch['gt_noise'],
               'rgb_pred':  rgb_pred
            }

        self.validation_step_outputs.append(log)

    def on_validation_epoch_end(self):
        mean_loss = torch.cat([x['val_loss'] for x in self.validation_step_outputs]).mean()
        # mean_psnr = -10*torch.log10(mean_loss)
        # rec_mean_mse = torch.cat([x['rec_mse'] for x in self.validation_step_outputs]).mean()
        # rec_mean_psnr = -10*torch.log10(rec_mean_mse)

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
        
        noise_psnr = psnr(rgb_pred, noise_gt)
        denoise_psnr = psnr(rgb_pred, rgb_gt)
        
        self.logger.experiment.add_images('val/gt_noise_denoise',
                                          torch.stack([rgb_gt, noise_gt, rgb_pred]),
                                          self.global_step)

        self.log('val/loss', mean_loss, prog_bar=True)
        self.log('val/noise_psnr', noise_psnr, prog_bar=True)
        self.log('val/denoise_psnr', denoise_psnr, prog_bar=True)

        # if self.hparams.save_vis and  (self.current_epoch+1) % self.hparams.vis_every == 0:
        if self.hparams.save_vis:
            import os
            from torchvision.utils import save_image
            pred_path = os.path.join(self.logger.log_dir, "pred")
           
            os.makedirs(pred_path, exist_ok=True)
            
            
            metrics_txt = []
            metrics_txt.append(f"epoch: {self.current_epoch}\n")
            metrics_txt.append(f"noise_psnr:  {noise_psnr}\n")
            metrics_txt.append(f"denoise_psnr:  {denoise_psnr}\n\n")

            with open(os.path.join(self.logger.log_dir, "metrics.txt"), "a") as file:
                file.writelines(metrics_txt)

            save_image(rgb_pred, os.path.join(pred_path, f"pred_{self.current_epoch}.png"))

            if (self.current_epoch+1) == self.hparams.check_val_every_n_epoch:
                save_image(noise_gt, os.path.join(self.logger.log_dir, f"gt_noise.png"))
            
        self.validation_step_outputs.clear()  # free memory

if __name__ == '__main__':
    hparams = get_denoising_opts()
    system = ImgDenoiseCoordSystem(hparams)
    run_main(system, hparams)