import torch
from einops import rearrange

# datasets
from xDataset.image_sr import SRImageDataset
from torch.utils.data import DataLoader

# settings
from xConfig.image_sr import get_sr_opts

# metrics
from xMetric.common import mse
from xMetric.image import psnr
from pytorch_msssim import ssim

from base_coord_system import BaseCoordSystem, run_main


class ImgSRCoordSystem(BaseCoordSystem):
    def setup(self, stage=None):
        self.lr_dataset = SRImageDataset(hparams.data_path,
                                        split='train',
                                        upscale_factor=hparams.upscale_factor)
        self.lr_hw = self.lr_dataset.lr_hw
        self.hr_dataset = SRImageDataset(hparams.data_path,
                                        split='val',
                                        upscale_factor=hparams.upscale_factor)
        self.hr_hw = self.hr_dataset.hr_hw

    def train_dataloader(self):
        return DataLoader(self.lr_dataset,
                          shuffle=False, # for eval lr data
                          num_workers=4,
                          batch_size=self.hparams.batch_size,
                          pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.hr_dataset,
                          shuffle=False,
                          num_workers=4,
                          batch_size=self.hparams.batch_size * hparams.upscale_factor,
                          pin_memory=True)

    def training_step(self, batch, batch_idx):
        rec_lr = self(batch['uv'])['model_out']

        if hparams.arch=='bacon':
            loss = sum(mse(x, batch['rgb']) for x in rec_lr)
            psnr_ = psnr(rec_lr[-1], batch['rgb'])
        else:
            loss = mse(rec_lr, batch['rgb'])
            psnr_ = psnr(rec_lr, batch['rgb']) # [N. 3]

        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train(lr)/loss', loss)
        self.log('train(lr)/psnr', psnr_, prog_bar=True)

        with torch.no_grad():
            if (self.current_epoch + 1) % hparams.eval_train_every_epoch == 0:
                self.training_step_outputs.append({'lr_gt': batch['rgb'],
                                                   'lr_pred':  rec_lr[-1] if hparams.arch=='bacon' else rec_lr})

        return loss

    @torch.no_grad()
    def on_train_epoch_end(self):
        if (self.current_epoch + 1) % hparams.eval_train_every_epoch == 0:
            lr_gt = torch.cat([x['lr_gt'] for x in self.training_step_outputs])
            lr_gt = rearrange(lr_gt, '(h w) c -> c h w',
                            h=self.lr_hw[0],
                            w=self.lr_hw[1])
            
            lr_pred = torch.cat([x['lr_pred'] for x in self.training_step_outputs])
            lr_pred = rearrange(lr_pred, '(h w) c -> c h w',
                            h=self.lr_hw[0],
                            w=self.lr_hw[1])
            
            self.logger.experiment.add_images('train/gt_pred(LR)',
                                            torch.stack([lr_gt, lr_pred]),
                                            self.global_step)
            
            if self.hparams.save_vis and  (self.current_epoch+1) % self.hparams.vis_every == 0:
                import os
                from torchvision.utils import save_image
                pred_path = os.path.join(self.logger.log_dir, "pred_lr")
                os.makedirs(pred_path, exist_ok=True)
                save_image(lr_pred, os.path.join(pred_path, f"pred_lr_{self.current_epoch}.png"))
            
            self.training_step_outputs.clear()

    def validation_step(self, batch, batch_idx):
        rec_hr = self(batch['uv'])['model_out']

        if hparams.arch=='bacon':
            loss = mse(rec_hr[-1], batch['rgb'], reduction='none')
        else:
            loss = mse(rec_hr, batch['rgb'], reduction='none')

        log = {'val_loss': loss,
               'hr_gt': batch['rgb']}

        if hparams.arch=='bacon':
            log['hr_pred'] = rec_hr[-1]
        else:
            log['hr_pred'] = rec_hr

        self.validation_step_outputs.append(log)

    def on_validation_epoch_end(self):
        mean_loss = torch.cat([x['val_loss'] for x in self.validation_step_outputs]).mean()
        mean_psnr_hr = -10*torch.log10(mean_loss)
        hr_gt = torch.cat([x['hr_gt'] for x in self.validation_step_outputs])
        hr_gt = rearrange(hr_gt, '(h w) c -> c h w',
                           h=self.hr_hw[0],
                           w=self.hr_hw[1])
        hr_pred = torch.cat([x['hr_pred'] for x in self.validation_step_outputs])
        hr_pred = rearrange(hr_pred, '(h w) c -> c h w',
                            h=self.hr_hw[0],
                            w=self.hr_hw[1])
        
        # SSIM
        ms_ssim = ssim(hr_gt[None, ...], hr_pred[None, ...], data_range=1, size_average=False)

        self.logger.experiment.add_images('val/gt_pred(HR)',
                                          torch.stack([hr_gt, hr_pred]),
                                          self.global_step)

        self.log('val(hr)/loss', mean_loss, prog_bar=True)
        self.log('val(hr)/psnr', mean_psnr_hr, prog_bar=True)
        self.log('val(hr)/ssim', ms_ssim, prog_bar=True)

        if self.hparams.save_vis and  (self.current_epoch+1) % self.hparams.vis_every == 0:
            import os
            from torchvision.utils import save_image
            pred_path = os.path.join(self.logger.log_dir, "pred_hr")
            os.makedirs(pred_path, exist_ok=True)
            
            metrics_txt = []
            metrics_txt.append(f"epoch: {self.current_epoch}\n")
            metrics_txt.append(f"val(hr)/psnr:  {mean_psnr_hr}\n")
            metrics_txt.append(f"val(hr)/ssim:  {ms_ssim.item()}\n\n")

            with open(os.path.join(self.logger.log_dir, "metrics.txt"), "a") as file:
                file.writelines(metrics_txt)

            save_image(hr_pred, os.path.join(pred_path, f"pred_hr_{self.current_epoch}.png"))
        
        self.validation_step_outputs.clear()  # free memory


if __name__ == '__main__':
    hparams = get_sr_opts()
    system = ImgSRCoordSystem(hparams)
    run_main(system, hparams)