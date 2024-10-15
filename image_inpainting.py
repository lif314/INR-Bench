import torch
from einops import rearrange

# datasets
from xDataset.image_inpainting import InpaintingDataset
from torch.utils.data import DataLoader

# settings
from xConfig.image_inpainting import get_inpainting_opts

# metrics
from xMetric.common import mse
from xMetric.image import psnr

from base_coord_system import BaseCoordSystem, run_main

class ImgInpaintCoordSystem(BaseCoordSystem):
    def setup(self, stage=None):
        self.train_dataset = InpaintingDataset(hparams.image_path,
                                              hparams.img_wh,
                                              sampling_ratio=hparams.sampling_ratio,
                                              split='train')


        self.val_dataset = InpaintingDataset(hparams.image_path,
                                             hparams.img_wh,
                                             sampling_ratio=hparams.sampling_ratio,
                                             split='val')

    def train_dataloader(self):
        return DataLoader(self.train_dataset,
                          shuffle=True,
                          num_workers=4,
                          batch_size=self.hparams.batch_size,
                          pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset,
                          shuffle=False,
                          num_workers=4,
                          batch_size=self.hparams.batch_size,
                          pin_memory=True)

    def training_step(self, batch, batch_idx):
        rgb_pred = self(batch['uv'])['model_out']

       
        loss = mse(rgb_pred, batch['rgb'])
        psnr_ = psnr(rgb_pred, batch['rgb']) # [N. 3]

        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/psnr', psnr_, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        rgb_pred = self(batch['uv'])['model_out']

        loss = mse(rgb_pred, batch['rgb'], reduction='none')

        log = {'val_loss': loss,
               'rgb_gt': batch['rgb'],
               'rgb_pred': rgb_pred
            }


        self.validation_step_outputs.append(log)

    def on_validation_epoch_end(self):
        mean_loss = torch.cat([x['val_loss'] for x in self.validation_step_outputs]).mean()
        mean_psnr = -10*torch.log10(mean_loss)
        rgb_gt = torch.cat([x['rgb_gt'] for x in self.validation_step_outputs])
        rgb_gt = rearrange(rgb_gt, '(h w) c -> c h w',
                           h=hparams.img_wh[1],
                           w=hparams.img_wh[0])
        rgb_pred = torch.cat([x['rgb_pred'] for x in self.validation_step_outputs])
        rgb_pred = rearrange(rgb_pred, '(h w) c -> c h w',
                             h=hparams.img_wh[1],
                             w=hparams.img_wh[0])

        self.logger.experiment.add_images('val/gt_pred',
                                          torch.stack([rgb_gt, rgb_pred]),
                                          self.global_step)

        self.log('val/loss', mean_loss, prog_bar=True)
        self.log('val/psnr', mean_psnr, prog_bar=True)

        if self.hparams.save_vis and  (self.current_epoch+1) % self.hparams.vis_every == 0:
            import os
            from torchvision.utils import save_image

            pred_path = os.path.join(self.logger.log_dir, "pred")
            os.makedirs(pred_path, exist_ok=True)
            
            metrics_txt = []
            metrics_txt.append(f"epoch: {self.current_epoch}\n")
            metrics_txt.append(f"val/psnr:  {mean_psnr}\n\n")

            with open(os.path.join(self.logger.log_dir, "metrics.txt"), "a") as file:
                file.writelines(metrics_txt)

            save_image(rgb_pred, os.path.join(pred_path, f"pred_{self.current_epoch}.png"))

        
        self.validation_step_outputs.clear()  # free memory


if __name__ == '__main__':
    hparams = get_inpainting_opts()
    system = ImgInpaintCoordSystem(hparams)
    run_main(system, hparams)