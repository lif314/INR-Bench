import torch
from einops import rearrange
import os

# datasets
from xDataset.image_denoising import DenoiseImageDataset
from torch.utils.data import DataLoader

# settings
from xOpt.image_denoising import get_denoising_opts

# models
from xModel.INR import INR

# metrics
from xMetric.common import mse
from xMetric.image import psnr

# optimizer
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# pytorch lightning
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import TQDMProgressBar, ModelSummary
from pytorch_lightning.loggers import TensorBoardLogger

seed_everything(42, workers=True)

def get_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


class CoordSystem(LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)

        self.validation_step_outputs = []

        self.model = INR(hparams)

        print("Model: ", self.model)

    def forward(self, x):
        return self.model(x)
        
    def setup(self, stage=None):
        self.dataset = DenoiseImageDataset(hparams.image_path,
                                                 hparams.img_wh)

    def train_dataloader(self):
        return DataLoader(self.dataset,
                          shuffle=True,
                          num_workers=4,
                          batch_size=self.hparams.batch_size,
                          pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.dataset,
                          shuffle=False,
                          num_workers=4,
                          batch_size=self.hparams.batch_size,
                          pin_memory=True)

    def configure_optimizers(self):
        self.opt = Adam(self.model.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(self.opt, hparams.num_epochs, hparams.lr/1e2)

        return [self.opt], [scheduler]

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
                           h=hparams.img_wh[1],
                           w=hparams.img_wh[0])
        rgb_pred = torch.cat([x['rgb_pred'] for x in self.validation_step_outputs])
        rgb_pred = rearrange(rgb_pred, '(h w) c -> c h w',
                             h=hparams.img_wh[1],
                             w=hparams.img_wh[0])
        
        rgb_gt = torch.cat([x['gt_rgb'] for x in self.validation_step_outputs])
        rgb_gt = rearrange(rgb_gt, '(h w) c -> c h w',
                             h=hparams.img_wh[1],
                             w=hparams.img_wh[0])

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
    system = CoordSystem(hparams)

    pbar = TQDMProgressBar(refresh_rate=1)
    model_summary = ModelSummary(max_depth=-1)
    callbacks = [pbar, model_summary]

    logger = TensorBoardLogger(save_dir=os.path.join(hparams.save_dir, hparams.arch),
                               name=hparams.act,
                               default_hp_metric=False)
    
    trainer = Trainer(max_epochs=hparams.num_epochs,
                      callbacks=callbacks,
                      logger=logger,
                      enable_model_summary=True,
                      accelerator='auto',
                      devices=1,
                      num_sanity_val_steps=0,
                      log_every_n_steps=1,
                      check_val_every_n_epoch=hparams.check_val_every_n_epoch,
                      benchmark=True)

    trainer.fit(system)