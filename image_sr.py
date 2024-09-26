import torch
from einops import rearrange
import os

# datasets
from xDataset.image_sr import SRImageDataset
from torch.utils.data import DataLoader

# settings
from xOpt.image_sr import get_sr_opts

# models
from xModel.mlps import MLP
from xModel.kans import KAN

# metrics
from xMetric.common import mse
from xMetric.image import psnr
from pytorch_msssim import ssim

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
        self.training_step_outputs = []

        # Positional Encoding
        if hparams.pe_type == "None":
            pos_encode_configs = {'type': None}
        elif hparams.pe_type == "NeRF":
            pos_encode_configs = {'type':'frequency',
                                  'use_nyquist': True,
                                  'mapping_input': hparams.batch_size,
                                  'num_frequencies': hparams.num_frequencies}
        elif hparams.pe_type == "RFF":
            pos_encode_configs = {'type':'gaussian',
                                  'scale_B': hparams.ffn_scale,
                                  'mapping_input': hparams.mapping_input}

        # Model
        if hparams.arch == "mlp":
            kwargs = {'a': hparams.a, 'b': hparams.b}

            self.model = MLP(in_features=hparams.in_features,
                            out_features=hparams.out_features,
                            hidden_layers=4,
                            hidden_features=256,
                            act=hparams.mlp_act,
                            pos_encode_configs=pos_encode_configs,
                            act_trainable=hparams.act_trainable,
                            outermost_linear=True,
                            **kwargs
                        )
        elif hparams.arch == 'kan':
            self.model = KAN(in_features=hparams.in_features,
                            hidden_features=hparams.hidden_features,
                            hidden_layers=hparams.hidden_layers,
                            out_features=hparams.out_features,
                            input_grid_size=hparams.input_grid_size,
                            hidden_grid_size=hparams.hidden_grid_size,
                            output_grid_size=hparams.output_grid_size,
                            basis=hparams.kan_act,
                            pos_encode_configs= pos_encode_configs
                        )

        print("Model: ", self.model)

    def forward(self, x):
        return self.model(x)
        
    def setup(self, stage=None):
        self.lr_dataset = SRImageDataset(hparams.image_path,
                                        split='train',
                                        upscale_factor=hparams.upscale_factor)
        self.lr_hw = self.lr_dataset.lr_hw
        self.hr_dataset = SRImageDataset(hparams.image_path,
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

    def configure_optimizers(self):
        self.opt = Adam(self.model.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(self.opt, hparams.num_epochs, hparams.lr/1e2)

        return [self.opt], [scheduler]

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
        
        self.validation_step_outputs.clear()  # free memory


if __name__ == '__main__':
    hparams = get_sr_opts()
    system = CoordSystem(hparams)

    pbar = TQDMProgressBar(refresh_rate=1)
    model_summary = ModelSummary(max_depth=-1)
    callbacks = [pbar, model_summary]

    logger = TensorBoardLogger(save_dir=os.path.join(hparams.save_dir, hparams.arch),
                               name=hparams.kan_act if hparams.arch== 'kan' else hparams.mlp_act,
                               default_hp_metric=False)

    trainer = Trainer(max_epochs=hparams.num_epochs,
                      callbacks=callbacks,
                      logger=logger,
                      enable_model_summary=True,
                      accelerator='auto',
                      devices=1,
                      num_sanity_val_steps=0,
                      log_every_n_steps=1,
                      check_val_every_n_epoch=hparams.check_val_every_n_epoch, # 100
                      benchmark=True)

    trainer.fit(system)