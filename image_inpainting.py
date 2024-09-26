import torch
from einops import rearrange
import os

# datasets
from xDataset.image_inpainting import InpaintingDataset
from torch.utils.data import DataLoader

# settings
from xOpt.image_inpainting import get_inpainting_opts

# models
from xModel.mlps import MLP
from xModel.kans import KAN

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

    def configure_optimizers(self):
        self.opt = Adam(self.model.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(self.opt, 5000, hparams.lr/1e2)

        return [self.opt] , [scheduler]

    def training_step(self, batch, batch_idx):
        rgb_pred = self(batch['uv'])['model_out']

        if hparams.arch=='bacon':
            loss = sum(mse(x, batch['rgb']) for x in rgb_pred)
            psnr_ = psnr(rgb_pred[-1], batch['rgb'])
        else:
            loss = mse(rgb_pred, batch['rgb'])
            psnr_ = psnr(rgb_pred, batch['rgb']) # [N. 3]

        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/psnr', psnr_, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        rgb_pred = self(batch['uv'])['model_out']

        if hparams.arch=='bacon':
            loss = mse(rgb_pred[-1], batch['rgb'], reduction='none')
        else:
            loss = mse(rgb_pred, batch['rgb'], reduction='none')

        log = {'val_loss': loss,
               'rgb_gt': batch['rgb']}

        if hparams.arch=='bacon':
            log['rgb_pred'] = rgb_pred[-1]
        else:
            log['rgb_pred'] = rgb_pred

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
        
        self.validation_step_outputs.clear()  # free memory


if __name__ == '__main__':
    hparams = get_inpainting_opts()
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
                      check_val_every_n_epoch=hparams.check_val_every_n_epoch,
                      benchmark=True)

    trainer.fit(system)