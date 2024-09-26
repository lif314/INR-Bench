import os

# datasets
from xDataset.ct_recon import CTImageDataset, radon
from torch.utils.data import DataLoader

# settings
from xOpt.ct_recon import get_ct_opts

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

# viser
import matplotlib.pyplot as plt

seed_everything(42, workers=True)

def get_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


class CoordSystem(LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)

        self.validation_step_outputs = {}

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
        self.dataset = CTImageDataset(hparams.image_path,
                                      proj=hparams.proj)

        # data settings
        self.thetas = self.dataset.thetas

    def train_dataloader(self):
        return DataLoader(self.dataset,
                          shuffle=False,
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
        model_output = self(batch['uv'].squeeze(0))['model_out'].unsqueeze(0) # [1, 65536, 1]

        H, W  = hparams.img_wh[1], hparams.img_wh[0]
        model_output = model_output.reshape(-1, H, W)[None, ...]
        # Compute the sinogram of output
        sinogram_pred = radon(model_output, self.thetas)
        
        if hparams.arch=='bacon':
            loss = sum(mse(x, batch['gt_sinogram']) for x in sinogram_pred)
            psnr_ = psnr(model_output[-1], batch['gt_image'])
        else:
            loss = ((sinogram_pred - batch['gt_sinogram'])**2).mean()
            psnr_ = psnr(model_output, batch['gt_image'])
        
        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss)
        self.log('train/psnr', psnr_, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        model_output = self(batch['uv'].squeeze(0))['model_out'].unsqueeze(0) # [1, 65536, 1]

        H, W  = hparams.img_wh[1], hparams.img_wh[0] 
        model_output = model_output.reshape(-1, H, W)[None, ...] # [1, 1, 256, 256]
        # print("model_out: ", model_output.shape)
        # Compute the sinogram of output
        sinogram_pred = radon(model_output, self.thetas)

        if hparams.arch=='bacon':
            loss = sum(mse(x, batch['gt_sinogram']) for x in sinogram_pred)
            psnr_ = psnr(model_output[-1], batch['gt_image'])
        else:
            loss = mse(sinogram_pred, batch['gt_sinogram'])
            psnr_ = psnr(model_output, batch['gt_image'])

        log = {'val_loss': loss,
               'val_psnr': psnr_,
               'gt_sinogram': batch['gt_sinogram'],
               'gt_image': batch['gt_image']
               }

        if hparams.arch=='bacon':
            log['pred_sinogram'] = sinogram_pred[-1]
            log['model_output'] = model_output[-1]
        else:
            log['pred_sinogram'] = sinogram_pred
            log['model_output'] = model_output

        self.validation_step_outputs = log

    def on_validation_epoch_end(self):
        val_loss = self.validation_step_outputs["val_loss"]
        val_psnr = self.validation_step_outputs["val_psnr"]
        gt_sinogram = self.validation_step_outputs["gt_sinogram"].squeeze(0)
        gt_image = self.validation_step_outputs["gt_image"]
        pred_sinogram = self.validation_step_outputs["pred_sinogram"]
        model_output = self.validation_step_outputs["model_output"]

        rec_image = (model_output - model_output.min()) / (model_output.max() - model_output.min())
        
        ### Plot                                                                   
        fig, axes = plt.subplots(1, 4, figsize=(10, 10))
        subplot_info = [
            {'title': 'Ground Truth', 'image': gt_image[0][0].detach().cpu().numpy(), 'cmap': 'gray'},
            {'title': 'Reconstructed', 'image': rec_image[0][0].detach().cpu().detach().numpy(), 'cmap': 'gray'},
            {'title': 'Sinogram GT', 'image': gt_sinogram.cpu().detach().numpy(), 'cmap': 'viridis'},
            {'title': 'Sinogram', 'image': pred_sinogram.cpu().detach().numpy(), 'cmap': 'viridis'}]
        for ax, info in zip(axes, subplot_info):
            ax.set_title(info['title'])
            ax.imshow(info['image'], cmap=info['cmap'])
            ax.axis('off')
        
        self.logger.experiment.add_figure('val/Image_Sinogram',
                                          fig,
                                          self.global_step)

        self.log('val/loss', val_loss, prog_bar=True)
        self.log('val/psnr', val_psnr, prog_bar=True)
        
        self.validation_step_outputs = {}  # free memory


if __name__ == '__main__':
    hparams = get_ct_opts()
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