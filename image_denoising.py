import torch
from einops import rearrange

from opt import get_denoising_opts

# datasets
from dataset import NoiseImageDataset
from torch.utils.data import DataLoader

# models
from models import PE, MLP, KAN, Siren, GaborNet, MultiscaleBACON

# metrics
from metrics import mse, psnr
import matplotlib.pyplot as plt

# optimizer
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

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

        if hparams.use_pe:
            P = torch.cat([torch.eye(2)*2**i for i in range(10)], 1) # (2, 2*10)
            self.pe = PE(P)

        if hparams.arch in ['relu', 'gaussian', 'quadratic',
                            'multi-quadratic', 'laplacian',
                            'super-gaussian', 'expsin']:
            kwargs = {'a': hparams.a, 'b': hparams.b}
            act = hparams.arch
            if hparams.use_pe:
                n_in = self.pe.out_dim
            else:
                n_in = hparams.in_features
            self.mlp = MLP(n_in=n_in, act=act, n_out=hparams.out_features,
                           act_trainable=hparams.act_trainable,
                           **kwargs)

        elif hparams.arch == 'ff':
            P = hparams.sc * torch.normal(torch.zeros(2, 256),
                                        torch.ones(2, 256)) # (2, 256)
            self.pe = PE(P)
            self.mlp = MLP(n_in=self.pe.out_dim,
                           n_out=hparams.out_features)

        elif hparams.arch == 'siren':
            self.mlp = Siren(first_omega_0=hparams.first_omega_0,
                             hidden_omega_0=hparams.omega_0,
                             outermost_linear=hparams.outermost_linear,
                             hidden_layers=4,
                             hidden_features=256,
                             out_features=hparams.out_features)

        elif hparams.arch == 'gabor':
            self.mlp = GaborNet(input_scale=max(hparams.img_wh)/4, out_size=hparams.out_features)

        elif hparams.arch == 'bacon':
            self.mlp = MultiscaleBACON(
                    frequency=[hparams.img_wh[0]//4, hparams.img_wh[1]//4], out_size=hparams.out_features)
        
        elif hparams.arch == 'kan':
            if hparams.use_pe:
                n_in = self.pe.out_dim
            else:
                n_in = hparams.in_features
            self.mlp = KAN(in_features=n_in,
                            hidden_features=hparams.hidden_features,
                            hidden_layers=hparams.hidden_layers,
                            out_features=hparams.out_features,
                            input_grid_size=hparams.input_grid_size,
                            hidden_grid_size=hparams.hidden_grid_size,
                            output_grid_size=hparams.output_grid_size,
                            basis=hparams.kan_basis
                        )
        print("Model: ", self.mlp)

    def forward(self, x):
        if hparams.use_pe or hparams.arch=='ff':
            x = self.pe(x)
        return self.mlp(x)
        
    def setup(self, stage=None):
        self.train_dataset = NoiseImageDataset(hparams.image_path,
                                          hparams.img_wh)

    def train_dataloader(self):
        return DataLoader(self.train_dataset,
                          shuffle=True,
                          num_workers=4,
                          batch_size=self.hparams.batch_size,
                          pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.train_dataset,
                          shuffle=False,
                          num_workers=4,
                          batch_size=self.hparams.batch_size,
                          pin_memory=True)

    def configure_optimizers(self):
        self.opt = Adam(self.mlp.parameters(), lr=self.hparams.lr)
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

    logger = TensorBoardLogger(save_dir=hparams.save_dir,
                               name=hparams.exp_name,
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