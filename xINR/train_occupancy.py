import torch

from opt import get_occ_opts
import os

# datasets
from dataset import SDFDataset
from torch.utils.data import DataLoader

# models
from models import PE, MLP, KAN, Siren, GaborNet, MultiscaleBACON

# metrics
from metrics import get_IoU, mse
from utils.data_utils import march_and_save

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
            self.mlp = MLP(n_in=n_in,
                           act=act,
                           n_out=hparams.out_features,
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
                             hidden_layers=3,
                             hidden_features=256,
                             in_features=hparams.in_features,
                             out_features=hparams.out_features)

        elif hparams.arch == 'gabor':
            self.mlp = GaborNet(in_size=hparams.in_features,
                                input_scale=max(hparams.img_wh)/4,
                                out_size=hparams.out_features)

        elif hparams.arch == 'bacon':
            self.mlp = MultiscaleBACON(
                    in_size=hparams.in_features,
                    frequency=[hparams.img_wh[0]//4, hparams.img_wh[1]//4],
                    out_size=hparams.out_features)
        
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
        self.dataset = SDFDataset(hparams.input_path,
                                  res=hparams.res)

        # data settings
        self.H, self.W, self.T = self.dataset.H, self.dataset.W, self.dataset.T
        self.mesh_whl = self.dataset.mesh_whl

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
        self.opt = Adam(self.mlp.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(self.opt, hparams.num_epochs, hparams.lr/1e2)

        return [self.opt], [scheduler]

    def training_step(self, batch, batch_idx):
        model_output = self(batch['xyz'])['model_out']
        
        if hparams.arch=='bacon':
            pred = model_output[-1]
        else:
            pred = model_output

        # Calculate the output loss
        loss = mse(pred, batch['gt'])

        iou = get_IoU(pred, batch['gt'], hparams.mcubes_thres)

        # # Calculate the output loss
        # loss = mse(model_output, batch['gt'])

        # iou = get_IoU(model_output, batch['gt'], hparams.mcubes_thres)

        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/iou', iou, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        model_output = self(batch['xyz'])['model_out']

        # if hparams.arch=='bacon':
        #     loss = mse(model_output[-1], batch['gt'], reduction='none')
        # else:
        #     loss = mse(model_output, batch['gt'], reduction='none')

        # iou = get_IoU(model_output, batch['gt'], hparams.mcubes_thres)

        # log = {'val_loss': loss,
            #    'val_iou': iou}
        
        # print("val_iou: ", iou)

        if hparams.arch=='bacon':
            pred = model_output[-1]
        else:
            pred = model_output

        # Calculate the output loss
        loss = mse(pred, batch['gt'])

        # iou = get_IoU(pred, batch['gt'], hparams.mcubes_thres)

        self.log('val/loss', loss, prog_bar=True)
        # self.log('val/iou', iou, prog_bar=True)

        self.validation_step_outputs.append({'pred': pred})

    def on_validation_epoch_end(self):
        # mean_loss = torch.cat([x['val_loss'] for x in self.validation_step_outputs]).mean()
        # mean_iou =  torch.stack([x['val_iou'] for x in self.validation_step_outputs]).mean()
        
        model_output = torch.cat([x['pred'] for x in self.validation_step_outputs])

        # Marching and saving volumes
        # print("model: ", model_output.shape) # torch.Size([124251499, 1])
        imrec = model_output.reshape(self.H, self.W, self.T).detach().cpu().numpy()
        
        expname = os.path.splitext(os.path.basename(hparams.input_path))[0]
        os.makedirs(self.logger.log_dir, exist_ok=True)
        savename = f'{self.logger.log_dir}/{expname}_{self.current_epoch}.ply'
        march_and_save(imrec, self.mesh_whl, hparams.mcubes_thres, savename, True)

        # self.log('val/loss', mean_loss, prog_bar=True)
        # self.log('val/iou', mean_iou, prog_bar=True)
        
        self.validation_step_outputs.clear()  # free memory

if __name__ == '__main__':
    hparams = get_occ_opts()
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