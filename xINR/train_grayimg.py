import torch
from einops import rearrange

from opt import get_gray_opts

# datasets
from dataset import PossionDataset
from torch.utils.data import DataLoader

# models
from models import PE, MLP, KAN, Siren, GaborNet, MultiscaleBACON

# metrics
from metrics import mse, psnr


# optimizer
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import TQDMProgressBar, ModelSummary
from pytorch_lightning.loggers import TensorBoardLogger
from torch.autograd import grad
import matplotlib.colors as colors
import math
import numpy as np
import cv2
import cmapy

seed_everything(42, workers=True)


def get_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

class CoordSystem_Base(LightningModule):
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
            P = hparams.sc*torch.normal(torch.zeros(2, 256),
                                        torch.ones(2, 256)) # (2, 256)
            self.pe = PE(P)
            self.mlp = MLP(n_in=self.pe.out_dim,
                           n_out=hparams.n_out)

        # elif hparams.arch == 'siren_org':
        #     self.mlp = modules.SingleBVPNet(type='sine', mode='mlp', sidelength=(256, 256))
        elif hparams.arch == 'siren':
            self.mlp = Siren(first_omega_0=hparams.first_omega_0,
                             hidden_omega_0=hparams.omega_0,
                             outermost_linear=hparams.outermost_linear,
                             hidden_layers=3,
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
        if self.hparams.use_pe or self.hparams.arch=='ff':
            x = self.pe(x)
        return self.mlp(x)
        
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
        self.opt = Adam(self.mlp.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(self.opt, self.hparams.num_epochs, self.hparams.lr/1e2)

        return [self.opt], [scheduler]

    def laplace(self, y, x):
        grad = self.gradient(y, x)
        return self.divergence(grad, x)

    def divergence(self, y, x):
        div = 0.
        for i in range(y.shape[-1]):
            div += grad(y[..., i], x, torch.ones_like(y[..., i]), create_graph=True)[0][..., i:i+1]
        return div

    def gradient(self, y, x, grad_outputs=None):
        if grad_outputs is None:
            grad_outputs = torch.ones_like(y)
        grad = torch.autograd.grad(y, [x], grad_outputs=grad_outputs, create_graph=True)[0]
        return grad
    
    def rescale_img(self, x, mode='scale', perc=None, tmax=1.0, tmin=0.0):
        if (mode == 'scale'):
            if perc is None:
                xmax = torch.max(x)
                xmin = torch.min(x)
            else:
                xmin = np.percentile(x.detach().cpu().numpy(), perc)
                xmax = np.percentile(x.detach().cpu().numpy(), 100 - perc)
                x = torch.clamp(x, xmin, xmax)
            if xmin == xmax:
                return 0.5 * torch.ones_like(x) * (tmax - tmin) + tmin
            x = ((x - xmin) / (xmax - xmin)) * (tmax - tmin) + tmin
        elif (mode == 'clamp'):
            x = torch.clamp(x, 0, 1)
        return x
    
    def grads2img(self, gradients):
        mG = gradients.detach().squeeze(0).permute(-2, -1, -3).cpu()

        # assumes mG is [row,cols,2]
        nRows = mG.shape[0]
        nCols = mG.shape[1]
        mGr = mG[:, :, 0]
        mGc = mG[:, :, 1]
        mGa = np.arctan2(mGc, mGr)
        mGm = np.hypot(mGc, mGr)
        mGhsv = np.zeros((nRows, nCols, 3), dtype=np.float32)
        mGhsv[:, :, 0] = (mGa + math.pi) / (2. * math.pi)
        mGhsv[:, :, 1] = 1.

        nPerMin = np.percentile(mGm, 5)
        nPerMax = np.percentile(mGm, 95)
        mGm = (mGm - nPerMin) / (nPerMax - nPerMin)
        mGm = np.clip(mGm, 0, 1)

        mGhsv[:, :, 2] = mGm
        mGrgb = colors.hsv_to_rgb(mGhsv)
        return torch.from_numpy(mGrgb).permute(2, 0, 1)

    def to_uint8(self, x):
        return (255. * x).astype(np.uint8)
    
    @torch.enable_grad()
    def validation_step(self, batch, batch_idx):
        # if (self.current_epoch+1) % 20 == 0 and self.global_step % self.current_epoch == self.iter_per_epoch-1:
        res = self(batch['uv'])
        pred_img = res['model_out']
        pred_gradient = self.gradient(pred_img, res['model_in'])
        pred_laplace = self.divergence(pred_gradient, res['model_in'])
        log = {}
        log['pred_img'] = pred_img.detach()
        log['gt_img'] = batch['img']
        log['pred_gradient'] = pred_gradient.detach()
        log['gt_gradient'] = batch['gradient']
        log['pred_laplace'] = pred_laplace.detach()
        log['gt_laplace'] = batch['laplace']
        self.validation_step_outputs.append(log)
        self.opt.zero_grad()
        
    def on_validation_epoch_end(self):
        gt_img = torch.cat([x['gt_img'] for x in self.validation_step_outputs])
        gt_img = rearrange(gt_img, '(h w) c -> c h w',
                           h=self.hparams.img_wh[1],
                           w=self.hparams.img_wh[0])
        gt_img = self.rescale_img((gt_img+1) / 2, mode='clamp')
                    
        pred_img = torch.cat([x['pred_img'] for x in self.validation_step_outputs])
        pred_img = rearrange(pred_img, '(h w) c -> c h w',
                           h=self.hparams.img_wh[1],
                           w=self.hparams.img_wh[0])
        pred_img = self.rescale_img((pred_img+1)/2, mode='clamp')
        
        pred_gradient = torch.cat([x['pred_gradient'] for x in self.validation_step_outputs])
        pred_gradient = self.grads2img(rearrange(pred_gradient, '(h w) c -> c h w',
                                        h=self.hparams.img_wh[1],
                                        w=self.hparams.img_wh[0]))

        gt_gradient = torch.cat([x['gt_gradient'] for x in self.validation_step_outputs])
        gt_gradient = self.grads2img(rearrange(gt_gradient, '(h w) c -> c h w',
                                        h=self.hparams.img_wh[1],
                                        w=self.hparams.img_wh[0]))

        pred_laplace = torch.cat([x['pred_laplace'] for x in self.validation_step_outputs])
        pred_laplace = rearrange(pred_laplace, '(h w) c -> c h w',
                           h=self.hparams.img_wh[1],
                           w=self.hparams.img_wh[0])
        pred_laplace = cv2.cvtColor(cv2.applyColorMap(self.to_uint8(self.rescale_img(
            pred_laplace, perc=2).permute(1,2,0).squeeze(0).detach().cpu().numpy()), cmapy.cmap('RdBu')), cv2.COLOR_BGR2RGB)
        pred_laplace = torch.from_numpy(pred_laplace).permute(2,0,1)/255
        
        
        gt_laplace = torch.cat([x['gt_laplace'] for x in self.validation_step_outputs])
        gt_laplace = rearrange(gt_laplace, '(h w) c -> c h w',
                           h=self.hparams.img_wh[1],
                           w=self.hparams.img_wh[0])
        gt_laplace = cv2.cvtColor(cv2.applyColorMap(self.to_uint8(self.rescale_img(
            gt_laplace, perc=2).permute(1,2,0).squeeze(0).detach().cpu().numpy()), cmapy.cmap('RdBu')), cv2.COLOR_BGR2RGB)
        gt_laplace = torch.from_numpy(gt_laplace).permute(2,0,1)/255
        
        # ipdb.set_trace()

        img_psnr = -10*torch.log10(((pred_img-gt_img)**2).mean()).item()
        gradient_psnr = -10*torch.log10(((pred_gradient-gt_gradient)**2).mean()).item()
        laplace_psnr = -10*torch.log10(((pred_laplace-gt_laplace)**2).mean()).item()

        self.logger.experiment.add_images('val/img_vs',
                                          torch.stack([pred_img, gt_img]),
                                          self.global_step)
        self.logger.experiment.add_images('val/grad_vs',
                                          torch.stack([pred_gradient, gt_gradient]),
                                          self.global_step)
        self.logger.experiment.add_images('val/laplace_vs',
                                          torch.stack([pred_laplace, gt_laplace]),
                                          self.global_step)
        self.log('val/img_psnr', img_psnr, prog_bar=True)
        self.log('val/gradient_psnr', gradient_psnr, prog_bar=True)
        self.log('val/laplace_psnr', laplace_psnr, prog_bar=True)
        
        self.validation_step_outputs.clear()  # free memory
        
    
# import meta_modules, modules
class CoordMLPSystem(CoordSystem_Base):
    def setup(self, stage=None):
        self.train_dataset = self.val_dataset = PossionDataset(type='img', sidelength=self.hparams.img_wh[0])
    def training_step(self, batch, batch_idx):
        res = self(batch['uv'])
        pred_img = res['model_out']
        loss = mse(pred_img, batch['img'])
        psnr_ = psnr(self.rescale_img((pred_img+1)/2, mode='clamp'), self.rescale_img((batch['img']+1) / 2, mode='clamp'))
        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/psnr', psnr_, prog_bar=True)
        return loss
    
        
def run_main(system, hparams):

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
    

if __name__ == '__main__':
    hparams = get_gray_opts()
    system = CoordMLPSystem(hparams)
    run_main(system, hparams)