from xConfig.vanilla_nerf import get_vanilla_nerf_opts
import torch
from collections import defaultdict
import os
from einops import rearrange
import imageio

from torch.utils.data import DataLoader
from xDataset.vanilla_nerf_dataset import dataset_dict

# models
from xModel.vanilla_nerf import Embedding, NeRF
from xModel.vanilla_nerf_render import render_rays

# optimizer, scheduler, visualization
from tools.utils import *

# losses
from xMetric.nerf import loss_dict
from xMetric.image import psnr

# pytorch-lightning
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning import LightningModule, Trainer

from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger

seed_everything(42, workers=True)


class NeRFSystem(LightningModule):
    def __init__(self, hparams):
        super(NeRFSystem, self).__init__()
        self.save_hyperparameters(hparams)

        self.validation_step_outputs = []

        self.loss = loss_dict[hparams.loss_type]()

        # self.embedding_xyz = Embedding(3, 10) # 10 is the default number
        # self.embedding_dir = Embedding(3, 4) # 4 is the default number

        self.nerf_coarse = NeRF(hparams=hparams)

        self.embeddings = [self.nerf_coarse.embedding_xyz, self.nerf_coarse.embedding_dir]
        self.models = [self.nerf_coarse]
        if hparams.N_importance > 0:
            self.nerf_fine = NeRF(hparams=hparams)
            self.models += [self.nerf_fine]

        print("nerf_coarse: ", self.nerf_coarse)

    def decode_batch(self, batch):
        rays = batch['rays'] # (B, 8)
        rgbs = batch['rgbs'] # (B, 3)
        return rays, rgbs

    def forward(self, rays):
        """Do batched inference on rays using chunk."""
        B = rays.shape[0]
        results = defaultdict(list)
        for i in range(0, B, self.hparams.chunk):
            rendered_ray_chunks = \
                render_rays(self.models,
                            self.embeddings,
                            rays[i:i+self.hparams.chunk],
                            self.hparams.N_samples,
                            self.hparams.use_disp,
                            self.hparams.perturb,
                            self.hparams.noise_std,
                            self.hparams.N_importance,
                            self.hparams.chunk, # chunk size is effective in val mode
                            self.train_dataset.white_back)

            for k, v in rendered_ray_chunks.items():
                results[k] += [v]

        for k, v in results.items():
            results[k] = torch.cat(v, 0)
        return results

    def prepare_data(self):
        dataset = dataset_dict[self.hparams.dataset_name]
        kwargs = {'root_dir': self.hparams.data_path,
                  'img_wh': tuple(self.hparams.img_wh)}
        if self.hparams.dataset_name == 'llff':
            kwargs['spheric_poses'] = self.hparams.spheric_poses
            kwargs['val_num'] = self.hparams.num_gpus
        self.train_dataset = dataset(split='train', **kwargs)
        self.val_dataset = dataset(split='val', **kwargs)

    def configure_optimizers(self):
        self.optimizer = get_optimizer(self.hparams, self.models)
        scheduler = get_scheduler(self.hparams, self.optimizer)
        
        return [self.optimizer], [scheduler]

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
                          batch_size=1, # validate one image (H*W rays) at a time
                          pin_memory=True)
    
    def training_step(self, batch, batch_nb):
        log = {'lr': get_learning_rate(self.optimizer)}
        rays, rgbs = self.decode_batch(batch)
        results = self(rays)
        log['train/loss'] = loss = self.loss(results, rgbs)
        typ = 'fine' if 'rgb_fine' in results else 'coarse'

        with torch.no_grad():
            psnr_ = psnr(results[f'rgb_{typ}'], rgbs)
            log['train/psnr'] = psnr_
        
        self.log('train/loss', loss)
        self.log('train/psnr', psnr_, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_nb):
        rays, rgbs = self.decode_batch(batch)
        rays = rays.squeeze() # (H*W, 3)
        rgbs = rgbs.squeeze() # (H*W, 3)
        results = self(rays)
        log = {'val_loss': self.loss(results, rgbs)}
        typ = 'fine' if 'rgb_fine' in results else 'coarse'
    
        # if batch_nb == 0:
        if not self.hparams.no_save_test: # save test image to disk
            W, H = self.hparams.img_wh
            img = results[f'rgb_{typ}'].view(H, W, 3).cpu()
            img = img.permute(2, 0, 1) # (3, H, W)
            img_gt = rgbs.view(H, W, 3).permute(2, 0, 1).cpu() # (3, H, W)
            depth = visualize_depth(results[f'depth_{typ}'].view(H, W)) # (3, H, W)
            stack = torch.stack([img_gt, img, depth]) # (3, 3, H, W)
            self.logger.experiment.add_images('val/GT_pred_depth',
                                               stack, self.global_step)
            # save disk
            idx = batch['idx'].item()
            rgb_pred_np = results[f'rgb_{typ}'].cpu().numpy()
            rgb_pred_np = rearrange(rgb_pred_np, '(h w) c -> h w c', h=H)
            rgb_pred_np = (rgb_pred_np*255).astype(np.uint8)
            depth_np = results[f'depth_{typ}'].cpu().numpy()
            depth_np = depth2img(rearrange(depth_np, '(h w) -> h w', h=H))
            
            val_dir = os.path.join(self.logger.log_dir, f"pred_{self.current_epoch}")

            os.makedirs(val_dir, exist_ok=True)
            imageio.imsave(os.path.join(val_dir, f'{idx:03d}_{typ}_rgb.png'), rgb_pred_np)
            imageio.imsave(os.path.join(val_dir, f'{idx:03d}_{typ}_depth.png'), depth_np)
            
           
        log['val_psnr'] = psnr(results[f'rgb_{typ}'], rgbs)

        self.validation_step_outputs.append(log)

    def on_validation_epoch_end(self):
        mean_loss = torch.stack([x['val_loss'] for x in self.validation_step_outputs]).mean()
        mean_psnr = torch.stack([x['val_psnr'] for x in self.validation_step_outputs]).mean()
       
        self.log('val/loss', mean_loss)
        self.log('val/psnr', mean_psnr, prog_bar=True)

        # save metrics
        metrics_txt = []
        metrics_txt.append(f"epoch: {self.current_epoch}\n")
        metrics_txt.append(f"val/psnr:  {mean_psnr}\n")

        with open(os.path.join(self.logger.log_dir, "metrics.txt"), "a") as file:
            file.writelines(metrics_txt)

        self.validation_step_outputs.clear()  # free memory
        

if __name__ == '__main__':
    hparams = get_vanilla_nerf_opts()
    
    system = NeRFSystem(hparams)
    
    ckpt_cb = ModelCheckpoint(dirpath=hparams.ckpt_path,
                              filename='{epoch:d}',
                              save_weights_only=True,
                              every_n_epochs=hparams.num_epochs,
                              save_on_train_epoch_end=True,
                              monitor='val/loss',
                              mode='min',
                              save_top_k=5)
    
    pbar = TQDMProgressBar(refresh_rate=1)

    callbacks = [ckpt_cb, pbar]

    logger = TensorBoardLogger(save_dir=hparams.save_dir,
                               name=hparams.act,
                               default_hp_metric=False)

    trainer = Trainer(max_epochs=hparams.num_epochs,
                      check_val_every_n_epoch=hparams.check_val_every_n_epoch,
                      callbacks=callbacks,
                      logger=logger,
                      enable_model_summary=True,
                      accelerator='auto',
                      devices=1,
                      num_sanity_val_steps=-1 if hparams.val_only else 0,
                      precision=16,
                )

   
    trainer.fit(system, ckpt_path=hparams.ckpt_path)