# datasets
from xDataset.ct_recon import CTImageDataset, radon

# settings
from xConfig.ct_recon import get_ct_opts

# metrics
from xMetric.common import mse
from xMetric.image import psnr

# viser
import matplotlib.pyplot as plt

from base_coord_system import BaseCoordSystem, run_main

class CTCoordSystem(BaseCoordSystem):
    def setup(self, stage=None):
        self.dataset = CTImageDataset(hparams.data_path,
                                      proj=hparams.proj)

        # data settings
        self.thetas = self.dataset.thetas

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

        loss = mse(sinogram_pred, batch['gt_sinogram'])
        psnr_ = psnr(model_output, batch['gt_image'])

        log = {'val_loss': loss,
               'val_psnr': psnr_,
               'gt_sinogram': batch['gt_sinogram'],
               'gt_image': batch['gt_image']
               }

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

        if self.hparams.save_vis and  (self.current_epoch+1) % self.hparams.vis_every == 0:
            import os
            from torchvision.utils import save_image
            pred_path = os.path.join(self.logger.log_dir, "pred")
            os.makedirs(pred_path, exist_ok=True)
            
            metrics_txt = []
            metrics_txt.append(f"epoch: {self.current_epoch}\n")
            metrics_txt.append(f"val/psnr:  {val_psnr}\n\n")

            with open(os.path.join(self.logger.log_dir, "metrics.txt"), "a") as file:
                file.writelines(metrics_txt)

            save_image(rec_image[0][0], os.path.join(pred_path, f"pred_{self.current_epoch}.png"))

        
        self.validation_step_outputs = {}  # free memory


if __name__ == '__main__':
    hparams = get_ct_opts()
    system = CTCoordSystem(hparams)
    run_main(system, hparams)
