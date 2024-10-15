import torch
import os

# datasets
from xDataset.sdf_reg import SDFDataset, march_and_save

# settings
from xConfig.sdf_reg import get_sdf_opts

# metrics
from xMetric.common import mse
from xMetric.sdf import get_IoU

from base_coord_system import BaseCoordSystem, run_main

class SDFCoordSystem(BaseCoordSystem):
    def setup(self, stage=None):
        self.dataset = SDFDataset(hparams.data_path,
                                  res=hparams.res)

        # data settings
        self.H, self.W, self.T = self.dataset.H, self.dataset.W, self.dataset.T
        self.mesh_whl = self.dataset.mesh_whl

    def training_step(self, batch, batch_idx):
        model_output = self(batch['xyz'])['model_out']
        loss = mse(model_output, batch['gt'])

        iou = get_IoU(model_output, batch['gt'], hparams.mcubes_thres)
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/iou', iou, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        model_output = self(batch['xyz'])['model_out']

        loss = mse(model_output, batch['gt'], reduction='none')

        iou = get_IoU(model_output, batch['gt'], hparams.mcubes_thres)

        self.validation_step_outputs.append({'pred': model_output,
                                             'val_loss': loss,
                                             'val_iou': iou
                                             })

    def on_validation_epoch_end(self):
        mean_loss = torch.cat([x['val_loss'] for x in self.validation_step_outputs]).mean()
        mean_iou = torch.stack([x['val_iou'] for x in self.validation_step_outputs]).mean()
        
        self.log('val/loss', mean_loss, prog_bar=True)
        self.log('val/iou', mean_iou, prog_bar=True)

        # Marching and saving volumes
        model_output = torch.cat([x['pred'] for x in self.validation_step_outputs])

        imrec = model_output.reshape(self.H, self.W, self.T).detach().cpu().numpy()
        
        pred_path = os.path.join(self.logger.log_dir, 'pred')
        expname = os.path.splitext(os.path.basename(hparams.data_path))[0]
        os.makedirs(pred_path, exist_ok=True)
        save_path = os.path.join(pred_path, f'pred_{expname}_{self.current_epoch}.ply')

        march_and_save(imrec, self.mesh_whl, hparams.mcubes_thres, save_path, True)

        metrics_txt = []
        metrics_txt.append(f"epoch: {self.current_epoch}\n")
        metrics_txt.append(f"val/psnr:  {mean_iou}\n\n")

        with open(os.path.join(self.logger.log_dir, "metrics.txt"), "a") as file:
            file.writelines(metrics_txt)

        
        self.validation_step_outputs.clear()

if __name__ == '__main__':
    hparams = get_sdf_opts()
    system = SDFCoordSystem(hparams)
    run_main(system, hparams)