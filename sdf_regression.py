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
    hparams = get_sdf_opts()
    system = SDFCoordSystem(hparams)
    run_main(system, hparams)