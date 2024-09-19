from opt import get_grad_opts

# datasets
from dataset import PossionDataset
# metrics
from metrics import mse, psnr

from train_grayimg import CoordSystem_Base, run_main


class CoordSystem(CoordSystem_Base):
    def setup(self, stage=None):
        self.train_dataset = self.val_dataset = PossionDataset(type='grad', sidelength=self.hparams.img_wh[0],
                                             split='train')
    def training_step(self, batch, batch_idx):
        res = self(batch['uv'])
        pred_img = res['model_out']
        pred_gradient = self.gradient(pred_img, res['model_in'])
        loss = mse(pred_gradient, batch['gradient'])
        psnr_ = psnr(self.rescale_img((pred_img+1)/2, mode='clamp'), self.rescale_img((batch['img']+1) / 2, mode='clamp'))
        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/psnr', psnr_, prog_bar=True)
        return loss
    

if __name__ == '__main__':
    hparams = get_grad_opts()
    system = CoordSystem(hparams)
    run_main(system, hparams)