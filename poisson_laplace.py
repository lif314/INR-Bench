from xConfig.poisson_recon import get_laplace_opts

# datasets
from xDataset.poisson_recon import PoissonDataset

# metrics
from xMetric.common import mse
from xMetric.image import psnr

from poisson_gray import BasePoissonCoordSystem
from base_coord_system import run_main

class PoissonLapCoordSystem(BasePoissonCoordSystem):
    def setup(self, stage=None):
        self.dataset = PoissonDataset(img_path=hparams.data_path, type='laplace', sidelength=self.hparams.img_wh[0],
                                             split='train')
    def training_step(self, batch, batch_idx):
        res = self(batch['uv'])
        pred_img = res['model_out']
        pred_laplace = self.laplace(pred_img, res['model_in'])
        loss = mse(pred_laplace, batch['laplace']) * 1e-4
        psnr_ = psnr(self.rescale_img((pred_img+1)/2, mode='clamp'), self.rescale_img((batch['img']+1) / 2, mode='clamp'))
        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/psnr', psnr_, prog_bar=True)
        return loss


if __name__ == '__main__':
    hparams = get_laplace_opts()
    system = PoissonLapCoordSystem(hparams)
    run_main(system, hparams)