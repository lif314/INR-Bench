import torch

# datasets
from xDataset.audio import AudioDataset

# settings
from xConfig.audio import get_audio_opts

# metrics
from xMetric.common import mse
from xMetric.audio import calc_snr, compute_log_distortion

# viser
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

from base_coord_system import BaseCoordSystem, run_main


class AudioCoordMLPSystem(BaseCoordSystem):
    def setup(self, stage=None):
        self.dataset = AudioDataset(wav_path=hparams.data_path)
        self.rate = self.dataset.rate

    def training_step(self, batch, batch_idx):
        a_pred = self(batch['t'])['model_out']

        loss = mse(a_pred, batch['a'])

        snr_ = calc_snr(a_pred, batch['a'])

        self.log('lr', self.opt.param_groups[0]['lr'])
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/snr', snr_, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        a_pred = self(batch['t'])['model_out']

        loss = mse(a_pred, batch['a'], reduction='none')

        log = {'val_loss': loss,
               't': batch['t'],
               'a_gt': batch['a'],
                'a_pred': a_pred,
            }

        self.validation_step_outputs.append(log)

    def on_validation_epoch_end(self):
        mean_loss = torch.cat([x['val_loss'] for x in self.validation_step_outputs]).mean()
        a_gt = torch.cat([x['a_gt'] for x in self.validation_step_outputs])
        a_pred = torch.cat([x['a_pred'] for x in self.validation_step_outputs])

        mean_snr = calc_snr(a_pred.detach().clone(), a_gt)
        mean_lsd = compute_log_distortion(a_pred.detach().clone().cpu(), a_gt.cpu())
        
        t = torch.cat([x['t'] for x in self.validation_step_outputs])
        
        a_error = a_gt - a_pred

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].set_ylim(-1, 1)
        axes[1].set_ylim(-1, 1)
        error_threld = hparams.error_threld
        axes[2].set_ylim(-error_threld, error_threld)

        axes[0].yaxis.set_major_locator(FixedLocator([-1.0, -0.5,0.0, 0.5, 1.0]))
        axes[1].yaxis.set_major_locator(FixedLocator([-1.0, -0.5,0.0, 0.5, 1.0]))
        axes[2].yaxis.set_major_locator(FixedLocator([-error_threld ,0.0, error_threld]))

        axes[0].get_xaxis().set_visible(False)
        axes[1].get_xaxis().set_visible(False)
        axes[2].get_xaxis().set_visible(False)

        axes[0].plot(t.squeeze().detach().cpu().numpy(), a_gt.squeeze().detach().cpu().numpy())
        axes[1].plot(t.squeeze().detach().cpu().numpy(), a_pred.squeeze().detach().cpu().numpy())       
        axes[2].plot(t.squeeze().detach().cpu().numpy(), a_error.squeeze().detach().cpu().numpy())       
    
        self.logger.experiment.add_figure('val/gt_pred',
                                          fig,
                                          self.global_step)

        self.log('val/loss', mean_loss, prog_bar=True)
        self.log('val/snr', mean_snr, prog_bar=True)
        self.log('val/lsd', mean_lsd, prog_bar=True)

        if self.hparams.save_vis and  (self.current_epoch+1) % self.hparams.vis_every == 0:
            import librosa
            import soundfile as sf
            import os

            os.makedirs(os.path.join(self.logger.log_dir, "pred_wavs"), exist_ok=True)
            os.makedirs(os.path.join(self.logger.log_dir, "vis_figs"), exist_ok=True)

            audio_data = librosa.util.normalize(a_pred.squeeze().detach().cpu().numpy())
            filename = os.path.join(self.logger.log_dir, "pred_wavs", f"pred_epoch_{self.current_epoch}.wav")
            sf.write(filename, audio_data, self.rate)

            metrics_txt = []
            metrics_txt.append(f"epoch: {self.current_epoch}\n")
            metrics_txt.append(f"val/snr:  {mean_snr}\n")
            metrics_txt.append(f"val/lsd:  {mean_lsd}\n\n")

            with open(os.path.join(self.logger.log_dir, "metrics.txt"), "a") as file:
                file.writelines(metrics_txt)

            fig.savefig(os.path.join(self.logger.log_dir, "vis_figs", f"{self.current_epoch}.png"))

        self.validation_step_outputs.clear()  # free memory

if __name__ == '__main__':
    hparams = get_audio_opts()
    system = AudioCoordMLPSystem(hparams)
    run_main(system, hparams)