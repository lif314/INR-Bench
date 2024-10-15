import os
import abc
import torch

# datasets
from torch.utils.data import DataLoader

# models
from xModel.INR import INR

# pytorch lightning
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import TQDMProgressBar
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

class BaseCoordSystem(LightningModule, abc.ABC):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        
        self.training_step_outputs = []
        self.validation_step_outputs = []
        
        self.dataset = None

        self.model = INR(hparams)

        print("Model: ", self.model)

    def forward(self, x):
        return self.model(x)

    @abc.abstractmethod
    def setup(self, stage=None):
        pass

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
        if self.hparams.opt == "adam":
            from torch.optim import Adam
            from torch.optim.lr_scheduler import CosineAnnealingLR

            self.opt = Adam(self.model.parameters(), lr=self.hparams.lr)
            scheduler = CosineAnnealingLR(self.opt, self.hparams.num_epochs, self.hparams.lr/1e2)

            return [self.opt] , [scheduler]
        
        elif self.hparams.opt == "schedulefree":
            import schedulefree

            self.opt = schedulefree.AdamWScheduleFree(self.model.parameters(), lr=self.hparams.lr)
            return [self.opt]
        
        elif self.hparams.opt == "lbfgs":
            from torch.optim import LBFGS
            self.opt = LBFGS(params=self.model.parameters(), lr=self.hparams.lr, 
                                    max_iter=5000, max_eval=5000,
                                    history_size=50, line_search_fn='strong_wolfe')
            return [self.opt]
    
    @abc.abstractmethod
    def training_step(self, batch, batch_idx):
        pass

    @abc.abstractmethod
    def validation_step(self, batch, batch_idx):
        pass

    @abc.abstractmethod
    def on_validation_epoch_end(self):
        pass

    def compute_ntk(self, X):
        """Compute the Neural Tangent Kernel (NTK).
        x: [B, N]
        """
        X.requires_grad = True
        jacobian = torch.autograd.functional.jacobian(lambda x: self.model(x), X) # [B, out_dim, in_dim]
        ntk = jacobian.permute(0, 2, 1) @ jacobian # [B, out_dim, out_dim]
        
        return ntk.mean(dim=0) # [out_dim, out_dim]
    
    def compute_ntk_eigenvalues(self, ntk):
        if ntk.is_cuda:
            eigenvalues, _ = torch.linalg.eigvalsh(ntk)
        else:
            from scipy.linalg import eigh
            eigenvalues = eigh(ntk.cpu().numpy())[0]
        
        return eigenvalues

def run_main(system, hparams):
    seed_everything(42, workers=True)

    torch.set_float32_matmul_precision('high')

    pbar = TQDMProgressBar(refresh_rate=1)
    early_stopping_callback = EarlyStopping(
        monitor='val/loss',
        patience=3,
        verbose=True,
        mode='min'
    )
    callbacks = [pbar]

    logger = TensorBoardLogger(save_dir=os.path.join(hparams.save_dir, hparams.arch),
                               name=hparams.act if hparams.exp_name == 'None' else hparams.exp_name,
                               default_hp_metric=False)

    trainer = Trainer(max_epochs=hparams.num_epochs,
                      callbacks=callbacks,
                      logger=logger,
                      enable_model_summary=True,
                      accelerator='auto',
                    #   precision='16-true',
                      devices=1,
                      num_sanity_val_steps=0,
                      log_every_n_steps=1,
                      check_val_every_n_epoch=hparams.check_val_every_n_epoch,
                      benchmark=True)

    trainer.fit(system)