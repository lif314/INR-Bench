import os
import abc

# datasets
from torch.utils.data import DataLoader

# models
from xModel.INR import INR

# pytorch lightning
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import TQDMProgressBar, ModelSummary
from pytorch_lightning.loggers import TensorBoardLogger


def get_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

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
    
    @abc.abstractmethod
    def training_step(self, batch, batch_idx):
        pass

    @abc.abstractmethod
    def validation_step(self, batch, batch_idx):
        pass

    @abc.abstractmethod
    def on_validation_epoch_end(self):
        pass

def run_main(system, hparams):
    seed_everything(42, workers=True)

    pbar = TQDMProgressBar(refresh_rate=1)
    model_summary = ModelSummary(max_depth=-1)
    callbacks = [pbar, model_summary]

    logger = TensorBoardLogger(save_dir=os.path.join(hparams.save_dir, hparams.arch),
                               name=hparams.act,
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