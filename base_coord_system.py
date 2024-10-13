import os
import abc

# datasets
from torch.utils.data import DataLoader

# models
from xModel.INR import INR

# pytorch lightning
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import TQDMProgressBar
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

import torch
# from torch._C import dtype
# from typing import Dict

# DTYPE_BIT_SIZE: Dict[dtype, int] = {
#     torch.float32: 32,
#     torch.float: 32,
#     torch.float64: 64,
#     torch.double: 64,
#     torch.float16: 16,
#     torch.half: 16,
#     torch.bfloat16: 16,
#     torch.complex32: 32,
#     torch.complex64: 64,
#     torch.complex128: 128,
#     torch.cdouble: 128,
#     torch.uint8: 8,
#     torch.int8: 8,
#     torch.int16: 16,
#     torch.short: 16,
#     torch.int32: 32,
#     torch.int: 32,
#     torch.int64: 64,
#     torch.long: 64,
#     torch.bool: 1
# }

# def model_size_in_bits(model):
#     """Calculate total number of bits to store `model` parameters and buffers."""
#     return sum(sum(t.nelement() * DTYPE_BIT_SIZE[t.dtype] for t in tensors)
#                for tensors in (model.parameters(), model.buffers()))

class BaseCoordSystem(LightningModule, abc.ABC):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        
        self.training_step_outputs = []
        self.validation_step_outputs = []
        
        self.dataset = None

        self.model = INR(hparams)

        print("Model: ", self.model)
        # Calculate model size. Divide by 8000 to go from bits to kB
        # model_size = model_size_in_bits(self.model) / 8000.
        # print(f'Model size: {model_size:.1f} KB')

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