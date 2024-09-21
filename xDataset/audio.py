import torch
from torch.utils.data import Dataset
import scipy.io.wavfile as wavfile
import numpy as np

class AudioDataset(Dataset):
    def __init__(self, wav_path: str = "data/audio/gt_bach.wav"):
        rate, data = wavfile.read(wav_path)
        
        amplitude = data.astype(np.float32)
        scale = np.max(np.abs(amplitude))
        amplitude = (amplitude / scale)
        
        # timepoints
        self.rate = rate
        tensors = tuple(1 * [torch.linspace(-1, 1, steps=len(data))])
        mgrid = torch.stack(torch.meshgrid(*tensors, indexing="ij"), dim=-1)
        self.timepoints = mgrid.reshape(-1, 1)
        self.amplitude = torch.Tensor(amplitude).view(-1, 1) # [N, 1]

    def __len__(self):
        return self.timepoints.shape[0]

    def __getitem__(self, idx: int):
        return {"t": self.timepoints[idx], "a": self.amplitude[idx]}