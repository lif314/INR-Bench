from torch.utils.data import Dataset
import cv2
import torch
from xDataset.common import normalize, get_coords
import numpy as np
import matplotlib.pyplot as plt


class SRImageDataset(Dataset):
    def __init__(self, image_path: str, split: str = 'train', upscale_factor: int = 4):
        im_hr = normalize(plt.imread(image_path).astype(np.float32), True)
        im_lr = cv2.resize(im_hr, None, fx=1/upscale_factor, fy=1/upscale_factor, interpolation=cv2.INTER_AREA)
        H_hr, W_hr, _ = im_hr.shape
        H_lr, W_lr, _ = im_lr.shape

        if split == "train": # lr
            # Generate coordinate grid
            self.coords = get_coords(H_lr, W_lr, dim=2) # [N, 2]
            self.gt = torch.tensor(im_lr).reshape(H_lr * W_lr, 3) # [N, 3]
            self.lr_hw = [H_lr, W_lr]
        elif split == "val": # hr
            self.coords = get_coords(H_hr, W_hr, dim=2) # [N, 2]
            # Convert input image to a tensor and reshape
            self.gt = torch.tensor(im_hr).reshape(H_hr * W_hr, 3) # [N, 3]
            self.hr_hw = [H_hr, W_hr]
        
    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx: int):
        return {"uv": self.coords[idx], "rgb": self.gt[idx]}