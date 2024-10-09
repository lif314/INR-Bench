from torch.utils.data import Dataset
from typing import Tuple
import cv2
import imageio
import torch
from xDataset.common import normalize, measure, get_coords
import numpy as np
import matplotlib.pyplot as plt

class DenoiseImageDataset(Dataset):
    def __init__(self, image_path: str, photon_tau = 4e1, noise_snr = 2):
        im = normalize(plt.imread(image_path).astype(np.float32), True)
        im = cv2.resize(im, None, fx=1/4, fy=1/4, interpolation=cv2.INTER_AREA)
        H, W, _ = im.shape

        self.img_wh = [W, H]

        # Create a noisy image using realistic sensor measurement
        # tau = photon_tau # Photon noise
        # noise_snr = noise_snr # Readout noise

        im_noisy = measure(im, noise_snr, photon_tau)
        # im_noisy_gt = normalize(im_noisy, True)[None, ...].astype(np.float32)

        self.coords = get_coords(H, W, dim=2) # [N, 2]

        # image = imageio.imread(image_path)[..., :3]/255.
        # image = cv2.resize(image, img_wh)
        # Convert input image to a tensor and reshape
        self.gt = torch.tensor(im).reshape(H * W, 3) # [N, 3]
        self.gt_noisy = torch.tensor(im_noisy).reshape(H*W, 3) # [N, 2]
        
    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx: int):
        return {"uv": self.coords[idx], "gt_noise": self.gt_noisy[idx], "gt_rgb": self.gt[idx]}
