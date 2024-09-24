from torch.utils.data import Dataset
from typing import Tuple
import torch
import numpy as np
from PIL import Image

# This is for inpainting
# From https://github.com/dalmia/siren
def build_train_data(img_ground_truth, sampled_pc):
    H, W, C = img_ground_truth.shape

    img_mask_x = torch.from_numpy(
        np.random.randint(0, H, sampled_pc))
    img_mask_y = torch.from_numpy(
        np.random.randint(0, W, sampled_pc))

    img_train = img_ground_truth[img_mask_x, img_mask_y]

    img_mask_x = img_mask_x.float() / H
    img_mask_y = img_mask_y.float() / W

    img_mask = torch.stack([img_mask_x, img_mask_y], dim=-1)

    return img_mask, img_train

# This is for inpainting
# From https://github.com/dalmia/siren
def build_eval_data(img_ground_truth):
    H, W, C = img_ground_truth.shape

    img_mask_x = np.arange(0, H)
    img_mask_y = np.arange(0, W)

    img_mask_x, img_mask_y = np.meshgrid(img_mask_x, img_mask_y, indexing='ij')
    img_mask_x = torch.from_numpy(img_mask_x)
    img_mask_y = torch.from_numpy(img_mask_y)

    img_mask_x = img_mask_x.float() / H
    img_mask_y = img_mask_y.float() / W

    img_mask = torch.stack([img_mask_x, img_mask_y], dim=-1)
    img_mask = img_mask.reshape(-1, 2)
    img_eval = img_ground_truth.reshape(-1, 3)

    return img_mask, img_eval

class InpaintingDataset(Dataset):
    def __init__(self, image_path: str,
                 img_wh: Tuple[int, int],
                 split: str = "train",
                 sampling_ratio: float = 0.2):
        im = np.array(Image.open(image_path))
        im = torch.from_numpy(im).float() / 255.0

        H, W, C = im.shape
        pixel_count = H * W

        sampled_pixel_count = int(pixel_count * sampling_ratio)

        if split == "train":
            self.img_mask, self.img = build_train_data(im, sampled_pixel_count) # [N, 2], [N. 3]
        elif split == "val":
            self.img_mask, self.img = build_eval_data(im) # [N, 2], [N. 3]

    def __len__(self):
        return len(self.img_mask)

    def __getitem__(self, idx: int):
        return {"uv": self.img_mask[idx], "rgb": self.img[idx]}