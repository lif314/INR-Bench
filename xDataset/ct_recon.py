from torch.utils.data import Dataset
import torch
from xDataset.common import normalize, get_coords
import numpy as np
import matplotlib.pyplot as plt
import kornia

# for CT Recon
def radon(imten, angles, is_3d=False):
    '''
        Compute forward radon operation
        
        Inputs:
            imten: (1, nimg, H, W) image tensor
            angles: (nangles) angles tensor -- should be on same device as 
                imten
        Outputs:
            sinogram: (nimg, nangles, W) sinogram
    '''
    nangles = len(angles)
    imten_rep = torch.repeat_interleave(imten, nangles, 0)
    
    imten_rot = kornia.geometry.rotate(imten_rep, angles)
    
    if is_3d:
        sinogram = imten_rot.sum(2).squeeze().permute(1, 0, 2)
    else:
        sinogram = imten_rot.sum(2).squeeze()
        
    return sinogram

# Full Image Needed
class CTImageDataset(Dataset):
    def __init__(self, image_path: str, proj: int = 150):
        thetas = torch.tensor(np.linspace(0, 180, proj, dtype=np.float32))
        
        im = normalize(plt.imread(image_path).astype(np.float32), True)[..., 0]
        # im = normalize(plt.imread(image_path).astype(np.float32), True)
        # im = cv2.resize(im, None, fx=1/4, fy=1/4, interpolation=cv2.INTER_AREA)
        # H, W, _ = im.shape

        H, W = im.shape
        # Generate coordinate grid
        self.coords = get_coords(H, W, dim=2) # [65536, 2]

        gt = torch.tensor(im)[None,  None, ...]
        self.sinogram_gt = radon(gt, thetas)
        # self.sinogram_gt = torch.tensor(sinogram) # # [150, 256]
        
        self.thetas = thetas.cuda()  # [250]
        self.gt_image = gt.squeeze(0) # [1, 1, 256, 256]

        # print("gt:", self.gt_image.shape)
        # print("sinogram_gt:", self.sinogram_gt.shape)
        # print("coords:", self.coords.shape)
        # print("thetas:", thetas.shape)
        
    def __len__(self):
        return 1
    
    def __getitem__(self, idx: int):
        return {"uv": self.coords, "gt_sinogram": self.sinogram_gt,
                "gt_image": self.gt_image}