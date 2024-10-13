
import torch
from torch.utils.data import Dataset
from einops import rearrange
from PIL import Image
import skimage
import scipy
from torchvision.transforms import Resize, Compose, ToTensor, Normalize
from xDataset.common import get_mgrid

class PoissonDataset(Dataset):
    def __init__(self, img_path = "data/possion_reconstruction/01.png", type='grad', sidelength: int = 512, split: str = "train"):
        self.type = type
        # img_org = Image.fromarray(skimage.data.camera())

        # Load a PNG image
        img_org = Image.open(img_path).convert('L')  # Convert to grayscale if needed

        transform = Compose([
            Resize(sidelength),
            ToTensor(),
            Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))
        ])
        img_org = transform(img_org) # [1, H, W]
        # self.uv = create_meshgrid(*img_org.shape[1:3], True)[0].reshape(-1, 2) # [512*512, 2]
        self.uv = get_mgrid(sidelength, dim=2)
        self.img = rearrange(img_org, 'c h w -> (h w) c')
        if type == 'grad':
            img = 1e1*img_org
        elif type == 'laplace':
            img = 1e4*img_org
        elif type == 'img':
            img = img_org
        gradx = scipy.ndimage.sobel(img.numpy(), axis=1).squeeze(0)[..., None]
        grady = scipy.ndimage.sobel(img.numpy(), axis=2).squeeze(0)[..., None]
        self.gradient = torch.cat((torch.from_numpy(gradx).reshape(-1, 1),
                                torch.from_numpy(grady).reshape(-1, 1)),
                                dim=-1)
        laplace = scipy.ndimage.laplace(img.numpy()).squeeze(0)[..., None]
        self.laplace = torch.from_numpy(laplace).view(-1, 1)

    def __len__(self):
        return len(self.uv)

    def __getitem__(self, idx: int):
        return {"uv": self.uv[idx], 'img': self.img[idx], "gradient": self.gradient[idx], "laplace": self.laplace[idx]}