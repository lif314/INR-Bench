import torch
from torch.utils.data import Dataset
import imageio
import numpy as np
from kornia import create_meshgrid
from einops import rearrange
import cv2
from typing import Tuple

from PIL import Image
import skimage
import scipy
from scipy import ndimage
from torchvision.transforms import Resize, Compose, ToTensor, Normalize

# For audio
import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt

from utils.data_utils import get_mgrid, normalize, measure, get_coords, radon
import ipdb

class RGBImageDataset(Dataset):
    def __init__(self, image_path: str, img_wh: Tuple[int, int], split: str):
        image = imageio.imread(image_path)[..., :3]/255.
        image = cv2.resize(image, img_wh)
        # image = np.load('images/data_2d_text.npz')['test_data'][6]/255.

        self.uv = create_meshgrid(*image.shape[:2], True)[0]
        self.rgb = torch.FloatTensor(image)

        # if split == 'train':
        #     self.uv = self.uv #[::2, ::2]
        #     self.rgb = self.rgb #[::2, ::2]
        # elif split == 'val':
        #     self.uv = self.uv #[1::2, 1::2]
        #     self.rgb = self.rgb #[1::2, 1::2]

        self.uv = rearrange(self.uv, 'h w c -> (h w) c')
        self.rgb = rearrange(self.rgb, 'h w c -> (h w) c')
    def __len__(self):
        return len(self.uv)

    def __getitem__(self, idx: int):
        return {"uv": self.uv[idx], "rgb": self.rgb[idx]}

class NoiseImageDataset(Dataset):
    def __init__(self, image_path: str, img_wh: Tuple[int, int]):
        im = normalize(plt.imread(image_path).astype(np.float32), True)
        im = cv2.resize(im, None, fx=1/4, fy=1/4, interpolation=cv2.INTER_AREA)
        H, W, _ = im.shape

        # Create a noisy image using realistic sensor measurement
        tau = 4e1 # Photon noise
        noise_snr = 2 # Readout noise

        im_noisy = measure(im, noise_snr, tau)
        im_noisy_gt = normalize(im_noisy, True)[None, ...].astype(np.float32)

        self.coords = get_coords(H, W, dim=2) # [N, 2]

        image = imageio.imread(image_path)[..., :3]/255.
        image = cv2.resize(image, img_wh)
        # Convert input image to a tensor and reshape
        self.gt = torch.tensor(im).reshape(H * W, 3) # [N, 3]
        self.gt_noisy = torch.tensor(im_noisy).reshape(H*W, 3) # [N, 2]
        
    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx: int):
        return {"uv": self.coords[idx], "gt_noise": self.gt_noisy[idx], "gt_rgb": self.gt[idx]}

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

# Full Image Needed
class CTImageDataset(Dataset):
    def __init__(self, image_path: str, proj: int = 150):
        thetas = torch.tensor(np.linspace(0, 180, proj, dtype=np.float32))
        
        im = normalize(plt.imread(image_path).astype(np.float32), True)[..., 0]
        H, W = im.shape
        # Generate coordinate grid
        self.coords = get_coords(H, W, dim=2) # [65536, 2]

        gt = torch.tensor(im)[None,  None, ...]
        sinogram = radon(gt, thetas)
        self.sinogram_gt = torch.tensor(sinogram) # # [150, 256]
        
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


class SDFDataset(Dataset):
    def __init__(self, input_path: str, res: int = 512):
        # Loading .npy file from the pre-processing code
        data = np.load(input_path, allow_pickle=True)[()]

        ### Loading input im with the shape of [res, res, res]
        scale = 1.0
        im = np.unpackbits(data['im']).reshape(res, res, res)[..., None].astype(np.float32)[...,0]
        im = ndimage.zoom(im/im.max(), [scale, scale, scale], order=0)

        hidx, widx, tidx = np.where(im > 0.99)
        im = im[hidx.min():hidx.max(),
                widx.min():widx.max(),
                tidx.min():tidx.max()]

        H, W, T = im.shape


        ### Loading gt_im with the shape of [128, 128, 128] to input into the task-specific model
        gt_im = np.unpackbits(data['gt_im']).reshape(128, 128, 128)[..., None].astype(np.float32)[...,0]
        gt_im = ndimage.zoom(gt_im/gt_im.max(), [1.0, 1.0, 1.0], order=0)
        hidx, widx, tidx = np.where(gt_im > 0.99)
        gt_im = gt_im[hidx.min():hidx.max(),
                        widx.min():widx.max(),
                        tidx.min():tidx.max()]
        gt_im = gt_im[None, None, ...]
        gt_im = np.repeat(gt_im, 3, axis=1)
        gt_im = torch.from_numpy(gt_im)


        ### loading the initial pose of mesh 
        self.mesh_whl = data['mesh_whl']

        # Generate coordinate grid
        self.coords = get_coords(H, W, T, dim=3) # [None, ...] # [124251499, 3]
        # Convert input image to a tensor and reshape
        self.gt = torch.tensor(im).reshape(H * W * T, 1) # [None, ...] # [124251499, 1]

        self.H, self.W, self.T = H, W, T

        # print("xyz: ", self.coords.shape)
        # print("gt: ", self.gt.shape)
        # print("max_points: ", H*W*T)
        
    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx: int):
        return {"xyz": self.coords[idx], "gt": self.gt[idx]}


class SIREN_SDFDataset(Dataset):
    def __init__(self, input_path: str, res: int = 512):
        # Loading .npy file from the pre-processing code
        data = np.load(input_path, allow_pickle=True)[()]

        ### Loading input im with the shape of [res, res, res]
        scale = 1.0
        im = np.unpackbits(data['im']).reshape(res, res, res)[..., None].astype(np.float32)[...,0]
        im = ndimage.zoom(im/im.max(), [scale, scale, scale], order=0)

        hidx, widx, tidx = np.where(im > 0.99)
        im = im[hidx.min():hidx.max(),
                widx.min():widx.max(),
                tidx.min():tidx.max()]

        H, W, T = im.shape


        ### Loading gt_im with the shape of [128, 128, 128] to input into the task-specific model
        gt_im = np.unpackbits(data['gt_im']).reshape(128, 128, 128)[..., None].astype(np.float32)[...,0]
        gt_im = ndimage.zoom(gt_im/gt_im.max(), [1.0, 1.0, 1.0], order=0)
        hidx, widx, tidx = np.where(gt_im > 0.99)
        gt_im = gt_im[hidx.min():hidx.max(),
                        widx.min():widx.max(),
                        tidx.min():tidx.max()]
        gt_im = gt_im[None, None, ...]
        gt_im = np.repeat(gt_im, 3, axis=1)
        gt_im = torch.from_numpy(gt_im)


        ### loading the initial pose of mesh 
        self.mesh_whl = data['mesh_whl']

        # Generate coordinate grid
        self.coords = get_coords(H, W, T, dim=3) # [None, ...] # [124251499, 3]
        # Convert input image to a tensor and reshape
        self.gt = torch.tensor(im).reshape(H * W * T, 1) # [None, ...] # [124251499, 1]

        self.H, self.W, self.T = H, W, T

        # print("xyz: ", self.coords.shape)
        # print("gt: ", self.gt.shape)
        # print("max_points: ", H*W*T)
        
    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx: int):
        return {"xyz": self.coords[idx], "gt": self.gt[idx]}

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

def get_mgrid(sidelen, dim=2):
    '''Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.'''
    if isinstance(sidelen, int):
        sidelen = dim * (sidelen,)

    if dim == 2:
        pixel_coords = np.stack(np.mgrid[:sidelen[0], :sidelen[1]], axis=-1)[None, ...].astype(np.float32)
        pixel_coords[0, :, :, 0] = pixel_coords[0, :, :, 0] / (sidelen[0] - 1)
        pixel_coords[0, :, :, 1] = pixel_coords[0, :, :, 1] / (sidelen[1] - 1)
    elif dim == 3:
        pixel_coords = np.stack(np.mgrid[:sidelen[0], :sidelen[1], :sidelen[2]], axis=-1)[None, ...].astype(np.float32)
        pixel_coords[..., 0] = pixel_coords[..., 0] / max(sidelen[0] - 1, 1)
        pixel_coords[..., 1] = pixel_coords[..., 1] / (sidelen[1] - 1)
        pixel_coords[..., 2] = pixel_coords[..., 2] / (sidelen[2] - 1)
    else:
        raise NotImplementedError('Not implemented for dim=%d' % dim)
    pixel_coords -= 0.5
    pixel_coords *= 2.
    pixel_coords = torch.Tensor(pixel_coords).view(-1, dim)
    return pixel_coords

class PossionDataset(Dataset):
    def __init__(self, type='grad', sidelength: int = 512, split: str = "train"):
        self.type = type
        img_org = Image.fromarray(skimage.data.camera())
        transform = Compose([
            Resize(sidelength),
            ToTensor(),
            Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))
        ])
        img_org = transform(img_org) # [1, H, W]
        # self.uv = create_meshgrid(*img_org.shape[1:3], True)[0].reshape(-1, 2) # [512*512, 2]
        self.uv = get_mgrid(sidelength)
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

class HelmholtzDataset(Dataset):
    def __init__(self, sidelength=230, velocity='uniform', source_coords=[0., 0.]):
        super().__init__()
        torch.manual_seed(0)

        self.sidelength = sidelength
        self.mgrid = get_mgrid(self.sidelength).detach()
        self.velocity = velocity
        self.wavenumber = 20.

        self.N_src_samples = 100
        self.sigma = 1e-4
        self.source = torch.Tensor([1.0, 1.0]).view(-1, 2)
        self.source_coords = torch.tensor(source_coords).view(-1, 2)

        # For reference: this derives the closed-form solution for the inhomogenous Helmholtz equation.
        ipdb.set_trace()
        square_meshgrid = lin2img(self.mgrid[None, ...]).numpy()
        x = square_meshgrid[0, 0, ...]
        y = square_meshgrid[0, 1, ...]

        # Specify the source.
        source_np = self.source.numpy()
        hx = hy = 2 / self.sidelength
        field = np.zeros((sidelength, sidelength)).astype(np.complex64)
        for i in range(source_np.shape[0]):
            x0 = self.source_coords[i, 0].numpy()
            y0 = self.source_coords[i, 1].numpy()
            s = source_np[i, 0] + 1j * source_np[i, 1]

            hankel = scipy.special.hankel2(0, self.wavenumber * np.sqrt((x - x0) ** 2 + (y - y0) ** 2) + 1e-6)
            field += 0.25j * hankel * s * hx * hy

        field_r = torch.from_numpy(np.real(field).reshape(-1, 1))
        field_i = torch.from_numpy(np.imag(field).reshape(-1, 1))
        self.field = torch.cat((field_r, field_i), dim=1)

    def __len__(self):
        return 1

    def get_squared_slowness(self, coords):
        if self.velocity == 'square':
            squared_slowness = torch.zeros_like(coords)
            perturbation = 2.
            mask = (torch.abs(coords[..., 0]) < 0.3) & (torch.abs(coords[..., 1]) < 0.3)
            squared_slowness[..., 0] = torch.where(mask, 1. / perturbation ** 2 * torch.ones_like(mask.float()),
                                                   torch.ones_like(mask.float()))
        elif self.velocity == 'circle':
            squared_slowness = torch.zeros_like(coords)
            perturbation = 2.
            mask = (torch.sqrt(coords[..., 0] ** 2 + coords[..., 1] ** 2) < 0.1)
            squared_slowness[..., 0] = torch.where(mask, 1. / perturbation ** 2 * torch.ones_like(mask.float()),
                                                   torch.ones_like(mask.float()))

        else:
            squared_slowness = torch.ones_like(coords)
            squared_slowness[..., 1] = 0.

        return squared_slowness

    def __getitem__(self, idx):
        # indicate where border values are
        coords = torch.zeros(self.sidelength ** 2, 2).uniform_(-1., 1.)
        source_coords_r = 5e2 * self.sigma * torch.rand(self.N_src_samples, 1).sqrt()
        source_coords_theta = 2 * np.pi * torch.rand(self.N_src_samples, 1)
        source_coords_x = source_coords_r * torch.cos(source_coords_theta) + self.source_coords[0, 0]
        source_coords_y = source_coords_r * torch.sin(source_coords_theta) + self.source_coords[0, 1]
        source_coords = torch.cat((source_coords_x, source_coords_y), dim=1)

        # Always include coordinates where source is nonzero
        coords[-self.N_src_samples:, :] = source_coords

        # We use the value "zero" to encode "no boundary constraint at this coordinate"
        boundary_values = self.source * gaussian(coords, mu=self.source_coords, sigma=self.sigma)[:, None]
        boundary_values[boundary_values < 1e-5] = 0.

        # specify squared slowness
        squared_slowness = self.get_squared_slowness(coords)
        squared_slowness_grid = self.get_squared_slowness(self.mgrid)[:, 0, None]

        return {'uv': coords}, {'source_boundary_values': boundary_values, 'gt': self.field,
                                    'squared_slowness': squared_slowness,
                                    'squared_slowness_grid': squared_slowness_grid,
                                    'wavenumber': self.wavenumber}
def gaussian(x, mu=[0, 0], sigma=1e-4, d=2):
    x = x.numpy()
    if isinstance(mu, torch.Tensor):
        mu = mu.numpy()

    q = -0.5 * ((x - mu) ** 2).sum(1)
    return torch.from_numpy(1 / np.sqrt(sigma ** d * (2 * np.pi) ** d) * np.exp(q / sigma)).float()

class WaveDatase(Dataset):
    def __init__(self, sidelength=340, velocity='uniform', source_coords=[0., 0., 0.], pretrain=False):
        super().__init__()
        torch.manual_seed(0)

        self.pretrain = pretrain
        self.sidelength = sidelength
        self.mgrid = get_mgrid(self.sidelength).detach()
        self.velocity = velocity

        self.N_src_samples = 1000
        self.sigma = 5e-4
        self.source_coords = torch.tensor(source_coords).view(-1, 3)

        self.counter = 0
        self.full_count = 100e3

    def __len__(self):
        return 1

    def get_squared_slowness(self, coords):
        if self.velocity == 'square':
            squared_slowness = torch.zeros_like(coords[:, 0])
            perturbation = 2.
            mask = (torch.abs(coords[..., 0]) < 0.3) & (torch.abs(coords[..., 1]) < 0.3)
            squared_slowness[..., 0] = torch.where(mask, 1. / perturbation ** 2 * torch.ones_like(mask.float()),
                                                   torch.ones_like(mask.float()))
        elif self.velocity == 'circle':
            squared_slowness = torch.zeros_like(coords[:, 0])
            perturbation = 2.
            mask = (torch.sqrt(coords[..., 0] ** 2 + coords[..., 1] ** 2) < 0.1)
            squared_slowness[..., 0] = torch.where(mask, 1. / perturbation ** 2 * torch.ones_like(mask.float()),
                                                   torch.ones_like(mask.float()))
        else:
            squared_slowness = torch.ones_like(coords[:, 0])
        return squared_slowness

    def __getitem__(self, idx):
        start_time = self.source_coords[0, 0]  # time to apply  initial conditions

        r = 5e2 * self.sigma * torch.rand(self.N_src_samples, 1).sqrt()
        phi = 2 * np.pi * torch.rand(self.N_src_samples, 1)

        # circular sampling
        source_coords_x = r * torch.cos(phi) + self.source_coords[0, 1]
        source_coords_y = r * torch.sin(phi) + self.source_coords[0, 2]
        source_coords = torch.cat((source_coords_x, source_coords_y), dim=1)

        # uniformly sample domain and include coordinates where source is non-zero 
        coords = torch.zeros(self.sidelength ** 2, 2).uniform_(-1, 1)

        if self.pretrain:
            # only sample in time around the initial condition
            time = torch.zeros(self.sidelength ** 2, 1).uniform_(start_time - 0.001, start_time + 0.001)
            coords = torch.cat((time, coords), dim=1)
            # make sure we spatially sample the source
            coords[-self.N_src_samples:, 1:] = source_coords
        else:
            # slowly grow time values from start time
            # this currently assumes start_time = 0 and max time value is 0.75. 
            time = torch.zeros(self.sidelength ** 2, 1).uniform_(0, 0.4 * (self.counter / self.full_count))
            coords = torch.cat((time, coords), dim=1)

            # make sure we always have training samples at the initial condition
            coords[-self.N_src_samples:, 1:] = source_coords
            coords[-2 * self.N_src_samples:, 0] = start_time

            # set up source
        normalize = 50 * gaussian(torch.zeros(1, 2), mu=torch.zeros(1, 2), sigma=self.sigma, d=2)
        boundary_values = gaussian(coords[:, 1:], mu=self.source_coords[:, 1:], sigma=self.sigma, d=2)[:, None]
        boundary_values /= normalize

        if self.pretrain:
            dirichlet_mask = torch.ones(coords.shape[0], 1) > 0
        else:
            # only enforce initial conditions around start_time
            boundary_values = torch.where((coords[:, 0, None] == start_time), boundary_values, torch.Tensor([0]))
            dirichlet_mask = (coords[:, 0, None] == start_time)

        boundary_values[boundary_values < 1e-5] = 0.

        # specify squared slowness
        squared_slowness = self.get_squared_slowness(coords)[:, None]
        squared_slowness_grid = self.get_squared_slowness(self.mgrid)[:, None]

        self.counter += 1

        if self.pretrain and self.counter == 2000:
            self.pretrain = False
            self.counter = 0

        return {'uv': coords}, {'source_boundary_values': boundary_values, 'dirichlet_mask': dirichlet_mask,
                                    'squared_slowness': squared_slowness, 'squared_slowness_grid': squared_slowness_grid}
        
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


class PointCloudDataset(Dataset):
    def __init__(self, pts_path, on_surface_points, keep_aspect_ratio=True, split="train"):
        super().__init__()

        print("Loading point cloud")
        point_cloud = np.genfromtxt(pts_path)
        print("Finished loading point cloud")

        coords = point_cloud[:, :3]
        self.normals = point_cloud[:, 3:]

        # Reshape point cloud such that it lies in bounding box of (-1, 1) (distorts geometry, but makes for high
        # sample efficiency)
        coords -= np.mean(coords, axis=0, keepdims=True)
        if keep_aspect_ratio:
            coord_max = np.amax(coords)
            coord_min = np.amin(coords)
        else:
            coord_max = np.amax(coords, axis=0, keepdims=True)
            coord_min = np.amin(coords, axis=0, keepdims=True)

        self.coords = (coords - coord_min) / (coord_max - coord_min)
        self.coords -= 0.5
        self.coords *= 2.


        # if split == 'train':
        #     self.uv = self.uv[::2, ::2]
        #     self.rgb = self.rgb[::2, ::2]
        # elif split == 'val':
        #     self.uv = self.uv[1::2, 1::2]
        #     self.rgb = self.rgb[1::2, 1::2]
        if split == 'val':
            self.coords = self.coords[::2]

        self.on_surface_points = on_surface_points

    def __len__(self):
        return self.coords.shape[0] // self.on_surface_points

    def __getitem__(self, idx):
        point_cloud_size = self.coords.shape[0]

        off_surface_samples = self.on_surface_points  # **2
        total_samples = self.on_surface_points + off_surface_samples

        # Random coords
        rand_idcs = np.random.choice(point_cloud_size, size=self.on_surface_points)

        on_surface_coords = self.coords[rand_idcs, :]
        on_surface_normals = self.normals[rand_idcs, :]

        off_surface_coords = np.random.uniform(-1, 1, size=(off_surface_samples, 3))
        off_surface_normals = np.ones((off_surface_samples, 3)) * -1

        sdf = np.zeros((total_samples, 1))  # on-surface = 0
        sdf[self.on_surface_points:, :] = -1  # off-surface = -1

        coords = np.concatenate((on_surface_coords, off_surface_coords), axis=0)
        normals = np.concatenate((on_surface_normals, off_surface_normals), axis=0)

        return {'coords': torch.from_numpy(coords).float(), 
                'sdf': torch.from_numpy(sdf).float(),
                'normals': torch.from_numpy(normals).float()}
