from torch.utils.data import Dataset
import torch
from xDataset.common import get_coords
import numpy as np
from scipy import ndimage

import mcubes
import trimesh

def march_and_save(occupancy, mesh_whl, mcubes_thres, savename, smoothen=False):
    '''
        Convert volumetric occupancy cube to a 3D mesh
        
        Inputs:
            occupancy: (H, W, T) occupancy volume with values going from 0 to 1
            mcubes_thres: Threshold for marching cubes algorithm
            savename: DAE file name to save
            smoothen: If True, the mesh is binarized, smoothened, and then the
                marching cubes is applied
        Outputs:
            None
    '''
    if smoothen:
        occupancy = occupancy.copy()
        occupancy[occupancy < mcubes_thres] = 0.0
        occupancy[occupancy >= mcubes_thres] = 1.0
        
        occupancy = mcubes.smooth(occupancy, method='gaussian', sigma=1)
        mcubes_thres = 0
        
    vertices, faces = mcubes.marching_cubes(occupancy, mcubes_thres)
    
    vertices -= occupancy.shape[0]/2
    vertices /= occupancy.shape[0]/2
    vertices = vertices[:, [1, 0, 2]] # switch axes
    vertices *= mesh_whl
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

    mesh.export(savename)
    # mcubes.export_mesh(vertices.copy(), faces.copy(), savename) # save .dae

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