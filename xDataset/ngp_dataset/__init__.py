from xDataset.ngp_dataset.nerf import NeRFDataset
from xDataset.ngp_dataset.nsvf import NSVFDataset
from xDataset.ngp_dataset.colmap import ColmapDataset
from xDataset.ngp_dataset.nerfpp import NeRFPPDataset
from xDataset.ngp_dataset.rtmv import RTMVDataset


dataset_dict = {'nerf': NeRFDataset,
                'nsvf': NSVFDataset,
                'colmap': ColmapDataset,
                'nerfpp': NeRFPPDataset,
                'rtmv': RTMVDataset}