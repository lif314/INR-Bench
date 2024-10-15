import torch
import numpy as np


def get_I_and_U(preds, gt, thres=None):
    if thres is not None:
        preds[preds < thres] = 0.0
        preds[preds >= thres] = 1.0
        
    if type(preds) == np.ndarray:
        intersection = np.logical_and(preds, gt).sum()
        union =  np.logical_or(preds, gt).sum()
    else:
        intersection =  torch.logical_and(preds.cuda(), gt.cuda()).sum()
        union = torch.logical_or(preds.cuda(), gt.cuda()).sum()
        
    return intersection, union

@torch.no_grad()
def get_IoU(preds, gt, thres=None):
    intersection, union = get_I_and_U(preds, gt, thres)
    return intersection / union
