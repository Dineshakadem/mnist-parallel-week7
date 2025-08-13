# src/utils.py
import os
import random
import time
import torch
import numpy as np
from torchvision.utils import make_grid, save_image

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def time_epoch(func, *args, **kwargs):
    """Utility to time a function and return (result, elapsed_seconds)"""
    start = time.perf_counter()
    res = func(*args, **kwargs)
    sync_cuda()
    elapsed = time.perf_counter() - start
    return res, elapsed

def save_samples_grid(tensor_imgs, path, nrow=8):
    """
    tensor_imgs: (N, C, H, W), values in [-1,1] or [0,1]
    """
    ensure_dir(os.path.dirname(path))
    grid = make_grid(tensor_imgs, nrow=nrow, normalize=True, scale_each=True)
    save_image(grid, path)
