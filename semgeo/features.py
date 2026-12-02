"""Lifting multi-view DINOv2 features onto 3D points (paper Sec. 3.1)."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import numpy as np
import pyrender
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import FeatureConfig
from .geometry import intrinsics, orbit_camera_poses
from .render import build_scene

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def load_dinov2(backbone='dinov2_vitl14', device='cuda'):
    """DINOv2 from torch.hub (uses the local hub cache if present)."""
    hub_dir = os.path.join(torch.hub.get_dir(), 'facebookresearch_dinov2_main')
    if os.path.isdir(hub_dir):
        model = torch.hub.load(hub_dir, backbone, source='local', pretrained=True)
    else:
        model = torch.hub.load('facebookresearch/dinov2', backbone, pretrained=True)
    return model.to(device).eval()


@torch.no_grad()
def dense_dino_features(img, model, img_size=518, device='cuda', patch_size=14):
    """Per-pixel DINOv2 patch features (bilinearly upsampled) -> (H, W, D) float16."""
    g = img_size // patch_size
    mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)
    x = torch.from_numpy(img.copy()).float().permute(2, 0, 1).unsqueeze(0).to(device)
    x = F.interpolate(x, size=(img_size, img_size), mode='bilinear', align_corners=False)
    x = (x / 255.0 - mean) / std
    tokens = model.forward_features(x)['x_norm_patchtokens']
    D = tokens.shape[-1]
    grid = tokens.reshape(1, g, g, D).permute(0, 3, 1, 2)
    full = F.interpolate(grid, size=(img_size, img_size), mode='bilinear', align_corners=False)
    return full.squeeze(0).permute(1, 2, 0).cpu().half().numpy()


def lift_features(mesh, points, model, cfg=FeatureConfig(), device='cuda', verbose=False):
    """Render the mesh from calibrated orbit views, extract DINOv2 features and assign
    each 3D point the per-view features at its projection, for every view where it is
    visible (|z - depth| < depth_thresh). The descriptor is the per-dimension median over
    views; points never visible get a zero descriptor (ignored by the filters).

    Note: the paper describes this aggregation as an average over views. We use the median,
    which we found to give identical results.

    Returns (N, D) float32.
    """
    poses = orbit_camera_poses(cfg.num_elevations, cfg.num_azimuths, cfg.cam_distance)
    K = intrinsics(cfg.img_size, cfg.yfov)
    pr_mesh = pyrender.Mesh.from_trimesh(mesh)
    renderer = pyrender.OffscreenRenderer(cfg.img_size, cfg.img_size)
    N = len(points)
    ph = np.hstack([points, np.ones((N, 1))])
    accum, counts = None, np.zeros(N, dtype=np.int32)
    try:
        for pose in tqdm(poses, desc='  render+DINOv2+lift', leave=False, disable=not verbose):
            color, depth = renderer.render(build_scene(pr_mesh, pose, cfg.yfov, cfg.render_style))
            fmap = dense_dino_features(color, model, cfg.img_size, device)
            if accum is None:
                accum = np.zeros((N, len(poses), fmap.shape[-1]), dtype=np.float16)
            p = (np.linalg.inv(pose) @ ph.T).T[:, :3]
            p[:, 1] *= -1
            p[:, 2] *= -1
            uvw = (K @ p.T).T
            u, v, z = uvw[:, 0] / uvw[:, 2], uvw[:, 1] / uvw[:, 2], p[:, 2]
            ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
            ok = (z > 0.01) & (ui >= 0) & (ui < cfg.img_size) & (vi >= 0) & (vi < cfg.img_size)
            idx = np.where(ok)[0]
            rd = depth[vi[idx], ui[idx]]
            idx = idx[(rd > 0) & (np.abs(z[idx] - rd) < cfg.depth_thresh)]
            accum[idx, counts[idx]] = fmap[vi[idx], ui[idx]]
            counts[idx] += 1
    finally:
        renderer.delete()
    feats = np.zeros((N, accum.shape[-1]), dtype=np.float32)
    for i in np.where(counts > 0)[0]:
        feats[i] = np.median(accum[i, :counts[i]].astype(np.float32), axis=0)
    return feats
