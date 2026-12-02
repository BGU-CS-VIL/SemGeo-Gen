"""Mesh loading / normalisation, point sampling and camera utilities."""
import os
import random

import numpy as np
import torch
import trimesh
from PIL import Image


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


# --------------------------------------------------------------------------- meshes
def normalization_params(vertices, mode):
    """Centre = vertex mean. Scale: 'sphere' -> max vertex norm (unit sphere),
    'cube' -> max absolute coordinate (unit cube)."""
    centroid = vertices.mean(axis=0)
    centered = vertices - centroid
    if mode == 'sphere':
        scale = float(np.max(np.linalg.norm(centered, axis=1)))
    elif mode == 'cube':
        scale = float(np.abs(centered).max())
    else:
        raise ValueError(f'unknown normalisation mode {mode!r}')
    return centroid, (scale if scale > 0 else 1.0)


def load_mesh(path, normalize='sphere', max_texture_size=4096):
    """Load a mesh (GLB/OBJ/PLY ...) honouring scene-graph transforms, and normalise it.

    Returns (mesh, centroid, scale) with mesh.vertices = (v - centroid) / scale, or
    (None, None, None) if the file holds no triangle mesh.
    """
    scene = trimesh.load(path, force='scene')
    if isinstance(scene, trimesh.Scene):
        mesh = scene.dump(concatenate=True)
    elif isinstance(scene, trimesh.Trimesh):
        mesh = scene
    else:
        mesh = trimesh.load(path, force='mesh')
    if not isinstance(mesh, trimesh.Trimesh):     # e.g. wire-frame Path3D geometry
        return None, None, None
    _downscale_textures(mesh, max_texture_size)
    centroid, scale = normalization_params(mesh.vertices, normalize)
    mesh.vertices = (mesh.vertices - centroid) / scale
    return mesh, centroid, scale


def load_mesh_plain(path, normalize='cube'):
    """Load a single mesh file without scene-graph handling (used for KeypointNet PLYs)."""
    mesh = trimesh.load(path, force='mesh')
    centroid, scale = normalization_params(mesh.vertices, normalize)
    mesh.vertices = (mesh.vertices - centroid) / scale
    return mesh, centroid, scale


def _downscale_textures(mesh, max_size):
    """Oversized textures can exhaust OpenGL memory; downscale them."""
    mat = getattr(getattr(mesh, 'visual', None), 'material', None)
    if mat is None:
        return
    for attr in ('baseColorTexture', 'image'):
        tex = getattr(mat, attr, None)
        if tex is not None and hasattr(tex, 'size'):
            w, h = tex.size
            if max(w, h) > max_size:
                s = max_size / max(w, h)
                setattr(mat, attr, tex.resize((int(w * s), int(h * s)), Image.LANCZOS))


def sample_points(mesh, num_points):
    points, _ = trimesh.sample.sample_surface(mesh, num_points)
    return points.astype(np.float32)


def farthest_point_sampling(points, n):
    """Indices of n farthest-point samples (random start)."""
    N = points.shape[0]
    if n >= N:
        return np.arange(N)
    idx = [np.random.randint(N)]
    dists = np.full(N, np.inf)
    for _ in range(n - 1):
        d = np.linalg.norm(points - points[idx[-1]], axis=1)
        dists = np.minimum(dists, d)
        idx.append(int(np.argmax(dists)))
    return np.array(idx)


# --------------------------------------------------------------------------- cameras
def look_at_pose(eye, target=np.zeros(3), up=np.array([0, 1, 0])):
    """Camera-to-world pose (OpenGL convention: the camera looks down -z)."""
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(np.array([1, 0, 0]), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, eye
    return pose


def orbit_camera_poses(num_elevations=4, num_azimuths=8, cam_distance=2.5):
    """Calibrated views used to lift DINOv2 features: elevations in [-5, 60] deg x
    uniformly spaced azimuths, all looking at the origin."""
    elevations = np.deg2rad(np.linspace(-5, 60, num_elevations))
    azimuths = np.linspace(0, 2 * np.pi, num_azimuths, endpoint=False)
    poses = []
    for el in elevations:
        for az in azimuths:
            eye = cam_distance * np.array([np.cos(el) * np.sin(az), np.sin(el),
                                           np.cos(el) * np.cos(az)])
            poses.append(look_at_pose(eye))
    return poses


def random_camera_pose(cam_distance=2.5, elev_range=(-10, 70), distance_range=(0.4, 1.3),
                       translation_range=0.25):
    """Random view for synthetic training images: random azimuth/elevation, zoom in
    distance_range x cam_distance, and an image-plane shift of the look-at point
    (objects may be partially out of frame; visibility tests drop those keypoints)."""
    az = np.random.uniform(0, 2 * np.pi)
    el = np.deg2rad(np.random.uniform(*elev_range))
    dist = cam_distance * np.random.uniform(*distance_range)
    eye = dist * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    forward = -eye / (np.linalg.norm(eye) + 1e-8)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    max_offset = translation_range * dist
    target = right * np.random.uniform(-max_offset, max_offset) \
        + up * np.random.uniform(-max_offset, max_offset)
    return look_at_pose(eye, target=target)


def intrinsics(img_size, yfov):
    f = img_size / (2.0 * np.tan(yfov / 2.0))
    c = img_size / 2.0
    return np.array([[f, 0, c], [0, f, c], [0, 0, 1]], dtype=np.float64)


def bbox_from_depth(depth):
    """[x1, y1, x2, y2] of the rendered object (non-zero depth)."""
    mask = depth > 0
    if not mask.any():
        return [0, 0, 1, 1]
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    return [int(xs[0]), int(ys[0]), int(xs[-1] + 1), int(ys[-1] + 1)]
