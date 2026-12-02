"""Off-screen rendering (pyrender + EGL) and point projection with visibility tests."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import numpy as np
import pyrender

from .geometry import look_at_pose

# Lighting presets. Kept separate because the paper's KeypointNet evaluation and its
# synthetic-data generator were run with slightly different lighting.
RENDER_STYLES = {
    # DINOv2 feature views in the KeypointNet evaluation: ambient + one key light.
    'keypointnet': dict(ambient=0.4, key=3.0, fill=0.0, rim=0.0),
    # DINOv2 feature views in the synthetic data generator: ambient + key + fill light.
    'generator': dict(ambient=0.3, key=2.5, fill=1.5, rim=0.0),
    # Synthetic training images (white background): three-point lighting.
    'image': dict(ambient=0.3, key=2.5, fill=1.5, rim=1.0),
}
_FILL_DIR = np.array([2.0, 3.0, 1.0])
_RIM_DIR = np.array([-2.0, 1.0, -2.0])


def build_scene(pr_mesh, pose, yfov, style):
    s = RENDER_STYLES[style]
    scene = pyrender.Scene(ambient_light=[s['ambient']] * 3, bg_color=[1.0, 1.0, 1.0, 1.0])
    scene.add(pr_mesh)
    scene.add(pyrender.PerspectiveCamera(yfov=yfov), pose=pose)
    scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=s['key']), pose=pose)
    if s['fill'] > 0:
        p = np.eye(4); p[:3, :3] = look_at_pose(_FILL_DIR)[:3, :3]
        scene.add(pyrender.DirectionalLight(color=[0.9, 0.9, 1.0], intensity=s['fill']), pose=p)
    if s['rim'] > 0:
        p = np.eye(4); p[:3, :3] = look_at_pose(_RIM_DIR)[:3, :3]
        scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 0.9], intensity=s['rim']), pose=p)
    return scene


def render(mesh, pose, renderer, yfov, style='image', pr_mesh=None):
    """Render a trimesh -> (color HxWx3 uint8, depth HxW float; 0 = background)."""
    if pr_mesh is None:
        pr_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=True)
    return renderer.render(build_scene(pr_mesh, pose, yfov, style))


def project(points, pose, K, img_size, depth=None, depth_thresh=0.02):
    """Project world points into a view.

    Returns (visible, u, v). Without a depth map, visible = in front & inside the image.
    With one, the point must also lie on the rendered surface: |z - depth(u, v)| <= thresh.
    """
    N = len(points)
    if N == 0:
        return np.zeros(0, bool), np.zeros(0), np.zeros(0)
    ph = np.hstack([points, np.ones((N, 1))])
    p = (np.linalg.inv(pose) @ ph.T).T[:, :3]
    p[:, 1] *= -1                      # OpenGL camera -> image coordinates
    p[:, 2] *= -1
    z = p[:, 2]
    in_front = z > 0.01
    u = K[0, 0] * p[:, 0] / (z + 1e-8) + K[0, 2]
    v = K[1, 1] * p[:, 1] / (z + 1e-8) + K[1, 2]
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    visible = in_front & (ui >= 0) & (ui < img_size) & (vi >= 0) & (vi < img_size)
    if depth is not None:
        rd = depth[np.clip(vi, 0, img_size - 1), np.clip(ui, 0, img_size - 1)]
        visible &= (rd > 0) & (z <= rd + depth_thresh) & (z >= rd - depth_thresh)
    return visible, u, v
