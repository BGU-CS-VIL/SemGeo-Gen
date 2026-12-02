"""KeypointNet data access and the exact coordinate frames of the paper's evaluation.

Expected layout of --keypointnet_root (the official KeypointNet release):
    annotations/<class>.json            keypoint annotations (or jsons/<class>.json)
    pcds/<synset>/<model_id>.pcd        2048-point clouds
    ShapeNetCore.v2.ply/<synset>/<model_id>.ply   meshes (folders may carry a suffix,
                                                  e.g. 02958343-cars; both are accepted)

Frames. Following the paper's code, a model is processed as:
    mesh frame : (x - c_mesh) / s_mesh      c = vertex mean, s = max |coordinate| (unit cube)
    point frame: (x_mesh - c_pcd) / s_pcd   re-centred / re-scaled on the 2048 PCD points
DINOv2 features are lifted in the mesh frame (they are per point, so frame independent);
registration, correspondences and PCK all live in the point frame.
"""
import glob
import json
import os

import numpy as np

from .geometry import load_mesh_plain, normalization_params

KEYPOINTNET_CLASSES = {          # class -> ShapeNet synset id
    'airplane': '02691156', 'bathtub': '02808440', 'bed': '02818832', 'bottle': '02876657',
    'cap': '02954340', 'car': '02958343', 'chair': '03001627', 'guitar': '03467517',
    'helmet': '03513137', 'knife': '03624134', 'laptop': '03642806', 'motorcycle': '03790512',
    'mug': '03797390', 'skateboard': '04225987', 'table': '04379243', 'vessel': '04530566',
}


def _first_existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(' / '.join(p for p in paths if p))


def annotation_path(root, cls):
    return _first_existing(os.path.join(root, 'annotations', f'{cls}.json'),
                           os.path.join(root, 'jsons', f'{cls}.json'))


def ply_dir(root, cls):
    syn = KEYPOINTNET_CLASSES[cls]
    hits = sorted(glob.glob(os.path.join(root, 'ShapeNetCore.v2.ply', f'{syn}*')))
    if not hits:
        raise FileNotFoundError(f'no mesh folder for {cls} ({syn}) under {root}/ShapeNetCore.v2.ply')
    return hits[0]


def load_annotations(root, cls):
    """model_id -> {semantic_id: xyz (original ShapeNet frame)}."""
    data = json.load(open(annotation_path(root, cls)))
    return {m['model_id']: {int(k['semantic_id']): np.asarray(k['xyz'], np.float64)
                            for k in m['keypoints']} for m in data}


def load_pcd(path):
    lines = open(path).read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('DATA')) + 1
    return np.array([[float(x) for x in l.split()[:3]] for l in lines[start:] if l.strip()],
                    dtype=np.float32)


def load_model(root, cls, model_id):
    """-> dict(mesh [mesh frame], pts_mesh, pts [point frame], frame=(c_mesh, s_mesh, c_pcd, s_pcd))."""
    mesh, c_mesh, s_mesh = load_mesh_plain(os.path.join(ply_dir(root, cls), f'{model_id}.ply'), 'cube')
    pcd = load_pcd(os.path.join(root, 'pcds', KEYPOINTNET_CLASSES[cls], f'{model_id}.pcd'))
    pts_mesh = (pcd - c_mesh) / s_mesh
    c_pcd, s_pcd = normalization_params(pts_mesh, 'cube')
    pts = ((pts_mesh - c_pcd) / s_pcd).astype(np.float32)
    return dict(mesh=mesh, pts_mesh=pts_mesh, pts=pts,
                frame=np.array([*c_mesh, s_mesh, *c_pcd, s_pcd], dtype=np.float64))


def to_point_frame(xyz, frame):
    """Original ShapeNet coordinates -> the model's point frame."""
    c_mesh, s_mesh, c_pcd, s_pcd = frame[:3], frame[3], frame[4:7], frame[7]
    return ((np.asarray(xyz) - c_mesh) / s_mesh - c_pcd) / s_pcd
