"""SemGeo-Gen 3D correspondences between two meshes of the same category.

  python scripts/match_meshes.py --source a.glb --target b.glb --out pair.npz [--ply pair.ply]

Both objects must be roughly rotation-aligned (category-level canonical orientation).
Writes src_corr / tgt_corr (matched 3D points, unit-sphere-normalised frames), their indices
into the sampled point clouds, and cosine similarities. --ply writes a coloured point cloud
(source left, target right; matched points share a colour) for quick inspection.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from semgeo.config import FeatureConfig, RegistrationConfig
from semgeo.features import lift_features, load_dinov2
from semgeo.geometry import load_mesh, sample_points, set_seed
from semgeo.matching import match


def main():
    r = RegistrationConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True)
    p.add_argument('--target', required=True)
    p.add_argument('--out', required=True, help='.npz output')
    p.add_argument('--ply', default=None, help='optional coloured visualisation')
    p.add_argument('--num_points', type=int, default=4096)
    p.add_argument('--sem_cos_thresh', type=float, default=r.sem_cos_thresh)
    p.add_argument('--lambda_smooth', type=float, default=r.lambda_smooth)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    set_seed(a.seed)
    fcfg = FeatureConfig()
    dino = load_dinov2(fcfg.backbone, a.device)
    objs = []
    for path in (a.source, a.target):
        mesh, _, _ = load_mesh(path, 'sphere')
        if mesh is None:
            raise SystemExit(f'{path}: no triangle mesh found')
        pts = sample_points(mesh, a.num_points)
        objs.append((pts, lift_features(mesh, pts, dino, fcfg, a.device, verbose=True)))
    res = match(objs[0][0], objs[0][1], objs[1][0], objs[1][1],
                RegistrationConfig(sem_cos_thresh=a.sem_cos_thresh,
                                   lambda_smooth=a.lambda_smooth), a.device, verbose=True)
    np.savez(a.out, src_points=objs[0][0], tgt_points=objs[1][0], src_idx=res['src_idx'],
             tgt_idx=res['tgt_idx'], src_corr=res['src_corr'], tgt_corr=res['tgt_corr'], cos=res['cos'])
    print(f'{len(res["src_idx"])} correspondences -> {a.out}')
    if a.ply:
        import trimesh
        n = len(res['src_idx'])
        col = (np.stack([np.linspace(0, 1, n), 1 - np.abs(np.linspace(-1, 1, n)), np.linspace(1, 0, n)], 1)
               [np.argsort(np.argsort(res['src_corr'][:, 0]))] * 255).astype(np.uint8)
        grey = np.full((1, 3), 180, np.uint8)
        src_c = np.repeat(grey, len(objs[0][0]), 0); src_c[res['src_idx']] = col
        tgt_c = np.repeat(grey, len(objs[1][0]), 0); tgt_c[res['tgt_idx']] = col
        shift = np.array([2.5, 0, 0])
        cloud = trimesh.PointCloud(np.vstack([objs[0][0], objs[1][0] + shift]), colors=np.vstack([src_c, tgt_c]))
        cloud.export(a.ply)
        print(f'visualisation -> {a.ply}')


if __name__ == '__main__':
    main()
