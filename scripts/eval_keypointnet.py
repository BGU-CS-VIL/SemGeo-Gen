"""Reproduce the KeypointNet 3D-3D evaluation of SemGeo-Gen (paper Table: KeypointNet).

One run = one category + one model subset (data/keypointnet_splits/<class>_<seed>.txt).
All pairs of the subset are considered; pairs failing the semantic-coverage filter are
skipped; every remaining pair is registered with SemGeo-Gen and evaluated against the
human keypoint annotations.

Protocol (per shared semantic keypoint of a retained pair):
  found   : the retained correspondence whose SOURCE point is nearest to the GT source
            keypoint lies within proximity_frac (0.05) x target bbox diagonal
  correct : its TARGET point lies within alpha x target bbox diagonal of the GT target
  PCK@alpha is computed over found keypoints; GT-used rate = found / all keypoints.

Stages (all resumable; results are cached in --work_dir):
  features         lift DINOv2 features onto every model's 2048 KeypointNet points
  correspondences  pair filter + CPA registration for every retained pair
                   (--num_shards/--shard_id split the pairs over GPUs / jobs)
  evaluate         PCK, GT-used rate, per-semantic-label counts -> <work_dir>/results.json

Example:
  python scripts/eval_keypointnet.py --keypointnet_root data/KeypointNet --category car \
      --split data/keypointnet_splits/car_42.txt --work_dir runs/car_42
"""
import argparse
import itertools
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from semgeo.config import FeatureConfig, KeypointNetEvalConfig, PairFilterConfig, RegistrationConfig
from semgeo.geometry import set_seed
from semgeo.keypointnet import load_annotations, load_model, ply_dir, to_point_frame
from semgeo.geometry import load_mesh_plain
from semgeo.matching import match, pair_passes_filter


def parse_args():
    d = KeypointNetEvalConfig()
    f, r, pf = d.feature, d.registration, d.pair_filter
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--keypointnet_root', required=True)
    p.add_argument('--category', required=True)
    p.add_argument('--split', required=True, help='text file with one model id per line')
    p.add_argument('--work_dir', required=True, help='per-model features + pair correspondences cache')
    p.add_argument('--results_dir', default=None, help='where pairs.json / results.json go (default: work_dir)')
    p.add_argument('--stage', choices=['all', 'features', 'correspondences', 'evaluate'], default='all')
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--shard_id', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=42)
    # evaluation protocol
    p.add_argument('--proximity_frac', type=float, default=d.proximity_frac)
    p.add_argument('--no_pair_filter', action='store_true')
    # method parameters (paper defaults)
    p.add_argument('--sem_cos_thresh', type=float, default=r.sem_cos_thresh)
    p.add_argument('--pair_cos_thresh', type=float, default=pf.cos_thresh)
    p.add_argument('--pair_min_frac', type=float, default=pf.min_frac)
    p.add_argument('--pca_dim', type=int, default=r.pca_dim)
    p.add_argument('--grid_resolution', type=int, default=r.grid_resolution)
    p.add_argument('--num_iters', type=int, default=r.num_iters)
    p.add_argument('--lr', type=float, default=r.lr)
    p.add_argument('--lambda_smooth', type=float, default=r.lambda_smooth)
    p.add_argument('--num_elevations', type=int, default=f.num_elevations)
    p.add_argument('--num_azimuths', type=int, default=f.num_azimuths)
    p.add_argument('--feature_img_size', type=int, default=f.img_size)
    p.add_argument('--save_records', action='store_true', help='also write per-keypoint records')
    return p.parse_args()


def model_ids(split):
    return sorted(l.strip() for l in open(split) if l.strip())


# ----------------------------------------------------------------------------- stages
def stage_features(args, ids, fcfg):
    """<work>/<model>/points.npy (point frame), features_3d.npy, pcd_norm_params.npy."""
    todo = [m for i, m in enumerate(ids) if i % args.num_shards == args.shard_id
            and not os.path.exists(os.path.join(args.work_dir, m, 'features_3d.npy'))]
    if not todo:
        return
    from semgeo.features import lift_features, load_dinov2
    model = load_dinov2(fcfg.backbone, args.device)
    for m in tqdm(todo, desc=f'[{args.category}] features'):
        d = load_model(args.keypointnet_root, args.category, m)
        feats = lift_features(d['mesh'], d['pts_mesh'], model, fcfg, args.device)
        out = os.path.join(args.work_dir, m)
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, 'points.npy'), d['pts'])
        np.save(os.path.join(out, 'pcd_norm_params.npy'), d['frame'][4:])
        np.save(os.path.join(out, 'features_3d.npy'), feats)      # written last = 'done' marker


def load_cached(args, ids):
    data = {}
    for m in ids:
        md = os.path.join(args.work_dir, m)
        data[m] = (np.load(os.path.join(md, 'points.npy')), np.load(os.path.join(md, 'features_3d.npy')))
    return data


def retained_pairs(args, ids, data, pfcfg):
    """All pairs (sorted ids) passing the pair filter; cached in <work>/pairs.json."""
    path = os.path.join(args.results_dir, 'pairs.json')
    key = 'all' if args.no_pair_filter else f'cos{pfcfg.cos_thresh}_frac{pfcfg.min_frac}'
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if key in cache:
        return [tuple(p) for p in cache[key]['retained']], cache[key]['total']
    pairs = list(itertools.combinations(ids, 2))
    kept = pairs if args.no_pair_filter else [
        (a, b) for a, b in tqdm(pairs, desc=f'[{args.category}] pair filter', leave=False)
        if pair_passes_filter(data[a][1], data[b][1], pfcfg, args.device)]
    cache[key] = dict(total=len(pairs), retained=kept)
    tmp = path + f'.tmp{os.getpid()}'
    json.dump(cache, open(tmp, 'w'))
    os.replace(tmp, path)
    return kept, len(pairs)


def stage_correspondences(args, pairs, data, rcfg):
    cdir = os.path.join(args.work_dir, 'pair_correspondences')
    os.makedirs(cdir, exist_ok=True)
    mine = [p for i, p in enumerate(pairs) if i % args.num_shards == args.shard_id]
    for a, b in tqdm(mine, desc=f'[{args.category}] correspondences (shard {args.shard_id})'):
        tgt_path = os.path.join(cdir, f'{a}_{b}_tgt.npy')
        if os.path.exists(tgt_path):
            continue
        res = match(data[a][0], data[a][1], data[b][0], data[b][1], rcfg, args.device)
        np.save(os.path.join(cdir, f'{a}_{b}_src.npy'), res['src_corr'])
        np.save(tgt_path, res['tgt_corr'])                         # written last = 'done' marker


def stage_evaluate(args, ids, pairs, n_pairs_total, data):
    ann = load_annotations(args.keypointnet_root, args.category)
    frames = {}
    for m in ids:                                    # point frame = mesh frame + pcd re-norm
        mesh, c, s = load_mesh_plain(os.path.join(ply_dir(args.keypointnet_root, args.category),
                                                  f'{m}.ply'), 'cube')
        pp = np.load(os.path.join(args.work_dir, m, 'pcd_norm_params.npy'))
        frames[m] = np.array([*c, s, *pp[:3], pp[3]])
    cdir = os.path.join(args.work_dir, 'pair_correspondences')
    th = KeypointNetEvalConfig().pck_thresholds
    records, missing = [], 0
    for a, b in tqdm(pairs, desc=f'[{args.category}] evaluate', leave=False):
        if a not in ann or b not in ann:
            continue
        sp, tp = os.path.join(cdir, f'{a}_{b}_src.npy'), os.path.join(cdir, f'{a}_{b}_tgt.npy')
        if not os.path.exists(tp):
            missing += 1
            continue
        src_c, tgt_c = np.load(sp), np.load(tp)
        diag = float(np.linalg.norm(data[b][0].max(0) - data[b][0].min(0)))
        tree = cKDTree(src_c) if len(src_c) else None
        for sid in sorted(set(ann[a]) & set(ann[b])):
            gs = to_point_frame(ann[a][sid], frames[a])
            gt = to_point_frame(ann[b][sid], frames[b])
            dist, j = tree.query(gs) if tree is not None else (np.inf, -1)
            found = bool(dist <= args.proximity_frac * diag)
            err = float(np.linalg.norm(tgt_c[j] - gt) / diag) if found else None
            records.append(dict(src=a, tgt=b, semantic_id=sid, found=found, norm_error=err))
    if missing:
        print(f'WARNING: {missing} retained pairs have no correspondences yet '
              f'(run the correspondences stage for all shards first); they were skipped.')
    found = [r for r in records if r['found']]
    errs = np.array([r['norm_error'] for r in found])
    per_label = defaultdict(lambda: dict(total=0, **{f'correct@{t:.2f}': 0 for t in th}))
    for r in found:
        pl = per_label[r['semantic_id']]
        pl['total'] += 1
        for t in th:
            pl[f'correct@{t:.2f}'] += int(r['norm_error'] < t)
    res = dict(category=args.category, split=os.path.basename(args.split), models=len(ids),
               pairs_total=n_pairs_total, pairs_retained=len(pairs), pairs_missing=missing,
               gt_keypoints=len(records), found=len(found),
               gt_used_rate=len(found) / max(len(records), 1),
               pck={f'{t:.2f}': float((errs < t).mean()) if len(errs) else 0.0 for t in th},
               per_label={str(k): v for k, v in sorted(per_label.items())},
               config=vars(args))
    json.dump(res, open(os.path.join(args.results_dir, 'results.json'), 'w'), indent=2)
    if args.save_records:
        json.dump(records, open(os.path.join(args.results_dir, 'records.json'), 'w'))
    print(f"[{args.category} {res['split']}] pairs {len(pairs)}/{n_pairs_total} retained | "
          f"GT-used {res['gt_used_rate']:.3f} | PCK " +
          ' '.join(f'@{k}={v:.3f}' for k, v in res['pck'].items()))
    return res


def main():
    args = parse_args()
    set_seed(args.seed)
    args.results_dir = args.results_dir or args.work_dir
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    fcfg = FeatureConfig(num_elevations=args.num_elevations, num_azimuths=args.num_azimuths,
                         img_size=args.feature_img_size)
    rcfg = RegistrationConfig(pca_dim=args.pca_dim, grid_resolution=args.grid_resolution,
                              num_iters=args.num_iters, lr=args.lr, lambda_smooth=args.lambda_smooth,
                              sem_cos_thresh=args.sem_cos_thresh)
    pfcfg = PairFilterConfig(cos_thresh=args.pair_cos_thresh, min_frac=args.pair_min_frac)
    ids = model_ids(args.split)
    t0 = time.time()
    if args.stage in ('all', 'features'):
        stage_features(args, ids, fcfg)
        if args.stage == 'features':
            return
    data = load_cached(args, ids)
    pairs, n_total = retained_pairs(args, ids, data, pfcfg)
    if args.stage in ('all', 'correspondences'):
        stage_correspondences(args, pairs, data, rcfg)
    if args.stage in ('all', 'evaluate') and (args.num_shards == 1 or args.stage == 'evaluate'):
        stage_evaluate(args, ids, pairs, n_total, data)
    print(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
