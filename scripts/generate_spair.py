"""Generate synthetic SPair-71k-style training pairs with SemGeo-Gen.

From a folder of textured 3D models (GLB) of one category:
  1. lift DINOv2 features onto points sampled on every model              (cached)
  2. compute SemGeo-Gen 3D correspondences for model pairs                (cached)
  3. render random views of each model once, project the 3D correspondences into every
     (source view, target view) combination, keep view pairs with enough mutually visible
     correspondences, farthest-point sample up to 30 keypoints, and write SPair-71k files.
Views are rendered once per model and reused across pairs, so ~12K pairs need only a few
hundred images per category.

Output (SPair-71k layout, merge-able with the real dataset):
  <spair_root>/JPEGImages/<category>/synth_<model[:12]>_<view>.jpg
  <spair_root>/Masks/<category>/synth_...png
  <spair_root>/ImageAnnotation/<category>/synth_...json
  <spair_root>/PairAnnotation/trn/<pair_id>-<src>-<trg>:<category>.json

Example (paper setting: 12K pairs per category):
  python scripts/generate_spair.py --data_dir assets/car --category car --spair_root data/SPair-71k-synth
"""
import argparse
import itertools
import json
import os
import sys
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
from glob import glob

import numpy as np
import pyrender
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from semgeo.config import FeatureConfig, RegistrationConfig, SPairGenConfig
from semgeo.geometry import (bbox_from_depth, farthest_point_sampling, intrinsics, load_mesh,
                             random_camera_pose, sample_points, set_seed)
from semgeo.matching import match
from semgeo.render import project, render
from semgeo.spair_format import image_annotation, next_pair_id, pair_annotation


def parse_args():
    d = SPairGenConfig()
    f, r = d.feature, d.registration
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_dir', required=True, help='folder with the category\'s .glb models (searched recursively)')
    p.add_argument('--category', required=True, help='SPair-71k category name, e.g. aeroplane, car, chair')
    p.add_argument('--spair_root', required=True, help='output root (SPair-71k layout)')
    p.add_argument('--cache_dir', default=None, help='features/correspondences cache (default: <spair_root>/semgeo_cache/<category>)')
    p.add_argument('--device', default='cuda')
    # data generation (paper defaults)
    p.add_argument('--target_pairs', type=int, default=d.target_pairs, help='2D pairs per category (existing ones count)')
    p.add_argument('--num_points', type=int, default=d.num_points)
    p.add_argument('--images_per_model', type=int, default=d.images_per_model)
    p.add_argument('--min_correspondences', type=int, default=d.min_correspondences)
    p.add_argument('--max_kps', type=int, default=d.max_kps)
    p.add_argument('--render_size', type=int, default=d.render_size)
    p.add_argument('--visibility_thresh', type=float, default=d.visibility_thresh)
    p.add_argument('--seed', type=int, default=d.seed)
    p.add_argument('--max_model_pairs', type=int, default=0, help='use only the first N model pairs (0 = all)')
    p.add_argument('--max_view_pairs_per_model_pair', type=int, default=0,
                   help='cap 2D pairs drawn from one model pair (0 = no cap, paper). A cap spreads '
                        'the data over more shape pairs.')
    p.add_argument('--precompute_all_pairs', action='store_true',
                   help='register every model pair before rendering (exact paper procedure); by '
                        'default pairs are registered lazily, only when they are used')
    # method (paper defaults)
    p.add_argument('--sem_cos_thresh', type=float, default=r.sem_cos_thresh)
    p.add_argument('--lambda_smooth', type=float, default=r.lambda_smooth)
    p.add_argument('--num_iters', type=int, default=r.num_iters)
    p.add_argument('--num_elevations', type=int, default=f.num_elevations)
    p.add_argument('--num_azimuths', type=int, default=f.num_azimuths)
    p.add_argument('--num_vis', type=int, default=0, help='save N 2D correspondence visualisations')
    return p.parse_args()


def discover_models(data_dir):
    """model_id -> glb path. A GLB inside a per-model folder takes the folder name."""
    models = {}
    for glb in sorted(glob(os.path.join(data_dir, '**', '*.glb'), recursive=True)):
        parent = os.path.basename(os.path.dirname(glb))
        same_dir = os.path.abspath(os.path.dirname(glb)) == os.path.abspath(data_dir)
        mid = os.path.splitext(os.path.basename(glb))[0] if same_dir else parent
        models[mid] = glb
    return models


def save_vis(src_img, tgt_img, su, sv, tu, tv, idx, path, n_show=15):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    idx = idx[:n_show]
    W = src_img.shape[1]
    fig = plt.figure(figsize=(2 * W / 100, src_img.shape[0] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.imshow(np.concatenate([src_img, tgt_img], axis=1))
    cols = plt.cm.turbo(np.linspace(0.05, 0.95, len(idx)))
    for c, i in zip(cols, idx):
        ax.plot([su[i], tu[i] + W], [sv[i], tv[i]], color=c, lw=1.5)
        ax.scatter([su[i], tu[i] + W], [sv[i], tv[i]], color=[c], s=40, edgecolors='k', zorder=3)
    fig.savefig(path); plt.close(fig)


def main():
    a = parse_args()
    set_seed(a.seed)
    cache = a.cache_dir or os.path.join(a.spair_root, 'semgeo_cache', a.category)
    dirs = {k: os.path.join(a.spair_root, k, a.category) for k in ('JPEGImages', 'ImageAnnotation', 'Masks')}
    dirs['pairs'] = os.path.join(a.spair_root, 'PairAnnotation', 'trn')
    for d in list(dirs.values()) + [cache]:
        os.makedirs(d, exist_ok=True)
    fcfg = FeatureConfig(num_elevations=a.num_elevations, num_azimuths=a.num_azimuths,
                         depth_thresh=0.02, render_style='generator')
    rcfg = RegistrationConfig(sem_cos_thresh=a.sem_cos_thresh,
                              lambda_smooth=a.lambda_smooth, num_iters=a.num_iters)

    # ---------------------------------------------------------------- 1. features
    models = discover_models(a.data_dir)
    print(f'[{a.category}] {len(models)} models in {a.data_dir}')
    data, dino = {}, None
    for mid, glb in tqdm(models.items(), desc='features'):
        try:
            mesh, _, _ = load_mesh(glb, 'sphere')
        except Exception as e:
            print(f'  skip {mid}: {e}'); continue
        if mesh is None:
            print(f'  skip {mid}: no triangle mesh'); continue
        md = os.path.join(cache, mid)
        pf, ff = os.path.join(md, 'points.npy'), os.path.join(md, 'features_3d.npy')
        if os.path.exists(pf) and os.path.exists(ff):
            pts, feats = np.load(pf), np.load(ff)
        else:
            if dino is None:
                from semgeo.features import lift_features, load_dinov2
                dino = load_dinov2(fcfg.backbone, a.device)
            pts = sample_points(mesh, a.num_points)
            feats = lift_features(mesh, pts, dino, fcfg, a.device)
            os.makedirs(md, exist_ok=True)
            np.save(pf, pts); np.save(ff, feats)
        data[mid] = (pts, feats, mesh)
    del dino
    ids = sorted(data)

    # ---------------------------------------------------------------- 2. correspondences
    pairs = list(itertools.combinations(ids, 2))
    if a.max_model_pairs > 0:
        pairs = pairs[:a.max_model_pairs]
    cdir = os.path.join(cache, 'pair_correspondences')
    os.makedirs(cdir, exist_ok=True)

    def correspondences(s, t):
        sp, tp = os.path.join(cdir, f'{s}_{t}_src.npy'), os.path.join(cdir, f'{s}_{t}_tgt.npy')
        if os.path.exists(tp):
            return np.load(sp), np.load(tp)
        try:
            res = match(data[s][0], data[s][1], data[t][0], data[t][1], rcfg, a.device)
            sc, tc = res['src_corr'], res['tgt_corr']
        except Exception as e:
            print(f'  pair {s}_{t} failed: {e}')
            sc, tc = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
        np.save(sp, sc); np.save(tp, tc)
        return sc, tc

    if a.precompute_all_pairs:
        corr = {}
        for s, t in tqdm(pairs, desc='3D correspondences'):
            sc, tc = correspondences(s, t)
            if len(sc) >= a.min_correspondences:
                corr[(s, t)] = (sc, tc)
        candidates = list(corr)
        print(f'  {len(candidates)}/{len(pairs)} model pairs with >= {a.min_correspondences} correspondences')
    else:
        corr, candidates = {}, list(pairs)

    # ---------------------------------------------------------------- 3. render + pair
    K = intrinsics(a.render_size, np.pi / 3.0)
    renderer = pyrender.OffscreenRenderer(a.render_size, a.render_size)
    pair_id = next_pair_id(a.spair_root)
    existing = sum(1 for f in os.listdir(dirs['pairs']) if f.endswith(f':{a.category}.json') and 'synth_' in f)
    print(f'  existing synthetic pairs: {existing} / target {a.target_pairs}')
    generated, kps_per_pair, n_images, n_vis = 0, [], 0, 0
    done = lambda: a.target_pairs > 0 and existing + generated >= a.target_pairs
    views, used_per_pair = {m: [] for m in ids}, {}
    # images per model: enough that ~30% of view combinations of the model pairs reach the target
    n_cand = max(len(candidates), 1)
    if a.target_pairs > 0:
        auto_n = max(5, int(np.ceil(np.sqrt(max(0, a.target_pairs - existing) / (n_cand * 0.3)))))
        per_pass = max(a.images_per_model, auto_n)
    else:
        per_pass = a.images_per_model

    for pass_num in range(5 if a.target_pairs > 0 else 1):
        if done():
            break
        if pass_num == 0:
            n_render = per_pass
        else:
            avg_views = sum(len(v) for v in views.values()) / max(len(ids), 1)
            need = (a.target_pairs - existing - generated) / max(generated, 1)
            n_render = max(5, int(avg_views * need * 0.5))
            np.random.seed(a.seed + pass_num * 1000)
        prev = {m: len(views[m]) for m in ids}
        for m in tqdm(ids, desc=f'render (pass {pass_num + 1}, {n_render} views/model)'):
            pr_mesh = pyrender.Mesh.from_trimesh(data[m][2], smooth=True)
            for _ in range(n_render):
                pose = random_camera_pose()
                color, depth = render(None, pose, renderer, np.pi / 3.0, 'image', pr_mesh)
                bbox = bbox_from_depth(depth)
                imname = f'synth_{m[:12]}_{len(views[m]):03d}.jpg'
                ip = os.path.join(dirs['JPEGImages'], imname)
                if not os.path.exists(ip):
                    Image.fromarray(color).save(ip)
                    Image.fromarray((depth > 0).astype(np.uint8) * 255).save(
                        os.path.join(dirs['Masks'], imname.replace('.jpg', '.png')))
                    json.dump(image_annotation(imname, a.render_size, a.render_size, a.category, bbox, {}),
                              open(os.path.join(dirs['ImageAnnotation'], imname.replace('.jpg', '.json')), 'w'))
                views[m].append(dict(image=color, depth=depth, pose=pose, bbox=bbox, imname=imname))
                n_images += 1

        order = list(candidates)
        np.random.shuffle(order)
        for s, t in tqdm(order, desc=f'pairing (pass {pass_num + 1})'):
            if done():
                break
            if (s, t) not in corr:
                sc, tc = correspondences(s, t)
                corr[(s, t)] = (sc, tc) if len(sc) >= a.min_correspondences else None
            if corr[(s, t)] is None:
                continue
            sc, tc = corr[(s, t)]
            for si, sview in enumerate(views[s]):
                if done():
                    break
                svis, su, sv = project(sc, sview['pose'], K, a.render_size, sview['depth'], a.visibility_thresh)
                if svis.sum() < a.min_correspondences:
                    continue
                for ti, tview in enumerate(views[t]):
                    if si < prev[s] and ti < prev[t]:          # combination tried in an earlier pass
                        continue
                    if done() or (a.max_view_pairs_per_model_pair and
                                  used_per_pair.get((s, t), 0) >= a.max_view_pairs_per_model_pair):
                        break
                    tvis, tu, tv = project(tc, tview['pose'], K, a.render_size, tview['depth'], a.visibility_thresh)
                    vis_idx = np.where(svis & tvis)[0]
                    if len(vis_idx) < a.min_correspondences:
                        continue
                    if len(vis_idx) > a.max_kps:
                        vis_idx = vis_idx[farthest_point_sampling(sc[vis_idx], a.max_kps)]
                    skp = {k: [round(float(su[i]), 2), round(float(sv[i]), 2)] for k, i in enumerate(vis_idx)}
                    tkp = {k: [round(float(tu[i]), 2), round(float(tv[i]), 2)] for k, i in enumerate(vis_idx)}
                    for view, kp in ((sview, skp), (tview, tkp)):
                        json.dump(image_annotation(view['imname'], a.render_size, a.render_size,
                                                   a.category, view['bbox'], kp),
                                  open(os.path.join(dirs['ImageAnnotation'],
                                                    view['imname'].replace('.jpg', '.json')), 'w'))
                    ann = pair_annotation(pair_id, sview['imname'], tview['imname'],
                                          [a.render_size, a.render_size, 3], [a.render_size, a.render_size, 3],
                                          sview['bbox'], tview['bbox'], a.category,
                                          list(skp.values()), list(tkp.values()),
                                          [str(k) for k in range(len(vis_idx))])
                    json.dump(ann, open(os.path.join(dirs['pairs'], ann['filename'] + '.json'), 'w'))
                    if n_vis < a.num_vis:
                        vd = os.path.join(a.spair_root, 'semgeo_vis', a.category); os.makedirs(vd, exist_ok=True)
                        save_vis(sview['image'], tview['image'], su, sv, tu, tv, vis_idx,
                                 os.path.join(vd, f'{pair_id:06d}.png'))
                        n_vis += 1
                    kps_per_pair.append(len(vis_idx))
                    used_per_pair[(s, t)] = used_per_pair.get((s, t), 0) + 1
                    generated += 1
                    pair_id += 1
        print(f'  pass {pass_num + 1}: {generated} new pairs (total {existing + generated})')
    renderer.delete()

    stats = dict(category=a.category, models=len(ids), model_pairs=len(pairs),
                 model_pairs_used=len(used_per_pair), images_rendered=n_images,
                 view_pairs_generated=generated,
                 kps_per_pair_mean=float(np.mean(kps_per_pair)) if kps_per_pair else 0.0)
    json.dump(stats, open(os.path.join(a.spair_root, f'synth_statistics_{a.category}.json'), 'w'), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
