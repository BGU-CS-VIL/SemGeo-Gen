# SemGeo-Gen

**Unsupervised Generation of Approximate Cross-Instance Semantic-Geometric Correspondences**
Roy Amoyal, Shira Ifergane, Oren Freifeld — *NeurIPS 2026*

[[Paper]](https://arxiv.org/abs/2610.32663) [[Project page]](https://bgu-cs-vil.github.io/SemGeo-Gen/)

SemGeo-Gen generates approximate cross-instance correspondences from collections of
roughly rotation-aligned 3D objects, without any annotation. It lifts multi-view DINOv2
features to 3D, aligns two instances with a continuous piecewise-affine (CPA) grid
deformation, and keeps only semantically consistent matches. The 3D correspondences can be
projected into rendered views, giving 3D-3D, 3D-2D and 2D-2D supervision; we use the 2D pairs
to pretrain state-of-the-art semantic-correspondence models before fine-tuning on SPair-71k.

## Release status

- [x] SemGeo-Gen 3D correspondence generation (`semgeo/`, `scripts/match_meshes.py`)
- [x] KeypointNet evaluation, reproducing the paper table (`scripts/eval_keypointnet.py`)
- [x] Efficient synthetic SPair-71k data generation for training (`scripts/generate_spair.py`)
- [ ] GeoAware-SC and MARCO training code (pretraining on generated data, fine-tuning on SPair-71k), without the generated data
- [ ] List / download script for the 3D assets used to generate the training data
- [ ] License

## Installation

```bash
conda create -n semgeo python=3.9 -y && conda activate semgeo
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
```
Rendering is headless (pyrender with EGL); a GPU with EGL support is required.
DINOv2 ViT-L/14 is downloaded on first use through `torch.hub`.

## Method parameters

All scripts expose these as optional arguments; **the defaults are the paper's values**.

| | parameter | default |
|---|---|---|
| Features | DINOv2 backbone, render / feature resolution | ViT-L/14, 518 px |
| | views used for lifting | `--num_elevations` x `--num_azimuths` |
| Semantic similarity | PCA dimension (joint per pair) | 64 |
| | threshold `--sem_cos_thresh` (cosine similarity) | **0.575** |
| Pair filter | each shape's fraction of points with a match of cos > 0.575 | >= 0.6 |
| CPA registration | control grid / padding | 6^3 / 0.15 |
| | Adam iterations / lr / lambda_smooth / early-stop patience | 3000 / 5e-3 / 0.3 / 150 |
| Assignment | each deformed source point -> nearest target point | |

The semantic test is a cosine-similarity threshold. Our original code wrote the same test as
a squared distance between L2-normalised descriptors, `2 - 2 cos < 0.85`, which is identical
(`cos > 1 - d/2`). PCA uses a fixed seed, so results are deterministic.

## Quick start: correspondences between two objects

```bash
python scripts/match_meshes.py --source car_a.glb --target car_b.glb --out pair.npz --ply pair.ply
```
```python
from semgeo import match
res = match(src_points, src_feats, tgt_points, tgt_feats)   # numpy (N, 3) / (N, D)
res['src_corr'], res['tgt_corr'], res['cos']
```

## Reproducing the KeypointNet evaluation

**Data.** Download [KeypointNet](https://github.com/qq456cvb/KeypointNet) (annotations,
point clouds and meshes) to `data/KeypointNet`:
```
data/KeypointNet/annotations/<class>.json          (a folder named jsons/ also works)
data/KeypointNet/pcds/<synset>/<model_id>.pcd
data/KeypointNet/ShapeNetCore.v2.ply/<synset>/<model_id>.ply
```
`data/keypointnet_splits/` holds the exact model subsets of the paper: three random
100-model subsets per category (`<class>_<seed>.txt`) and all 38 Cap / 90 Helmet models.

**One run** (one category, one subset):
```bash
python scripts/eval_keypointnet.py --keypointnet_root data/KeypointNet --category car \
    --split data/keypointnet_splits/car_42.txt --work_dir runs/keypointnet/car_42
```
**The full table** (44 runs; shards every run over the listed GPUs; resumable):
```bash
bash scripts/reproduce_keypointnet.sh data/KeypointNet runs/keypointnet "0 1 2 3"
```

**Protocol.** All pairs of a subset are considered; pairs failing the pair filter are
skipped. For each semantic keypoint annotated on both shapes, the retained correspondence
whose source point is nearest to the ground-truth source keypoint is used, if it lies within
0.05 x the target bounding-box diagonal ("found"); it is correct at threshold alpha if its
target point lies within alpha x the target bounding-box diagonal of the ground-truth target
keypoint. PCK is computed over found keypoints; the **GT-used rate** is the fraction of
keypoints that are found. `results.json` also reports per-semantic-label counts.

**Expected results** (mean over subsets; Mean / Median over the 16 categories):

| Category | PCK@.05 | PCK@.10 | PCK@.15 | PCK@.20 |
|---|---|---|---|---|
| Airplane | 0.79 | 0.94 | 0.98 | 0.99 |
| Bathtub | 0.70 | 0.88 | 0.96 | 0.99 |
| Bed | 0.68 | 0.91 | 0.96 | 0.99 |
| Bottle | 0.83 | 0.96 | 0.98 | 0.99 |
| Cap | 0.80 | 0.97 | 1.00 | 1.00 |
| Car | 0.78 | 0.95 | 0.99 | 1.00 |
| Chair | 0.77 | 0.96 | 0.99 | 0.99 |
| Guitar | 0.81 | 0.96 | 0.98 | 0.99 |
| Helmet | 0.55 | 0.84 | 0.94 | 0.98 |
| Knife | 0.83 | 0.93 | 0.96 | 0.98 |
| Laptop | 0.89 | 0.99 | 1.00 | 1.00 |
| Motorcycle | 0.75 | 0.93 | 0.98 | 0.99 |
| Mug | 0.73 | 0.96 | 0.99 | 1.00 |
| Skateboard | 0.86 | 0.97 | 0.99 | 1.00 |
| Table | 0.76 | 0.96 | 0.99 | 1.00 |
| Vessel | 0.45 | 0.71 | 0.87 | 0.94 |
| **Mean** | **0.75** | **0.93** | **0.97** | **0.99** |
| **Median** | **0.78** | **0.96** | **0.98** | **0.99** |

Median GT-used rate: 57.6%. Registration dominates the cost (about 10 s per retained pair on
one GPU; ~3.5K retained pairs per 100-model subset).

## Generating synthetic SPair-71k training data

Put the textured models (`.glb`) of one category in a folder; models must be roughly
rotation-aligned (category-level canonical orientation). Then:
```bash
python scripts/generate_spair.py --data_dir assets/car --category car --spair_root data/SPair-71k-synth
```
This writes 12,000 pairs per category in the SPair-71k layout (`JPEGImages/`, `Masks/`,
`ImageAnnotation/`, `PairAnnotation/trn/`), so the generated pairs can be read by any
SPair-71k training pipeline (merge them with the real `trn` split or use them for a separate
pretraining stage). In the paper we generate 12K pairs for each of the 9 rigid SPair-71k
categories (aeroplane, bicycle, boat, bus, car, chair, motorbike, train, tvmonitor).

Each model is rendered from a set of random views once (more if needed to reach the target),
and every (source view, target view) combination of a model pair is tried, keeping combinations
with >= 3 mutually visible correspondences and farthest-point sampling up to 30 keypoints.
Useful options: `--target_pairs`, `--num_vis N` (save N 2D visualisations),
`--max_view_pairs_per_model_pair` (spread the pairs over more shape pairs; off by default),
`--precompute_all_pairs` (register every model pair up front instead of on demand).

## Citation

```bibtex
@inproceedings{Amoyal:NeurIPS:2026:SemGeoGen,
  title     = {{SemGeo-Gen: Unsupervised Generation of Approximate Cross-Instance Semantic-Geometric Correspondences}},
  author    = {Amoyal, Roy and Ifergane, Shira and Freifeld, Oren},
  year      = {2026},
  booktitle = {NeurIPS},
}
```
