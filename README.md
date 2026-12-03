# SemGeo-Gen

**Unsupervised Generation of Approximate Cross-Instance Semantic-Geometric Correspondences**
Roy Amoyal, Shira Ifergane, Oren Freifeld — *NeurIPS 2026*

[![arXiv](https://img.shields.io/badge/arXiv-2610.32663-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.32663)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8.svg?logo=googlechrome&logoColor=white)](https://bgu-cs-vil.github.io/SemGeo-Gen/)

<p align="center">
  <a href="https://bgu-cs-vil.github.io/SemGeo-Gen/"><img src="assets/pipeline.webp" width="720"
    alt="SemGeo-Gen pipeline: DINOv2 feature lifting, CPA registration and correspondence pruning"></a>
</p>

SemGeo-Gen is an unsupervised method for generating approximate cross-instance
semantic-geometric supervision from weakly aligned 3D object collections. Given only coarse
category-level rotation alignment, it lifts multi-view DINOv2 features to 3D, aligns object
instances using continuous piecewise-affine (CPA) registration, and prunes candidate matches
using semantic consistency. The resulting 3D correspondences can be projected into rendered
views, yielding scalable 3D-3D, 3D-2D, and 2D-2D supervision without manual annotation; we use
the 2D pairs to pretrain state-of-the-art semantic correspondence models before fine-tuning on
SPair-71k.

## Release status

- [x] SemGeo-Gen 3D correspondence generation (`semgeo/`, `scripts/match_meshes.py`)
- [x] KeypointNet evaluation, reproducing the paper table (`scripts/eval_keypointnet.py`)
- [x] Efficient synthetic SPair-71k data generation for training (`scripts/generate_spair.py`)
- [ ] GeoAware-SC and MARCO training code: pretraining on our generated data, then fine-tuning on SPair-71k
- [ ] List / download script for the 3D assets (from Objaverse-OA) used to generate the training data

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

Download [KeypointNet](https://github.com/qq456cvb/KeypointNet) to `data/KeypointNet`
(`annotations/`, `pcds/`, `ShapeNetCore.v2.ply/`). The paper's model subsets are in
`data/keypointnet_splits/`.
```bash
bash scripts/reproduce_keypointnet.sh data/KeypointNet runs/keypointnet "0 1 2 3"   # GPU ids
```
**Expected results:**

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


## Generating synthetic SPair-71k training data

From a folder of weakly aligned `.glb` models of one category (coarse category-level rotation alignment):
```bash
python scripts/generate_spair.py --data_dir assets/car --category car --spair_root data/SPair-71k-synth
```
This writes 12K image pairs per category in the SPair-71k format (rendered views are reused across
pairs, so only a few hundred images per category are needed), ready for SPair-71k training pipelines.

## License

Released under the [MIT License](LICENSE).

## Citation

```bibtex
@inproceedings{Amoyal:NeurIPS:2026:SemGeoGen,
  title     = {{SemGeo-Gen: Unsupervised Generation of Approximate Cross-Instance Semantic-Geometric Correspondences}},
  author    = {Amoyal, Roy and Ifergane, Shira and Freifeld, Oren},
  year      = {2026},
  booktitle = {NeurIPS},
}
```
