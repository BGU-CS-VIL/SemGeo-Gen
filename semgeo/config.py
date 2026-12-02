"""Default parameters of SemGeo-Gen, exactly as used in the paper.

Every script exposes these as optional command-line arguments; the defaults below
reproduce the paper.

Note on the semantic threshold. The paper states it as a cosine similarity:
a correspondence is kept iff cos(f_src, f_tgt) > 0.575. Some of our original code
wrote the same test as a distance on L2-normalised features,
2 - 2 cos < 0.85, which is mathematically identical (cos > 1 - d/2).
"""
from dataclasses import dataclass, field
import math


@dataclass
class FeatureConfig:
    """DINOv2 features rendered from multiple views and lifted onto 3D points."""
    backbone: str = 'dinov2_vitl14'     # DINOv2 ViT-L/14
    img_size: int = 518                 # render / feature resolution (37 x 37 patches)
    yfov: float = math.pi / 3.0         # 60 deg vertical field of view
    cam_distance: float = 2.5
    num_elevations: int = 4             # elevations in [-5, 60] deg
    num_azimuths: int = 8               # azimuths in [0, 360) deg
    depth_thresh: float = 0.05          # a point receives a view's feature if visible in it
    render_style: str = 'keypointnet'   # lighting preset, see xcorr.render.RENDER_STYLES


@dataclass
class RegistrationConfig:
    """CPA grid-deformation registration + assignment + semantic filtering."""
    pca_dim: int = 64                   # joint PCA of the pair's DINOv2 features
    grid_resolution: int = 6            # 6^3 control grid
    grid_padding: float = 0.15
    num_iters: int = 3000
    lr: float = 5e-3
    lambda_smooth: float = 0.3
    early_stop_patience: int = 150
    sem_cos_thresh: float = 0.575       # keep a correspondence iff cosine similarity > this
    pca_seed: int = 0                   # makes the (randomised) PCA deterministic


@dataclass
class PairFilterConfig:
    """Skip pairs with insufficient shared semantic support (full DINOv2 features)."""
    cos_thresh: float = 0.575           # a point is 'matchable' if some point on the other shape has cos > this
    min_frac: float = 0.6               # ... and at least this fraction of each shape must be matchable


@dataclass
class KeypointNetEvalConfig:
    """KeypointNet 3D-3D evaluation protocol of the paper."""
    num_points: int = 2048              # KeypointNet point clouds
    proximity_frac: float = 0.05        # 'found' radius, fraction of the target bbox diagonal
    pck_thresholds: tuple = (0.05, 0.10, 0.15, 0.20)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    pair_filter: PairFilterConfig = field(default_factory=PairFilterConfig)


@dataclass
class SPairGenConfig:
    """Synthetic SPair-71k-style data generation from textured 3D models (GLB)."""
    num_points: int = 4096
    images_per_model: int = 20
    target_pairs: int = 12000           # 2D pairs per category
    min_correspondences: int = 3        # mutually visible correspondences needed to keep a view pair
    max_kps: int = 30                   # SPair-71k has 30 keypoint slots (farthest-point sampled)
    render_size: int = 512
    visibility_thresh: float = 0.02     # depth test for keypoint visibility in rendered views
    seed: int = 42
    feature: FeatureConfig = field(default_factory=lambda: FeatureConfig(
        num_elevations=3, depth_thresh=0.02, render_style='generator'))
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
