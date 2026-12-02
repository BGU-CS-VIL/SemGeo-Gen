"""SemGeo-Gen correspondences for a pair of 3D objects (paper Sec. 3.2-3.6, Algorithm 1)."""
import numpy as np
import torch

from .config import PairFilterConfig, RegistrationConfig
from .registration import nearest_neighbor_assignment, reduce_features_pca, register_cpa


def l2_normalize(f):
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


def pair_coverage(feats_a, feats_b, cos_thresh=0.575, device='cuda'):
    """Bidirectional semantic coverage (Sec. 3.3): fraction of points of each shape that
    have at least one point on the other shape with cosine similarity > cos_thresh.
    Computed on the full (not PCA-reduced) descriptors. Returns (frac_a, frac_b)."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    a = torch.from_numpy(l2_normalize(feats_a)).to(device)
    b = torch.from_numpy(l2_normalize(feats_b)).to(device)
    ok = (a @ b.T) > cos_thresh
    return float(ok.any(1).float().mean()), float(ok.any(0).float().mean())


def pair_passes_filter(feats_a, feats_b, cfg=PairFilterConfig(), device='cuda'):
    fa, fb = pair_coverage(feats_a, feats_b, cfg.cos_thresh, device)
    return fa >= cfg.min_frac and fb >= cfg.min_frac


def semantic_cosine(src_feats, tgt_feats, assignment):
    """Cosine similarity of every assigned pair (-inf where unassigned / featureless)."""
    sn, tn = l2_normalize(src_feats), l2_normalize(tgt_feats)
    s_has = np.linalg.norm(src_feats, axis=1) > 1e-6
    t_has = np.linalg.norm(tgt_feats, axis=1) > 1e-6
    cos = np.full(len(src_feats), -np.inf)
    ok = (assignment >= 0)
    ok[ok] &= s_has[ok] & t_has[assignment[ok]]
    cos[ok] = np.einsum('ij,ij->i', sn[ok], tn[assignment[ok]])
    return cos


def match(src_pts, src_feats, tgt_pts, tgt_feats, cfg=RegistrationConfig(), device='cuda',
          verbose=False):
    """Register source onto target with CPA, assign each deformed source point to its nearest
    target point, and keep the semantically consistent matches (cosine of the PCA-reduced DINOv2
    descriptors > cfg.sem_cos_thresh). Correspondences use the ORIGINAL source points.

    Returns dict with src_idx, tgt_idx (kept matches), src_corr, tgt_corr (their 3D points),
    cos (their similarities), and the full assignment / cosines for analysis.
    """
    src_red, tgt_red = reduce_features_pca(src_feats, tgt_feats, cfg.pca_dim, cfg.pca_seed)
    deformed = register_cpa(src_pts, tgt_pts, cfg.grid_resolution, cfg.grid_padding,
                            cfg.num_iters, cfg.lr, cfg.lambda_smooth, cfg.early_stop_patience,
                            device, verbose)
    assignment = nearest_neighbor_assignment(deformed, tgt_pts, device)
    cos = semantic_cosine(src_red, tgt_red, assignment)
    keep = np.where(cos > cfg.sem_cos_thresh)[0]
    return dict(src_idx=keep, tgt_idx=assignment[keep], src_corr=src_pts[keep],
                tgt_corr=tgt_pts[assignment[keep]], cos=cos[keep],
                assignment=assignment, cos_all=cos, deformed=deformed)
