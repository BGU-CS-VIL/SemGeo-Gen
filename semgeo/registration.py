"""CPA (continuous piecewise-affine) grid-deformation registration (paper Sec. 3.4-3.5)."""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.spatial import Delaunay
from sklearn.decomposition import PCA
from tqdm import tqdm


def reduce_features_pca(feat_src, feat_tgt, n_components=64, seed=0):
    """Joint PCA of a pair's descriptors (fitted on points that have a feature).
    `seed` fixes sklearn's randomised SVD so results are deterministic."""
    combined = np.vstack([feat_src, feat_tgt])
    nonzero = np.linalg.norm(combined, axis=1) > 1e-6
    if nonzero.sum() < n_components:
        return feat_src, feat_tgt
    pca = PCA(n_components=n_components, random_state=seed).fit(combined[nonzero])
    return pca.transform(feat_src).astype(np.float32), pca.transform(feat_tgt).astype(np.float32)


class CPATransform(nn.Module):
    """Displacements on a regular grid^3 of control vertices, Delaunay-tetrahedralised;
    each source point moves by the barycentric interpolation of its tetrahedron's vertex
    displacements -> a continuous, piecewise-affine map."""

    def __init__(self, source_points, grid_resolution=6, padding=0.15):
        super().__init__()
        mins = source_points.min(axis=0) - padding
        maxs = source_points.max(axis=0) + padding
        lin = [np.linspace(mins[d], maxs[d], grid_resolution) for d in range(3)]
        g = np.stack(np.meshgrid(*lin, indexing='ij'), -1).reshape(-1, 3).astype(np.float32)
        self.delaunay = Delaunay(g)
        simplex_ids = self.delaunay.find_simplex(source_points)
        self._fix_outside(simplex_ids, source_points, g)
        bary = self._barycentric(source_points, simplex_ids)
        self.register_buffer('source_points', torch.from_numpy(source_points).float())
        self.register_buffer('simplices', torch.from_numpy(self.delaunay.simplices.copy()).long())
        self.register_buffer('simplex_ids', torch.from_numpy(simplex_ids.copy()).long())
        self.register_buffer('bary_coords', torch.from_numpy(bary).float())
        self.register_buffer('edges', torch.from_numpy(self._edges(self.delaunay.simplices)).long())
        self.vertex_displacements = nn.Parameter(torch.zeros(len(g), 3))

    def _fix_outside(self, simplex_ids, points, grid_verts):
        """Points outside the grid hull take the tetrahedron with the nearest centroid."""
        outside = np.where(simplex_ids == -1)[0]
        if len(outside):
            centroids = grid_verts[self.delaunay.simplices].mean(axis=1)
            for i in outside:
                simplex_ids[i] = np.argmin(np.linalg.norm(centroids - points[i], axis=1))

    def _barycentric(self, points, simplex_ids):
        bary = np.zeros((len(points), 4), dtype=np.float32)
        for i in range(len(points)):
            verts = self.delaunay.points[self.delaunay.simplices[simplex_ids[i]]]
            T = (verts[:3] - verts[3]).T
            try:
                lam = np.linalg.solve(T, points[i] - verts[3])
                bary[i, :3], bary[i, 3] = lam, 1.0 - lam.sum()
            except np.linalg.LinAlgError:
                bary[i] = 0.25
        return bary

    @staticmethod
    def _edges(simplices):
        edges = {tuple(sorted((t[i], t[j]))) for t in simplices for i in range(4) for j in range(i + 1, 4)}
        return np.array(list(edges), dtype=np.int64)

    def forward(self):
        disps = (self.bary_coords.unsqueeze(-1) *
                 self.vertex_displacements[self.simplices[self.simplex_ids]]).sum(dim=1)
        return self.source_points + disps

    def smoothness_loss(self):
        d = self.vertex_displacements
        return ((d[self.edges[:, 0]] - d[self.edges[:, 1]]) ** 2).sum(dim=-1).mean()


def chamfer_distance(x, y, batch_size=2048):
    def one_dir(a, b):
        mins = []
        for i in range(0, a.shape[0], batch_size):
            mins.append(((a[i:i + batch_size].unsqueeze(1) - b.unsqueeze(0)) ** 2).sum(-1).min(dim=1).values)
        return torch.cat(mins).mean()
    return one_dir(x, y) + one_dir(y, x)


def register_cpa(source_pts, target_pts, grid_resolution=6, padding=0.15, num_iters=3000,
                 lr=5e-3, lambda_smooth=0.3, early_stop_patience=150, device='cuda',
                 verbose=False):
    """Fit the CPA map minimising Chamfer(source', target) + lambda_smooth * smoothness.
    Adam with cosine-annealed lr; keeps the best state; stops after `early_stop_patience`
    iterations without improvement. Returns the deformed source points (N, 3) numpy."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = CPATransform(source_pts, grid_resolution, padding).to(device)
    target = torch.from_numpy(target_pts).float().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_iters, eta_min=lr * 0.01)
    best_loss, best_state, no_improve = float('inf'), None, 0
    for _ in tqdm(range(num_iters), desc='    CPA', leave=False, disable=not verbose):
        opt.zero_grad()
        loss = chamfer_distance(model(), target) + lambda_smooth * model.smoothness_loss()
        loss.backward()
        opt.step()
        sched.step()
        if loss.item() < best_loss:
            best_loss, no_improve = loss.item(), 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        if no_improve > early_stop_patience:
            break
    if best_state:
        model.load_state_dict(best_state)
    with torch.no_grad():
        return model().cpu().numpy()


@torch.no_grad()
def nearest_neighbor_assignment(deformed_src, target_pts, device='cuda'):
    """Index of the nearest target point for every deformed source point (paper Eq. 12)."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    d = torch.from_numpy(deformed_src).float().to(device)
    t = torch.from_numpy(target_pts).float().to(device)
    return torch.cdist(d, t).argmin(dim=1).cpu().numpy()
