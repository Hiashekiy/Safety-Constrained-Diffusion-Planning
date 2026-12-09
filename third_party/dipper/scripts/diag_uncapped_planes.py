import sys, torch, numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\pathsafe_ellipse-3.0.0")
from ellipsenet.geometry.polytopes import build_polytopes, _vertex_hits

def naive_vertex_hits(A, b, blocked, res):
    P = A.shape[1]
    i, j = torch.triu_indices(P, P, offset=1)
    A1, A2 = A[:, i], A[:, j]
    b1, b2 = b[:, i], b[:, j]
    det = A1[..., 0] * A2[..., 1] - A1[..., 1] * A2[..., 0]
    ok = det.abs() > 1e-9
    ds = torch.where(ok, det, torch.ones_like(det))
    x = (b1 * A2[..., 1] - b2 * A1[..., 1]) / ds
    y = (A1[..., 0] * b2 - A2[..., 0] * b1) / ds
    pts = torch.stack([x, y], dim=-1)
    feas = ((pts @ A.transpose(1, 2)) <= (b[:, None, :] + 1e-6)).all(-1) & ok
    H, W = blocked.shape
    cols = torch.round(pts[..., 0] / res).long().clamp(0, W - 1)
    rows = torch.round(pts[..., 1] / res).long().clamp(0, H - 1)
    return ((blocked[rows, cols] > 0.5) & feas).any(dim=1)

# ---- ring of many small obstacles -> demands many facets
H = W = 160
res = 0.1
blocked = np.zeros((H, W), np.uint8)
c = np.array([8.0, 8.0])
for t in np.linspace(0, 2 * np.pi, 60, endpoint=False):
    p = c + 2.2 * np.array([np.cos(t), np.sin(t)])
    r0 = int(round(p[0] / res)); c0 = int(round(p[1] / res))
    blocked[c0 - 1:c0 + 1, r0 - 1:r0 + 1] = 1
bt = torch.as_tensor(blocked, dtype=torch.float32)
cen = torch.tensor([[c[0], c[1]]], dtype=torch.float32)
one = torch.tensor([1.0], dtype=torch.float32)
th = torch.zeros(1)
for mp in (16, 32, None):
    p = build_polytopes(cen, one, one, th, bt, res, region_margin_m=0.02,
                        max_planes=mp, window_margin_m=3.0, refine=True)
    print(f"max_planes={mp}: n_planes={int(p.n_planes[0])} converged={bool(p.converged[0])}")

# ---- vertex test: adjacent-pair vs brute force on random polygons
rng = np.random.default_rng(1)
N, P = 8, 40
blk = np.zeros((30, 30), np.uint8)
blk[5:12, 7:16] = 1
bt2 = torch.as_tensor(blk, dtype=torch.float32)
bad = 0
for trial in range(200):
    ang = np.sort(rng.uniform(0, 2 * np.pi, size=(N, P)))
    A = torch.as_tensor(np.stack([np.cos(ang), np.sin(ang)], axis=-1), dtype=torch.float32)
    b = torch.as_tensor(rng.uniform(0.2, 4.0, size=(N, P)), dtype=torch.float32)
    if not bool((naive_vertex_hits(A, b, bt2, 1.0) == _vertex_hits(A, b, bt2, 1.0)).all()):
        bad += 1
print("random trials where adjacent differs from brute force:", bad, "/ 200")
