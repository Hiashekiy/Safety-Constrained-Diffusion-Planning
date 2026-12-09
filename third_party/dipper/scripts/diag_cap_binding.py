import sys, torch, numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\pathsafe_ellipse-3.0.0")
from ellipsenet.geometry.polytopes import build_polytopes
H = W = 160; res = 0.1
blocked = np.zeros((H, W), np.uint8)
c = np.array([8.0, 8.0])
for t in np.linspace(0, 2*np.pi, 60, endpoint=False):
    p = c + 2.2*np.array([np.cos(t), np.sin(t)])
    r0 = int(round(p[0]/res)); c0 = int(round(p[1]/res))
    blocked[c0-1:c0+1, r0-1:r0+1] = 1
bt = torch.as_tensor(blocked, dtype=torch.float32)
cen = torch.tensor([[c[0], c[1]]], dtype=torch.float32)
one = torch.tensor([1.0]); th = torch.zeros(1)
for mp in (4, 8, 16, None):
    p = build_polytopes(cen, one, one, th, bt, res, region_margin_m=0.02, max_planes=mp,
                        window_margin_m=3.0, refine=True)
    print("max_planes=%s -> n_planes=%d converged=%s" % (mp, int(p.n_planes[0]), bool(p.converged[0])))
