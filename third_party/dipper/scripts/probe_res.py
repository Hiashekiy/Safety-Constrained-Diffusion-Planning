from PIL import Image
import numpy as np, glob
d = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj"
p = sorted(glob.glob(d + r"\\maze_occu_*.png"))[0]
im = Image.open(p); a = np.asarray(im)
print("file", p, "size", im.size, "dtype", a.dtype, "uniq", np.unique(a)[:5])
t = sorted(glob.glob(d + r"\\maze_*_traj_*.npy"))[0]
xy = np.load(t)
print("traj", t.split("\\")[-1], xy.shape, "min", np.round(xy.min(1),2), "max", np.round(xy.max(1),2))
