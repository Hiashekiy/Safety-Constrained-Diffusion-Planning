import numpy as np


def generate_safe_regions_batch(points, counts, centres, p_mats, patch_size=128,
                                safety_margin=0.5):
    """Batched generate_safe_region: one greedy halfspace trim per sample.

    points (N,P,2) padded boundary pixels, counts (N,), centres (N,2), p_mats (N,2,2).
    -> (A (N,F,2), b (N,F), faces (N,)) where row n keeps faces[n] entries. The greedy
    order is the scalar one: a per-sample argsort of the quadratic distance, then one
    separating halfspace per obstacle pixel that is still on the region side.
    """
    points = np.asarray(points, dtype=np.float64)
    centres = np.asarray(centres, dtype=np.float64)
    p_mats = np.asarray(p_mats, dtype=np.float64)
    n, pmax, _ = points.shape
    counts = np.asarray(counts, dtype=np.int64)
    A = np.zeros((n, 4 + pmax, 2), dtype=np.float64)
    b = np.zeros((n, 4 + pmax), dtype=np.float64)
    A[:, 0:4] = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    b[:, 0:4] = np.array([patch_size - safety_margin, safety_margin,
                          patch_size - safety_margin, safety_margin])
    faces = np.full(n, 4, dtype=np.int64)
    valid = counts > 0
    if not valid.any():
        return A[:, :4], b[:, :4], faces

    q = np.matmul(np.swapaxes(p_mats, -1, -2), p_mats)
    diffs = points - centres[:, None, :]
    dists = ((diffs @ q) * diffs).sum(axis=2)
    order = np.tile(np.arange(pmax, dtype=np.int64), (n, 1))
    for i in np.flatnonzero(valid):
        order[i, :counts[i]] = np.argsort(dists[i, :counts[i]])
    ordered = np.take_along_axis(points, order[..., None], axis=1)
    alive = (np.arange(pmax)[None, :] < counts[:, None]) & valid[:, None]
    rows_all = np.arange(n)

    for _ in range(4 + int(counts.max())):
        if not alive.any():
            break
        pick = alive.argmax(axis=1)
        usable = alive.any(axis=1)
        obs = ordered[rows_all, pick]
        normal = (q @ (obs - centres)[..., None])[..., 0]
        norm_n = np.sqrt((normal * normal).sum(axis=1))
        usable = usable & (norm_n > 1e-6)
        alive[rows_all, pick] = False
        if not usable.any():
            continue
        rows_u = rows_all[usable]
        unit = normal[usable] / norm_n[usable, None]
        sub = ordered[rows_u]
        dist = sub[..., 0] * unit[:, None, 0] + sub[..., 1] * unit[:, None, 1]
        b_val = (unit * obs[usable]).sum(axis=1) - safety_margin
        target = faces[usable]
        A[rows_u, target] = unit
        b[rows_u, target] = b_val
        faces[usable] += 1
        alive[rows_u] = alive[rows_u] & (dist <= (b_val + 1e-3)[:, None])

    width = int(faces.max())
    keep = np.arange(width)[None, :] < faces[:, None]
    return (np.where(keep[..., None], A[:, :width], 0.0),
            np.where(keep, b[:, :width], 0.0), faces)


def generate_safe_region(P, c, obs_points, patch_size=128, safety_margin=0.5):
    if obs_points is None or len(obs_points) == 0:
        A_arr = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
        b_arr = np.array([patch_size - safety_margin, safety_margin, patch_size - safety_margin, safety_margin], dtype=float)
        return A_arr, b_arr

    max_faces = len(obs_points)
    A_arr = np.zeros((4 + max_faces, 2))
    b_arr = np.zeros(4 + max_faces)

    A_arr[0:4] = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    b_arr[0:4] = [patch_size - safety_margin, safety_margin, patch_size - safety_margin, safety_margin]
    face_count = 4

    try:
        q_mat = P.T @ P
        diffs = obs_points - c
        dists = np.sum((diffs @ q_mat) * diffs, axis=1)

        active_obs = obs_points[np.argsort(dists)]
        while len(active_obs) > 0:
            obs = active_obs[0]
            normal = q_mat @ (obs - c)
            norm_n = np.linalg.norm(normal)

            if norm_n > 1e-6:
                normal = normal / norm_n
                A_arr[face_count] = normal
                b_val = np.dot(normal, obs) - safety_margin
                b_arr[face_count] = b_val
                face_count += 1

                distances = np.dot(active_obs[1:], normal)
                mask = distances <= b_val + 1e-3
                active_obs = active_obs[1:][mask]
            else:
                active_obs = active_obs[1:]

    except np.linalg.LinAlgError:
        pass

    return A_arr[:face_count], b_arr[:face_count]
