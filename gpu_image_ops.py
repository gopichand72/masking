"""
gpu_image_ops.py - GPU building blocks for seg_v12 (drop-in replacements, same signatures / same results as OpenCV):
  dilate / erode / morphologyEx   exact (any kernel whose rows are contiguous runs, e.g. ellipse / rect), done on the GPU
                                   for big images, OpenCV for small crops
  ransac_best                     all RANSAC hypotheses scored on the GPU at once
  label                           cv2 connected components (much faster than skimage.label)
  solidity                        cheap replacement for regionprops(...).solidity (no skimage convex_hull_image)
"""
import numpy as np
import cv2

try:
    import torch
    import torch.nn.functional as F
    _CUDA = torch.cuda.is_available()
    _DEV = torch.device("cuda") if _CUDA else None
except Exception:                       # torch missing -> everything falls back to OpenCV
    torch = None
    _CUDA = False

MIN_PIXELS = 300_000                    # smaller images stay on the CPU (transfer would cost more than it saves)
MIN_KERNEL = 7
_span_cache = {}


def _spans(kernel):
    """kernel -> {(dx0, dx1): [dy, ...]} (rows must be contiguous runs, anchor = centre) or None"""
    key = (kernel.shape, kernel.tobytes())
    if key in _span_cache:
        return _span_cache[key]
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2
    groups, ok = {}, True
    for y in range(kh):
        nz = np.nonzero(kernel[y])[0]
        if nz.size == 0:
            continue
        if nz[-1] - nz[0] + 1 != nz.size:
            ok = False
            break
        groups.setdefault((int(nz[0] - ax), int(nz[-1] - ax)), []).append(y - ay)
    _span_cache[key] = groups if ok else None
    return _span_cache[key]


def _gpu_dilate_pyr(x, groups):
    """x: (1,1,H,W) float32 cuda. Exact max over the structuring element.
    The element is a stack of horizontal runs; every run's max is read from ONE shared 'doubling pyramid'
    (window 1,2,4,8,.. built once), so the cost no longer grows with the kernel width."""
    H, W = x.shape[-2:]
    ry = max(abs(dy) for g in groups.values() for dy in g)
    rx = max(max(abs(a), abs(b)) for a, b in groups)
    xp = F.pad(x, (rx, rx, ry, ry), value=float("-inf"))
    max_L = max(b - a + 1 for a, b in groups)
    pyr = [xp]                                           # pyr[k][..., i] = max of xp[..., i : i + 2**k]
    k = 0
    while (2 << k) <= max_L:
        p_ = pyr[k]
        pyr.append(torch.maximum(p_[..., : p_.shape[-1] - (1 << k)], p_[..., (1 << k):]))
        k += 1
    out = None
    for (dx0, dx1), dys in groups.items():
        L = dx1 - dx0 + 1
        k = L.bit_length() - 1                           # floor(log2 L)
        m = pyr[k]
        n_out = xp.shape[-1] - L + 1
        hp = torch.maximum(m[..., :n_out], m[..., L - (1 << k): L - (1 << k) + n_out])
        hp = hp[..., rx + dx0: rx + dx0 + W]
        for dy in dys:
            sl = hp[:, :, ry + dy: ry + dy + H, :]
            out = sl if out is None else torch.maximum(out, sl)
    return out


def _gpu_dilate_pool(x, groups):
    """x: (1,1,H,W) float32 cuda. max over the structuring element (row-run decomposition, one max-pool per run width)."""
    H, W = x.shape[-2:]
    ry = max(abs(dy) for g in groups.values() for dy in g)
    rx = max(max(abs(a), abs(b)) for a, b in groups)
    xp = F.pad(x, (rx, rx, ry, ry), value=float("-inf"))
    out = None
    for (dx0, dx1), dys in groups.items():
        L = dx1 - dx0 + 1
        hp = F.max_pool2d(xp, (1, L), 1)[..., rx + dx0: rx + dx0 + W]
        for dy in dys:
            sl = hp[:, :, ry + dy: ry + dy + H, :]
            out = sl if out is None else torch.maximum(out, sl)
        del hp
    return out


USE_PYRAMID_DILATE = False              # True = faster doubling-pyramid algorithm (exact in tests); False = the original max-pool one


def _gpu_dilate(x, groups):
    return _gpu_dilate_pyr(x, groups) if USE_PYRAMID_DILATE else _gpu_dilate_pool(x, groups)


def _use_gpu(img, kernel):
    return (_CUDA and img.ndim == 2 and img.size >= MIN_PIXELS and min(kernel.shape) >= MIN_KERNEL
            and img.dtype in (np.uint8, np.float32) and _spans(kernel) is not None)


def _run(img, kernel, ops):
    """ops: list of 'd'/'e' applied in order, on the GPU"""
    groups = _spans(kernel)
    t = torch.from_numpy(np.ascontiguousarray(img)).to(_DEV).float()[None, None]
    for o in ops:
        if o == "d":
            t = _gpu_dilate(t, groups)
        else:
            t = -_gpu_dilate(-t, groups)
    return t


def _back(t, dtype):
    o = t[0, 0]
    if dtype == np.uint8:
        o = o.round().clamp(0, 255).to(torch.uint8)
    return o.cpu().numpy()


def dilate(img, kernel):
    if _use_gpu(img, kernel):
        return _back(_run(img, kernel, "d"), img.dtype)
    return cv2.dilate(img, kernel)


def erode(img, kernel):
    if _use_gpu(img, kernel):
        return _back(_run(img, kernel, "e"), img.dtype)
    return cv2.erode(img, kernel)


def morphologyEx(img, op, kernel):
    if op in (cv2.MORPH_OPEN, cv2.MORPH_CLOSE, cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT) and _use_gpu(img, kernel):
        seq = {cv2.MORPH_OPEN: "ed", cv2.MORPH_CLOSE: "de", cv2.MORPH_TOPHAT: "ed", cv2.MORPH_BLACKHAT: "de"}[op]
        t = _run(img, kernel, seq)
        if op == cv2.MORPH_TOPHAT:
            t = torch.from_numpy(np.ascontiguousarray(img)).to(_DEV).float()[None, None] - t
        elif op == cv2.MORPH_BLACKHAT:
            t = t - torch.from_numpy(np.ascontiguousarray(img)).to(_DEV).float()[None, None]
        return _back(t, img.dtype)
    return cv2.morphologyEx(img, op, kernel)


# ------------------------------------------------------------------ RANSAC on the GPU
def ransac_best(pts, rmin, rmax, tol, iters, seed=0):
    """returns (cx, cy, r, n_inliers) of the best of `iters` 3-point circles, or None"""
    rng = np.random.default_rng(seed)
    pts = np.asarray(pts, np.float64)
    N = len(pts)
    idx = rng.integers(0, N, size=(iters, 3))
    mu = pts.mean(0)
    P = pts - mu
    a, b, c = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
    A11, A12 = 2 * (b[:, 0] - a[:, 0]), 2 * (b[:, 1] - a[:, 1])
    A21, A22 = 2 * (c[:, 0] - a[:, 0]), 2 * (c[:, 1] - a[:, 1])
    r1 = (b ** 2).sum(1) - (a ** 2).sum(1)
    r2 = (c ** 2).sum(1) - (a ** 2).sum(1)
    det = A11 * A22 - A12 * A21
    ok = np.abs(det) >= 1e-6
    det_s = np.where(ok, det, 1.0)
    cx = (r1 * A22 - A12 * r2) / det_s
    cy = (A11 * r2 - r1 * A21) / det_s
    r = np.hypot(a[:, 0] - cx, a[:, 1] - cy)
    ok &= (r >= rmin) & (r <= rmax)
    if not ok.any():
        return None
    cx, cy, r = cx[ok], cy[ok], r[ok]
    if _CUDA:
        px = torch.from_numpy(P[:, 0]).to(_DEV).float()[None]
        py = torch.from_numpy(P[:, 1]).to(_DEV).float()[None]
        C = torch.from_numpy(np.stack([cx, cy, r], 1)).to(_DEV).float()
        counts = []
        for i in range(0, len(C), 256):
            ch = C[i:i + 256]
            d = (torch.hypot(px - ch[:, 0:1], py - ch[:, 1:2]) - ch[:, 2:3]).abs() < tol
            counts.append(d.sum(1))
        counts = torch.cat(counts).cpu().numpy()
    else:
        counts = np.array([int((np.abs(np.hypot(P[:, 0] - x, P[:, 1] - y) - rr) < tol).sum()) for x, y, rr in zip(cx, cy, r)])
    j = int(np.argmax(counts))
    return float(cx[j] + mu[0]), float(cy[j] + mu[1]), float(r[j]), int(counts[j])


# ------------------------------------------------------------------ labelling / solidity
def label(x, connectivity=2):
    return cv2.connectedComponents(np.ascontiguousarray(x, dtype=np.uint8), connectivity=8)[1]


def solidity(r, thr=None):
    """area / area of convex hull. Fast OpenCV estimate; when `thr` is given and the estimate is within 0.06 of it,
    the exact skimage value is used instead, so accept/reject decisions are identical to the original."""
    v = getattr(r, "_sol_fast", None)
    if v is not None and (thr is None or abs(v - thr) > 0.06):
        return v
    if v is not None:
        return float(r.solidity)
    img = np.pad(np.ascontiguousarray(r.image, dtype=np.uint8), 1)
    area = int(img.sum())
    v = 1.0
    if area > 3:
        cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            hull = cv2.convexHull(np.vstack(cnts))
            buf = np.zeros_like(img)
            cv2.fillConvexPoly(buf, hull, 1)
            hull_area = int(buf.sum())
            if hull_area > 0:
                v = min(1.0, area / hull_area)
    try:
        r._sol_fast = v
    except Exception:
        pass
    if thr is not None and abs(v - thr) <= 0.06:
        return float(r.solidity)
    return v


def ring_band(H, W, circle, thr):
    """bool (H,W): |distance to the circle| <= thr  (GPU when available; no float64 full-image grids)"""
    cx, cy, r = circle
    if _CUDA:
        ys = torch.arange(H, device=_DEV, dtype=torch.float32)[:, None]
        xs = torch.arange(W, device=_DEV, dtype=torch.float32)[None, :]
        return ((torch.hypot(xs - cx, ys - cy) - r).abs() <= thr).cpu().numpy()
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    return np.abs(np.hypot(xx - cx, yy - cy) - r) <= thr


def build_fill_mask(mask, circle, px_scale, p, raw_ink, ell):
    """GPU version of steps 1-2 of inpaint_from_segmentation (rim bridge + text take-out), same logic as the CPU code.
    mask: HxW bool/uint8 numpy. returns (fill_mask bool numpy, text_ink_full bool numpy or None)"""
    H, W = mask.shape
    m = torch.from_numpy(np.ascontiguousarray(mask)).to(_DEV).to(torch.bool)
    fill = m.clone()

    def dil(t, k):
        return _gpu_dilate(t.float()[None, None], _spans(ell(k)))[0, 0] > 0.5

    if circle is not None and p.inpaint_rim_bridge > 0 and bool(fill.any()):
        cx, cy, r = circle
        b = max(1, int(round(p.inpaint_rim_bridge * px_scale)))
        ys = torch.arange(H, device=_DEV, dtype=torch.float32)[:, None]
        xs = torch.arange(W, device=_DEV, dtype=torch.float32)[None, :]
        band = (torch.hypot(xs - cx, ys - cy) - r).abs() <= (p.ring_margin + 4) * px_scale
        fill = fill | (dil(fill, 2 * b + 1) & band)
    text_ink = None
    if raw_ink is not None and raw_ink.any():
        ink = torch.from_numpy(np.ascontiguousarray(raw_ink, dtype=np.uint8)).to(_DEV)[None, None].float()
        ink = F.interpolate(ink, size=(H, W), mode="nearest")[0, 0] > 0.5
        near = dil(fill, 25)
        ink = dil(ink, 9)
        fill = fill | (ink & near)
        text_ink = ink.cpu().numpy()
    return fill.cpu().numpy(), text_ink