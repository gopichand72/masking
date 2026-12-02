"""
gpu_inpaint.py  -  GPU (PyTorch/CUDA) replacement for inpaint_neat() in seg_v10_v4.py

What it does (per defect cluster, on a small crop only):
  1. mask -> dilate by `inpaint_grow`
  2. halo growth: pixels next to the hole that are darker than the interpolated background are added
  3. fill, two modes blended by distance to the lens rim:
       - 2-D multi-scale "push-pull" fill (deep inside the lens / far from the rim)
       - polar fill near the rim: crop is unrolled to (rho, theta) with grid_sample, holes are linearly
         interpolated ALONG the rim, then mapped back (so the rim line continues as a line)
  4. radial rim-shading is subtracted before / added after the fill
  5. sensor grain is re-created, feathered blend into the original

NOT ported from the CPU version (quality / speed trade-off):
  - rim-line tracking (the wobble of the real rim vs. the fitted circle)
  - "clone" (transplanting real texture from a clean stretch + Poisson blend); replaced by synthetic grain

Usage: see inpaint_gpu() at the bottom.
"""
import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F

_DEV = None
POLAR_RHO_SMOOTH = False   # True = extra smoothing across the rim direction away from the rim line (removes rim-parallel streaks, but may soften real structure)


def device():
    global _DEV
    if _DEV is None:
        _DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEV


# ---------------------------------------------------------------- small tensor helpers
def _gk(sigma, dev):
    r = max(1, int(3 * sigma + 0.5))
    t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / max(sigma, 1e-3)) ** 2)
    return k / k.sum(), r


def blur(x, st, sr=None):
    """separable gaussian on (1,C,H,W); st = sigma along W (theta), sr = sigma along H (default = st)."""
    sr = st if sr is None else sr
    C = x.shape[1]
    dev = x.device
    if st > 0:
        k, r = _gk(st, dev)
        x = F.pad(x, (r, r, 0, 0), mode="replicate")
        x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    if sr > 0:
        k, r = _gk(sr, dev)
        x = F.pad(x, (0, 0, r, r), mode="replicate")
        x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return x


def blur_norm(x, v, st, sr=None):
    num = blur(x * v, st, sr)
    den = blur(v, st, sr)
    return num / den.clamp_min(1e-4), den


def dilate(m, k):
    """m: float (1,1,H,W) 0/1, square structuring element of odd size k"""
    if k <= 1:
        return m
    return F.max_pool2d(m, k, 1, k // 2)


def pushpull(x, v, levels=9):
    """multi-scale fill of the invalid area (v==0) of x (1,C,H,W); smooth, fully GPU."""
    nums, dens = [x * v], [v]
    while len(nums) < levels and min(nums[-1].shape[-2:]) > 2:
        nums.append(F.avg_pool2d(nums[-1], 2, 2, ceil_mode=True))
        dens.append(F.avg_pool2d(dens[-1], 2, 2, ceil_mode=True))
    filled = nums[-1] / dens[-1].clamp_min(1e-6)
    for l in range(len(nums) - 2, -1, -1):
        up = F.interpolate(filled, size=nums[l].shape[-2:], mode="bilinear", align_corners=False)
        conf = dens[l].clamp(0, 1)
        own = nums[l] / dens[l].clamp_min(1e-6)
        filled = conf * own + (1 - conf) * up
    filled = blur(filled, 2.0)
    return torch.where(v > 0.5, x, filled)


def mad_sd(t, default=2.0):
    t = t.reshape(-1)
    if t.numel() < 200:
        return default
    med = t.median()
    return max(1.4826 * float((t - med).abs().median()), 0.5)


def radial_offset(plane, rr, valid, rim_zone, rim_band):
    """numpy, crop-sized. Same logic as the CPU _radial_offset (vectorised)."""
    sel = valid & (rr >= -rim_zone) & (rr <= rim_band)
    nb = int(rim_zone + rim_band + 1)
    if sel.sum() < 500:
        return np.zeros(plane.shape, np.float32)
    b = np.round(rr[sel]).astype(np.int64) + rim_zone
    v = plane[sel]
    order = np.argsort(b, kind="stable")
    bs, vs = b[order], v[order]
    edges = np.searchsorted(bs, np.arange(nb + 1))
    prof = np.full(nb, np.nan)
    for i in range(nb):
        seg = vs[edges[i]:edges[i + 1]]
        if seg.size >= 30:
            prof[i] = np.median(seg)
    good = ~np.isnan(prof)
    if good.sum() < 5:
        return np.zeros(plane.shape, np.float32)
    xs = np.arange(nb)
    prof = np.interp(xs, xs[good], prof[good])
    prof = prof - prof[:5].mean()
    inside = (rr >= -rim_zone) & (rr <= rim_band)
    off = np.zeros(plane.shape, np.float32)
    bi = np.clip(np.round(rr[inside]).astype(int) + rim_zone, 0, nb - 1)
    taper = np.clip((rr[inside] + rim_zone) / 10.0, 0, 1)
    off[inside] = (prof[bi] * taper).astype(np.float32)
    return off


# ---------------------------------------------------------------- polar fill (near the rim)
def interp_rows(S, valid):
    """S (1,C,Nr,Nt), valid (1,1,Nr,Nt) bool: linear interpolation along the last axis across invalid runs."""
    dev = S.device
    Nt = S.shape[-1]
    idx = torch.arange(Nt, device=dev).view(1, 1, 1, Nt).expand_as(valid)
    left = torch.where(valid, idx, torch.full_like(idx, -1)).cummax(3).values
    lf = torch.where(valid.flip(3), idx, torch.full_like(idx, -1)).cummax(3).values
    right = (Nt - 1 - lf).flip(3)
    right = torch.where(lf.flip(3) < 0, torch.full_like(right, -1), right)
    has_l, has_r = left >= 0, right >= 0
    left_c = torch.where(has_l, left, right.clamp_min(0))
    right_c = torch.where(has_r, right, left.clamp_min(0))
    C = S.shape[1]
    vl = S.gather(3, left_c.clamp(0, Nt - 1).expand(-1, C, -1, -1))
    vr = S.gather(3, right_c.clamp(0, Nt - 1).expand(-1, C, -1, -1))
    span = (right_c - left_c).clamp_min(1).float()
    t = torch.where((has_l & has_r), (idx - left_c).float() / span, torch.zeros_like(span))
    out = vl * (1 - t) + vr * t
    ok = has_l | has_r
    return out, ok


class Polar:
    def __init__(self, circle, hole_ys, hole_xs, pad, rho_lo, rho_hi, shape, dev):
        self.cx, self.cy, self.r = circle
        self.H, self.W = shape
        dx, dy = hole_xs - self.cx, hole_ys - self.cy
        th = np.arctan2(dy, dx)
        self.phi = math.atan2(np.sin(th).mean(), np.cos(th).mean())
        d = np.arctan2(np.sin(th - self.phi), np.cos(th - self.phi))
        rho = np.hypot(dx, dy) - self.r
        self.rho0 = int(max(rho.min() - pad, rho_lo))
        self.rho1 = int(min(rho.max() + pad, rho_hi))
        self.Nr = self.rho1 - self.rho0 + 1
        self.d0 = float(d.min() - pad / self.r)
        self.Nt = int(min(math.ceil((d.max() - d.min()) * self.r + 2 * pad) + 1, 2 * math.pi * self.r))
        j = torch.arange(self.Nt, device=dev, dtype=torch.float32)
        i = torch.arange(self.Nr, device=dev, dtype=torch.float32)
        th_g = self.phi + self.d0 + j / self.r                       # (Nt)
        rad = self.r + self.rho0 + i                                 # (Nr)
        X = self.cx + rad[:, None] * torch.cos(th_g)[None, :]
        Y = self.cy + rad[:, None] * torch.sin(th_g)[None, :]
        self.X, self.Y = X, Y

    def sample(self, full_hwc, region_f, y0, x0):
        """strip of the image (1,C,Nr,Nt) and of the hole mask (bool 1,1,Nr,Nt). Only the bounding box of the
        strip is converted to float, never the whole image."""
        bx0 = int(max(math.floor(float(self.X.min())) - 1, 0)); bx1 = int(min(math.ceil(float(self.X.max())) + 2, self.W))
        by0 = int(max(math.floor(float(self.Y.min())) - 1, 0)); by1 = int(min(math.ceil(float(self.Y.max())) + 2, self.H))
        sh, sw = by1 - by0, bx1 - bx0
        sub = full_hwc[by0:by1, bx0:bx1].permute(2, 0, 1)[None].float()
        rsub = torch.zeros((1, 1, sh, sw), device=sub.device)
        rh, rw = region_f.shape[-2:]
        oy0, oy1, ox0, ox1 = max(y0, by0), min(y0 + rh, by1), max(x0, bx0), min(x0 + rw, bx1)
        if oy1 > oy0 and ox1 > ox0:
            rsub[:, :, oy0 - by0:oy1 - by0, ox0 - bx0:ox1 - bx0] = region_f[:, :, oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]
        grid = torch.stack([2 * (self.X - bx0) / max(sw - 1, 1) - 1, 2 * (self.Y - by0) / max(sh - 1, 1) - 1], -1)[None]
        S = F.grid_sample(sub, grid, mode="bilinear", padding_mode="border", align_corners=True)
        Hs = F.grid_sample(rsub, grid, mode="bilinear", padding_mode="border", align_corners=True) > 0.3
        return S, Hs

    def back_grid(self, ys, xs, dev):            # crop pixel coords (global) -> grid for sampling the strip
        dx, dy = xs - self.cx, ys - self.cy
        th = torch.atan2(dy, dx)
        d = torch.atan2(torch.sin(th - self.phi), torch.cos(th - self.phi)) - self.d0
        u = d * self.r
        v = torch.hypot(dx, dy) - self.r - self.rho0
        g = torch.stack([2 * u / max(self.Nt - 1, 1) - 1, 2 * v / max(self.Nr - 1, 1) - 1], -1)[None]
        return g, u


def clone_fill(flat, valid, region, ring_w):
    """Fill the hole with a shifted copy of nearby REAL texture (dark print dots etc.), then correct the
    low frequencies so it joins seamlessly. Returns None when the surroundings are flat (smooth fill is fine)
    or no clean source area exists."""
    h, w = flat.shape[-2:]
    ys, xs = torch.nonzero(region[0, 0], as_tuple=True)
    if ys.numel() == 0:
        return None
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    bh, bw = y1 - y0 + 1, x1 - x0 + 1
    lum = flat.mean(1, keepdim=True)
    ringm = (dilate(region.float(), 2 * ring_w + 1) > 0.5) & ~region
    if int(ringm.sum()) < 100 or float(lum[ringm].std()) < 6.0:
        return None
    ls = blur(lum, 1.0)
    gap = 2 * ring_w
    n_reg = float(region.sum())
    best, best_sc = None, None
    for k in (1.0, 1.6):
        for uy, ux in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            dy, dx = int(round(uy * (bh + gap) * k)), int(round(ux * (bw + gap) * k))
            if y0 - dy < 0 or y1 - dy >= h or x0 - dx < 0 or x1 - dx >= w:   # source box must lie inside the crop
                continue
            sv = torch.roll(valid, (dy, dx), (2, 3))
            if float((sv * region.float()).sum()) / n_reg < 0.995:           # source must be clean
                continue
            sc = float((torch.roll(ls, (dy, dx), (2, 3))[ringm] - ls[ringm]).abs().mean())
            if best_sc is None or sc < best_sc:
                best, best_sc = (dy, dx), sc
    if best is None:
        return None
    src = torch.roll(flat, best, (2, 3))
    vd = valid * torch.roll(valid, best, (2, 3))
    delta = pushpull(flat - src, vd)
    return src + delta


# ---------------------------------------------------------------- the inpainter
@torch.no_grad()
def inpaint_gpu(color, mask, circle=None, px_scale=1.0, p=None, seed=0):
    """
    color : HxWx3 (or HxW) uint8 numpy      mask : HxW bool/uint8 numpy (defect + text-to-inpaint)
    circle: (cx, cy, r) in ORIGINAL pixels or None     px_scale: original px per 2048-working px
    p     : Params (uses the inpaint_* fields)
    returns (clean uint8 numpy, region bool numpy)   -- same contract as inpaint_neat(..., return_hole=True)
    """
    dev = device()
    arr = np.ascontiguousarray(color)
    gray = arr.ndim == 2
    if gray:
        arr = arr[..., None]
    H, W, C = arr.shape
    s = float(px_scale)
    Pm = lambda v: int(round(v * s))
    grow, feather, rim_band = Pm(p.inpaint_grow), Pm(p.inpaint_feather), max(1, Pm(p.inpaint_rim_band))
    rim_zone, margin = max(5, Pm(p.inpaint_rim_zone)), max(20, Pm(p.inpaint_margin))
    halo_ring, halo_iters, halo_k = max(2, Pm(5)), int(p.inpaint_halo_iters), float(p.inpaint_halo_k)
    polar_in, polar_out, ramp = Pm(p.inpaint_polar_in), Pm(p.inpaint_polar_out), max(1, Pm(30))
    sig_t, sig_r = max(2.0, 6.0 * s), max(0.8, 0.4 * s)
    sig_r_far, fade = max(2.0, 2.5 * s), max(rim_band, 4.0 * s)

    m = np.asarray(mask) > 0
    out = arr.copy()
    region_full = np.zeros((H, W), bool)
    if not m.any():
        return (out[..., 0] if gray else out), region_full

    full = torch.from_numpy(arr).to(dev)                                                 # (H,W,C) uint8, stays uint8
    gen = torch.Generator(device=dev).manual_seed(seed)

    # ---- crops: bbox of every component + margin, overlapping boxes merged
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        boxes.append([max(x - margin, 0), max(y - margin, 0), min(x + w + margin, W), min(y + h + margin, H)])
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(j)
                    merged = True
                    break
            if merged:
                break

    for (x0, y0, x1, y1) in boxes:
        h, w = y1 - y0, x1 - x0
        crop = full[y0:y1, x0:x1].permute(2, 0, 1)[None].float().contiguous()
        lum = crop.mean(1, keepdim=True)
        hole = torch.from_numpy(m[y0:y1, x0:x1].astype(np.float32)).to(dev)[None, None]
        if grow > 0:
            hole = dilate(hole, 2 * grow + 1)

        rr_np = rr = None
        if circle is not None:
            cx, cy, r = circle
            gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            rr_np = (np.hypot(gx - cx, gy - cy) - r).astype(np.float32)
            rr = torch.from_numpy(rr_np).to(dev)[None, None]

        # ---- radial rim-shading profile (per channel), measured on pixels that are not hole
        off = torch.zeros_like(crop)
        if circle is not None and p.inpaint_flatten:
            vnp = (hole[0, 0] < 0.5).cpu().numpy()
            crop_np = crop[0].cpu().numpy()
            off = torch.from_numpy(np.stack([radial_offset(crop_np[c], rr_np, vnp, rim_zone, rim_band)
                                             for c in range(C)])).to(dev)[None]
        flat = crop - off
        lflat = flat.mean(1, keepdim=True)

        # ---- halo growth (soft tail of the defect that the tight mask leaves)
        if p.inpaint_halo and halo_iters > 0:
            valid = 1 - hole
            ring = (dilate(hole, 2 * 20 + 1) > 0.5) & (valid > 0.5)
            hp = lflat - blur(lflat, 1.5)
            sd = mad_sd(hp[ring]) if ring.any() else 2.0
            keep_out = (rr.abs() <= rim_band) if rr is not None else torch.zeros_like(hole, dtype=torch.bool)
            for _ in range(halo_iters):
                valid = 1 - hole
                if valid.sum() < 50:
                    break
                fl = pushpull(lflat, valid)
                cand = (dilate(hole, 2 * halo_ring + 1) > 0.5) & (hole < 0.5) & ~keep_out
                add = cand & ((fl - lflat) > halo_k * sd)
                if not add.any():
                    break
                hole = torch.where(add, torch.ones_like(hole), hole)

        # ---- feather -> alpha, region
        if feather > 0:
            alpha = (blur(hole, max(feather / 2.0, 0.5)) * 2.0).clamp(0, 1)
        else:
            alpha = torch.zeros_like(hole)
        alpha = torch.where(hole > 0.5, torch.ones_like(alpha), alpha)
        region = alpha > 0.01
        valid = (~region).float()
        if valid.sum() < 50:
            continue

        # ---- 2-D fill (flattened) + grain
        fill2d = pushpull(flat, valid)
        cloned = clone_fill(flat, valid, region, max(4, Pm(8))) if getattr(p, "inpaint_clone", True) else None
        if cloned is not None:
            fill2d = cloned
        elif p.inpaint_noise and p.inpaint_noise_gain > 0:
            ring = (dilate(region.float(), 2 * 25 + 1) > 0.5) & ~region
            if ring.sum() > 100:
                hpc = flat - blur(flat, 1.5)
                sd_c = torch.stack([torch.tensor(mad_sd(hpc[0, c][ring[0, 0]]), device=dev) for c in range(C)]).view(1, C, 1, 1)
                nz = blur(torch.randn((1, C, h, w), device=dev, generator=gen), 0.7)
                nz = nz / nz.flatten(2).std(dim=2).view(1, C, 1, 1).clamp_min(1e-6)
                fill2d = fill2d + nz * sd_c * float(p.inpaint_noise_gain)
        res = fill2d + off

        # ---- polar fill near the rim
        if circle is not None and p.inpaint_polar and polar_in + polar_out > 20:
            ys, xs = np.nonzero(region[0, 0].cpu().numpy())
            rr_h = rr_np[ys, xs]
            if (rr_h > -polar_in).any() and (rr_h < polar_out).any():
                padp = halo_ring * halo_iters + int(3 * sig_r) + feather + ramp + 12
                P = Polar(circle, (ys + y0).astype(np.float64), (xs + x0).astype(np.float64), padp,
                          -polar_in, polar_out, (H, W), dev)
                if P.Nr >= 6 and P.Nt >= 6:
                    S, Hs = P.sample(full, region.float(), y0, x0)
                    vs = (~Hs).float()
                    Ss, _ = blur_norm(S, vs, sig_t, sig_r)              # sharp across the rim line
                    F1, ok = interp_rows(Ss, ~Hs)
                    F1 = torch.where(ok, F1, Ss)
                    if POLAR_RHO_SMOOTH:                                # smooth away from the rim line (no rim-parallel streaks)
                        Ss2, _ = blur_norm(S, vs, sig_t, sig_r_far)
                        F2, _ = interp_rows(Ss2, ~Hs)
                        F2 = torch.where(ok, F2, Ss2)
                        rho_i = (P.rho0 + torch.arange(P.Nr, device=dev, dtype=torch.float32)).abs().view(1, 1, -1, 1)
                        w_line = (1.0 - (rho_i - rim_band) / fade).clamp(0, 1)
                        F_row = w_line * F1 + (1 - w_line) * F2
                    else:
                        F_row = F1
                    if p.inpaint_grain > 0 and p.inpaint_noise:
                        hps = S - blur(S, 1.5)
                        sdp = torch.stack([torch.tensor(mad_sd(hps[0, c][(~Hs)[0, 0]]), device=dev) for c in range(C)]).view(1, C, 1, 1)
                        nzp = blur(torch.randn(S.shape, device=dev, generator=gen), 0.7)
                        nzp = nzp / nzp.flatten(2).std(dim=2).view(1, C, 1, 1).clamp_min(1e-6)
                        F_row = F_row + nzp * sdp * float(p.inpaint_noise_gain)
                    Fs = torch.where(Hs, F_row, S)
                    gy_t, gx_t = torch.meshgrid(torch.arange(y0, y1, device=dev, dtype=torch.float32),
                                                torch.arange(x0, x1, device=dev, dtype=torch.float32), indexing="ij")
                    g, u = P.back_grid(gy_t, gx_t, dev)
                    pval = F.grid_sample(Fs, g, mode="bilinear", padding_mode="border", align_corners=True)
                    lo_b, hi_b = max(-polar_in, P.rho0 + 3), min(polar_out, P.rho1 - 3)
                    wp = ((torch.minimum(rr - lo_b, hi_b - rr)) / float(ramp)).clamp(0, 1)
                    wp = wp * ((u[None, None] > 2) & (u[None, None] < P.Nt - 3)).float()
                    res = wp * pval + (1 - wp) * res

        final = torch.where(region, crop * (1 - alpha) + res * alpha, crop)
        final = final.clamp(0, 255).round().to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
        reg_np = region[0, 0].cpu().numpy()
        sub = out[y0:y1, x0:x1]
        sub[reg_np] = final[reg_np]
        region_full[y0:y1, x0:x1] |= reg_np

    return (out[..., 0] if gray else out), region_full