#!/usr/bin/env python3
"""
Segmentation of dark smears / tears / streaks on lens images (any resolution).

v2 changes (vs. previous version)
  * the thin lens circle (rim line) is found and an exclusion band around it is removed
  * the printed dot-pattern ring (large textured zone) is found and excluded completely
  * huge regions are rejected (--max-area), texture-like / net-like regions are rejected
  * masks are tightened to the dark core of each defect (--core-frac) instead of the faint halo
  * engraved text / dust / faint blotches rejected by darkness (--peak-min, --mean-min); black round particles rejected

v3: lens rim circle is validated (full dark circle required), so no-lens images no longer get a phantom
    exclusion band cutting through smears; no-lens images automatically use the --nolens-* profile.

INPUT can be a single image file OR a folder of images.
All px parameters refer to a fixed working resolution (--work-size, default 2048, longest side);
the mask is resized back to the original size.

Usage:
    python segment_defects.py -i image.bmp -o ./out
    python segment_defects.py -i ./folder -o ./out --recursive
    python segment_defects.py -i img.bmp -o ./out --save-debug        # also writes debug overlay
    python segment_defects.py --save-config params.json               # dump parameters template

Output:
    <out>/masks/<name>_mask.png            binary mask, full resolution (255 = defect)
    <out>/highlights/highlight_<name>.bmp  red tint + contour on the original
    <out>/debug/<name>_debug.jpg           (with --save-debug) excluded zones in colour
    <out>/summary.csv
"""
import argparse, csv, json, sys
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
import cv2
import numpy as np
from skimage.measure import label, regionprops

IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def P(default, help):
    return field(default=default, metadata={"help": help})


@dataclass
class Params:
    work_size: int = P(2048, "working resolution (longest side, px)")

    # background / vignette model
    pre_blur: float = P(2.0, "gaussian sigma before background estimation")
    bg_k: int = P(151, "background closing kernel; larger than the widest defect")
    bg_smooth: float = P(20.0, "gaussian sigma of the estimated background")
    norm_ref: float = P(150.0, "reference brightness for normalising darkness")
    norm_floor: float = P(60.0, "min background brightness used in normalisation")

    # usable field
    roi_thr: float = P(45.0, "min background brightness of the usable field")
    edge_margin: int = P(60, "ignore this many px inside the field edge / image border")

    # lens circle (thin rim line)
    ring_margin: int = P(14, "half-width (px) of the exclusion band around the lens circle")
    inside_only: int = P(0, "1 = only keep defects inside the lens circle")
    ring_min_cov: float = P(0.60, "a fitted circle is accepted as the lens rim only if this fraction of its circumference is a real dark line (real rim ~0.97-1.0, phantom circles on no-lens images ~0.1)")

    # printed dot-pattern ring
    pattern_area: int = P(250000, "a thin-line-detector blob bigger than this (px^2) is the dot pattern")
    pattern_pad: int = P(8, "extra px excluded around the dot pattern")

    # smear detection
    smear_blur: float = P(2.0, "gaussian sigma on the darkness map")
    low: float = P(11.0, "weak darkness threshold (hysteresis)")
    high: float = P(15.0, "strong darkness threshold (hysteresis)")
    core_frac: float = P(0.25, "keep pixels above this fraction of the region's peak darkness -> tight mask (0 = off)")
    close_k: int = P(9, "closing kernel joining parts of one defect (px)")

    # component filter
    min_area: int = P(500, "regions smaller than this (px^2) are dust / text specks and removed")
    streak_len: int = P(150, "...unless they are long thin streaks: major axis >= this (px)")
    streak_area: int = P(600, "...and area >= this (px^2)")
    max_area: int = P(60000, "max region area (px^2); bigger regions are rejected")
    min_len: int = P(35, "min major-axis length (px)")
    peak_min: float = P(70.0, "region must reach this smoothed darkness (real smears reach 75-120, dust / text / faint blotches stay lower)")
    mean_min: float = P(38.0, "mean darkness of the region must be at least this")
    particle_mean: float = P(85.0, "small regions (< particle_area) darker than this on average are solid black particles, not smears")
    particle_area: int = P(1500, "area limit used by particle_mean (px^2)")
    round_max_aspect: float = P(2.0, "small (< 1200 px^2) regions with aspect ratio (major/minor) below this are round dots and removed")
    # no-lens profile: used automatically when no valid lens rim circle is found
    nolens_peak_min: float = P(55.0, "no-lens images: peak darkness needed (faint, grey smears are lower contrast than on lens images)")
    nolens_mean_min: float = P(22.0, "no-lens images: mean darkness needed")
    nolens_min_area: int = P(1500, "no-lens images: min region area (px^2); a larger value keeps small dust out now that the darkness threshold is lower")
    nolens_core_frac: float = P(0.18, "no-lens images: softer core cut so the whole smear is kept, not only its dark half (0 = off)")
    min_solidity: float = P(0.35, "drop net-like / branchy regions")
    max_excl_frac: float = P(0.50, "drop a region if more than this fraction of its surroundings lies in the excluded ring / pattern zones (slivers cut by the exclusion)")


def add_param_args(ap):
    for f in fields(Params):
        ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=type(f.default), default=None,
                        help=f"{f.metadata['help']} (default {f.default})")


def build_params(args):
    vals = {f.name: f.default for f in fields(Params)}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        unknown = set(cfg) - set(vals)
        if unknown:
            sys.exit(f"Unknown parameter(s) in {args.config}: {', '.join(sorted(unknown))}")
        vals.update(cfg)
    for name in vals:
        v = getattr(args, name, None)
        if v is not None:
            vals[name] = v
    for f in fields(Params):
        vals[f.name] = type(f.default)(vals[f.name])
    return Params(**vals)


def read_image(p):
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img[..., :3]


def write_image(p, img, ext):
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(p))
    return ok


def collect_images(inp: Path, recursive: bool):
    if inp.is_file():
        if inp.suffix.lower() not in IMG_EXTS:
            sys.exit(f"Unsupported file type: {inp.suffix}")
        return [inp]
    if inp.is_dir():
        it = inp.rglob("*") if recursive else inp.iterdir()
        files = sorted(p for p in it if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not files:
            sys.exit(f"No images found in {inp}")
        return files
    sys.exit(f"Input not found: {inp}")


def ell(k):
    k = max(1, int(round(k)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


# --------------------------------------------------------------------------------------
def fit_circle(pts):
    """Least-squares circle through Nx2 points (x, y). Returns cx, cy, r."""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x ** 2 + y ** 2
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c[0], c[1], np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1.0))


def ransac_circle(pts, rmin, rmax, tol=5.0, iters=3000, seed=0):
    """RANSAC circle fit; returns (cx, cy, r) or None."""
    rng = np.random.default_rng(seed)
    if len(pts) > 30000:
        pts = pts[rng.choice(len(pts), 30000, replace=False)]
    pts = pts.astype(np.float64)
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        A = 2 * np.array([[b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]]])
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        rhs = np.array([b @ b - a @ a, c @ c - a @ a])
        cx, cy = np.linalg.solve(A, rhs)
        r = np.hypot(a[0] - cx, a[1] - cy)
        if not (rmin <= r <= rmax):
            continue
        n = int((np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < tol).sum())
        if n > best_n:
            best_n, best = n, (cx, cy, r)
    if best is None or best_n < 1000:
        return None
    cx, cy, r = best
    inl = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < tol * 1.5
    return fit_circle(pts[inl])


def find_ring_and_pattern(gb, bg, p: Params):
    """Thin-line detector -> (ring exclusion band, pattern exclusion zone, circle)."""
    H, W = gb.shape
    gbu = np.clip(gb, 0, 255).astype(np.uint8)
    bh = cv2.morphologyEx(gbu, cv2.MORPH_BLACKHAT, ell(21)).astype(np.float32) * (150 / np.maximum(bg, p.norm_floor))
    m = cv2.morphologyEx((bh > 6).astype(np.uint8), cv2.MORPH_CLOSE, ell(7))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = max(H, W)
    ring = np.zeros((H, W), np.uint8)
    pattern = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= p.pattern_area:    # big textured blob = dot pattern
            pattern[lab == i] = 1
    # lens circle: RANSAC on a thin-line skeleton-like map (works even if ring touches the pattern)
    line = (bh > 9).astype(np.uint8)
    crowd = cv2.blur(line.astype(np.float32), (41, 41))
    ys, xs = np.nonzero((line > 0) & (crowd < 0.55))          # thin isolated lines only (not the dot texture)
    circle = None
    if len(xs) > 3000:
        circle = ransac_circle(np.c_[xs, ys], 0.27 * big, 0.38 * big)
    if circle is not None:                                     # validate: a real rim is a (nearly) full dark circle
        cx, cy, r = circle
        th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        hit = np.zeros(360, bool)
        for dr in range(-6, 7, 2):
            xi = np.round(cx + (r + dr) * np.cos(th)).astype(int)
            yi = np.round(cy + (r + dr) * np.sin(th)).astype(int)
            okp = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            hit[okp] |= line[yi[okp], xi[okp]] > 0
        if hit.mean() < p.ring_min_cov:
            circle = None
    if circle is not None:
        cx, cy, r = circle
        cv2.circle(ring, (int(round(cx)), int(round(cy))), int(round(r)), 1, thickness=2 * int(p.ring_margin))
    if pattern.any():
        pattern = cv2.morphologyEx(pattern, cv2.MORPH_CLOSE, ell(61))
        pattern = cv2.dilate(pattern, ell(2 * p.pattern_pad))
    return ring, pattern, circle


def segment(g_full, p: Params, return_debug=False):
    H, W = g_full.shape
    s = p.work_size / max(H, W)
    g = cv2.resize(g_full, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)

    pad = int(p.bg_k)
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    gb = cv2.GaussianBlur(gp, (0, 0), p.pre_blur)
    bg = cv2.morphologyEx(gb, cv2.MORPH_CLOSE, ell(p.bg_k))
    bg = cv2.GaussianBlur(bg, (0, 0), p.bg_smooth).astype(np.float32)
    gb = gb[pad:-pad, pad:-pad].astype(np.float32)
    bg = bg[pad:-pad, pad:-pad]

    fm = (bg > p.roi_thr).astype(np.uint8)
    fm[0, :] = fm[-1, :] = 0; fm[:, 0] = fm[:, -1] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(fm)
    if n < 2:
        out = np.zeros((H, W), np.uint8)
        return (out, {}) if return_debug else out
    fm = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cn, _ = cv2.findContours(fm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fm = np.zeros_like(fm); cv2.drawContours(fm, cn, -1, 1, -1)
    dist = cv2.distanceTransform(fm, cv2.DIST_L2, 5)
    inner = dist > p.edge_margin

    ring, pattern, circle = find_ring_and_pattern(gb, bg, p)
    excl = (ring > 0) | (pattern > 0)
    if p.inside_only and circle is not None:
        yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
        excl |= ((xx - circle[0]) ** 2 + (yy - circle[1]) ** 2) > circle[2] ** 2
    valid = inner & ~excl
    lens_mode = circle is not None or bool(pattern.any())
    peak_min, mean_min, core_frac, min_area = (p.peak_min, p.mean_min, p.core_frac, p.min_area) if lens_mode else \
        (p.nolens_peak_min, p.nolens_mean_min, p.nolens_core_frac, p.nolens_min_area)

    d = np.clip(bg - gb, 0, None) * (p.norm_ref / np.maximum(bg, p.norm_floor))
    d[~valid] = 0
    ds = cv2.GaussianBlur(d, (0, 0), p.smear_blur)
    ds[~valid] = 0

    # hysteresis
    weak = (ds > p.low).astype(np.uint8)
    _, wl = cv2.connectedComponents(weak)
    ids = np.unique(wl[ds > p.high]); ids = ids[ids > 0]
    m = np.isin(wl, ids).astype(np.uint8)

    # tighten each region to its dark core
    if core_frac > 0:
        lab0 = label(m)
        tight = np.zeros_like(m)
        for r in regionprops(lab0, intensity_image=ds):
            sl = r.slice
            reg = (lab0[sl] == r.label)
            thr = max(p.low, core_frac * r.intensity_max)
            tight[sl][reg & (ds[sl] > thr)] = 1
        m = tight
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(p.close_k))
    m[~valid] = 0

    lab = label(m); out = np.zeros_like(m)
    for r in regionprops(lab, intensity_image=ds):
        if r.area > p.max_area or r.axis_major_length < p.min_len:
            continue
        if r.area < min_area and not (r.axis_major_length >= p.streak_len and r.area >= p.streak_area):
            continue
        if r.intensity_max < peak_min or r.intensity_mean < mean_min or r.solidity < p.min_solidity:
            continue
        if r.area < p.particle_area and r.intensity_mean > p.particle_mean:
            continue                                    # solid black particle
        if r.area < 1200 and r.axis_major_length / max(r.axis_minor_length, 1) < p.round_max_aspect:
            continue                                    # round dot
        sl = r.slice
        reg = lab[sl] == r.label
        if r.area < 5000 and r.euler_number < 1:
            continue                                    # hollow ring (air bubble), not a smear
        halo = cv2.dilate(reg.astype(np.uint8), ell(31)) > 0
        if excl[sl][halo].mean() > p.max_excl_frac:
            continue
        out[sl][reg] = 1
    out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
    if return_debug:
        return out, dict(ring=ring, pattern=pattern, circle=circle, scale=s, valid=valid, ds=ds, excl=excl, lens_mode=lens_mode)
    return out


def highlight(color, mask, alpha=0.4):
    ov = color.copy()
    ov[mask > 0] = (0, 0, 255)
    out = cv2.addWeighted(ov, alpha, color, 1 - alpha, 0)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 0, 255), max(2, color.shape[0] // 1500))
    return out


def debug_image(color, mask, dbg):
    H, W = mask.shape
    out = highlight(color, mask)
    for key, col in (("ring", (255, 128, 0)), ("pattern", (0, 200, 0))):
        z = cv2.resize(dbg[key], (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col, max(2, H // 1000))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", default=r"C:\Users\EmageVision\Downloads\ST48_WorkonContamination\ST48_WorkonContamination\without lens", help="a single image file OR a folder containing images")
    ap.add_argument("-o", "--output", default="./results_v5check", help="folder for results")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--highlight-ext", default=".bmp", choices=[".bmp", ".jpg", ".png"])
    ap.add_argument("--save-debug", action="store_true", help="write debug overlay showing excluded ring/pattern zones")
    ap.add_argument("--config", help="JSON file with parameter values")
    ap.add_argument("--save-config", help="write the effective parameters to this JSON file and exit")
    add_param_args(ap.add_argument_group("sensitivity / size parameters"))
    a = ap.parse_args()

    params = build_params(a)
    if a.save_config:
        with open(a.save_config, "w", encoding="utf-8") as fh:
            json.dump(asdict(params), fh, indent=2)
        print(f"Parameters written to {a.save_config}")
        return
    if not a.input:
        ap.error("-i/--input is required")

    inp, outd = Path(a.input), Path(a.output)
    files = collect_images(inp, a.recursive)
    subs = ["masks", "highlights"] + (["debug"] if a.save_debug else [])
    for sub in subs:
        (outd / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for k, f in enumerate(files, 1):
        try:
            color = read_image(f)
            if color is None:
                print(f"[{k}/{len(files)}] {f.name}: unreadable, skipped")
                continue
            g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            m, dbg = segment(g, params, return_debug=True)
            m = m.astype(np.uint8)
            write_image(outd / "masks" / f"{f.stem}_mask.png", m * 255, ".png")
            write_image(outd / "highlights" / f"highlight_{f.stem}{a.highlight_ext}", highlight(color, m), a.highlight_ext)
            if a.save_debug:
                write_image(outd / "debug" / f"{f.stem}_debug.jpg", debug_image(color, m, dbg), ".jpg")
            nreg = int(label(m).max())
            rows.append((f.name, nreg, int(m.sum())))
            print(f"[{k}/{len(files)}] {f.name}: {nreg} region(s), {int(m.sum())} px")
        except Exception as e:
            print(f"[{k}/{len(files)}] {f.name}: FAILED ({e})")

    with open(outd / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "regions", "mask_pixels"])
        w.writerows(rows)
    print(f"\nDone. Results in: {outd.resolve()}")


if __name__ == "__main__":
    main()