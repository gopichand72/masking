#!/usr/bin/env python3
"""
Segmentation of dark smears / tears / streaks on lens images (any resolution)  +  automatic INPAINTING of every segmented mask.

Pipeline per image:   read -> segment defects (mask) -> inpaint all masked pixels from their neighbours -> save everything

(v2-v6 segmentation notes: lens rim circle + dot-pattern exclusion, faint class, engraved-number removal, sharp-tear ignore,
 edge refinement, rim-shading rule, confidence values, dark_pixels/ diagnostics.)

v7: inpainting fused in.  Every pixel of every accepted mask is replaced from the neighbouring grey values:
      * Telea and Navier-Stokes fills are blended by depth to avoid flat, smooth patches
      * sensor grain is re-created, and a feathered transition blends the fill into the original
      * RIM-AWARE: rim line / lens interior / outside are filled separately, rim shading is modelled and restored,
        un-masked rim-line pixels are never touched
    Use --no-inpaint to switch it off. All inpaint knobs are --inpaint-* options.

INPUT can be a single image file OR a folder of images.
All segmentation px parameters refer to a fixed working resolution (--work-size, default 2048, longest side);
the mask is resized back to the original size. The inpaint px parameters are given for the SAME 2048 scale and are
scaled automatically to the real image size.

Usage:
    python segment_inpaint.py -i image.bmp -o ./out
    python segment_inpaint.py -i ./folder -o ./out --recursive --save-debug
    python segment_inpaint.py -i ./folder -o ./out --inpaint-feather 8 --inpaint-grow 4
    python segment_inpaint.py -i ./folder -o ./out --no-inpaint          # segmentation only
    python segment_inpaint.py --save-config params.json                  # dump parameters template

Output:
    <out>/inpainted/<name>_inpainted.png     the image with ALL segmented defects removed (inpainted)
    <out>/inpainted/<name>_inpaint_area.png  pixels that were actually replaced (grown mask + feather), for checking
    <out>/masks/<name>_mask.png              binary mask, full resolution (255 = defect)
    <out>/masks/<name>_confidence.png        same regions, pixel value = confidence % x 2.55 (0 = background)
    <out>/masks/confidence.csv               ONE csv for all images: one row per segmented region
    <out>/dark_pixels/<name>_darkness.png    raw darkness map BEFORE any filtering
    <out>/dark_pixels/<name>_darkmap.jpg     heat-map of the dark pixels over the image
    <out>/dark_pixels/<name>_candidates.jpg  every candidate region: green = kept, yellow = rejected (numbered)
    <out>/dark_pixels/candidates.csv         ONE csv for all images: every candidate with accepted / reject reason
    <out>/highlights/highlight_<name>.bmp    red tint + contour on the original
    <out>/debug/<name>_debug.jpg             (with --save-debug) excluded zones in colour
    <out>/summary.csv
"""
import argparse, csv, json, sys
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import maximum as ndi_max
from skimage.measure import label, regionprops
from skimage.segmentation import watershed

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
    roi_thr: float = P(30.0, "min background brightness of the usable field")
    edge_margin: int = P(60, "ignore this many px inside the field edge / image border")

    # lens circle (thin rim line)
    ring_margin: int = P(14, "half-width (px) of the exclusion band around the lens circle")
    inside_only: int = P(0, "1 = only keep defects inside the lens circle")
    rim_inner: int = P(30, "lens images: dark rim shading inside the lens circle (px) is cut away from the hysteresis so it cannot merge with / swallow defects near the rim (0 = off)")
    ring_min_cov: float = P(0.60, "a fitted circle is accepted as the lens rim only if this fraction of its circumference is a real dark line (real rim ~0.97-1.0, phantom circles on no-lens images ~0.1)")

    # printed dot-pattern ring
    pattern_area: int = P(250000, "a thin-line-detector blob bigger than this (px^2) is the dot pattern")
    pattern_pad: int = P(8, "extra px excluded around the dot pattern")

    # smear detection
    smear_blur: float = P(2.0, "gaussian sigma on the darkness map")
    low: float = P(1.0, "weak darkness threshold (hysteresis)")
    high: float = P(12.0, "strong darkness threshold (hysteresis)")
    core_frac: float = P(0.12, "... the OUTPUT mask of an accepted defect is cut at this lower fraction of its own peak (fuller: includes the pale body). Set equal to --detect-frac for tight masks")
    detect_floor: float = P(22.0, "the tight (decision) mask never goes below this darkness - keeps faint defects from dissolving into background noise")
    detect_frac: float = P(0.25, "accept/reject decisions are taken on a mask cut at this fraction of each defect's peak (tight) ...")
    grow_floor: float = P(8.0, "a defect never grows below this darkness (background noise level), whatever --low is")
    grow_reach: int = P(70, "a defect may grow at most this many px away from its seed")
    rim_regrow: int = P(20, "defects that cross the lens rim: grow the mask back into the rim band / rim line surroundings by up to this many px (0 = off)")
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
    nolens_core_frac: float = P(0.12, "no-lens images: softer core cut so the whole smear is kept, not only its dark half (0 = off)")
    # faint class (lens images): pale but real smears that fail the strong gates; shape-guarded
    faint_peak_min: float = P(35.0, "faint class: min peak darkness")
    faint_mean_min: float = P(22.0, "faint class: min mean darkness")
    faint_min_area: int = P(250, "faint class: min area (px^2)")
    faint_min_len: int = P(25, "faint class: min major-axis length (px)")
    faint_min_width: int = P(11, "faint class: min width (minor axis, px) - thin hairlines / scratches are not smears")
    faint_min_solidity: float = P(0.60, "faint class: min solidity")
    faint_max_area: int = P(15000, "faint class: max area (px^2) - huge faint regions are shading / dish edges")
    faint_max_aspect: float = P(12.0, "faint class: max major/minor ratio")
    faint_round_peak: float = P(55.0, "faint class: round blobs (aspect < 1.6) need at least this peak darkness")
    # engraved numbers / text
    text_thr: float = P(20.0, "text detection: darkness level used to find the number strokes (independent of the final mask)")
    text_blob_max: int = P(2500, "small blobs (px^2) lying inside a detected number area are removed as part of the number")
    text_cluster_n: int = P(3, "text: at least this many similar-height glyphs must sit together (0 = text removal off)")
    text_cluster_dist: int = P(150, "text: ...within this distance (px) of each other")
    text_peak_max: float = P(110.0, "text: strokes / glyphs darker than this are not engraved text (round black dust, real dark smears)")
    text_glyph_min: int = P(120, "text: smallest glyph (px^2)")
    text_glyph_max: int = P(9000, "text: largest glyph (px^2)")
    text_min_stroke_area: int = P(25, "text: ignore stroke specks smaller than this (px^2)")
    text_open_k: int = P(13, "text: strokes thinner than this (px) are number strokes; wider bodies (smears) are not")
    text_stroke_min_len: int = P(15, "text: a stroke must be at least this long (px) - keeps round dust specks out of the number detector")
    text_stroke_max: int = P(2500, "text: largest single stroke piece (px^2)")
    text_group_dist: int = P(45, "text: strokes closer than 2x this (px) belong to the same line of text (one convex hull per line)")
    text_pad: int = P(14, "text: padding (px) around the hull of a number; everything inside is removed from seeds / masks")
    text_hull_max: int = P(60000, "text: a hull bigger than this (px^2) is not a number and is ignored")
    text_thin_frac: float = P(0.5, "number test on every region: fraction of its pixels that are thin strokes (smears are wide, numbers are all thin)")
    text_region_max: int = P(20000, "number test: only regions up to this area (px^2) can be a number")
    text_region_len: int = P(320, "number test: only regions up to this major-axis length (px) can be a number")
    ocr_text: int = P(0, "1 = also use an OCR text detector (pip install easyocr) as a second, independent number finder")
    ocr_box_max: int = P(60000, "OCR boxes bigger than this (px^2) are ignored")
    # sharp tears (thin, very dark, razor-edged cracks) are ignored
    tear_ignore: int = P(1, "1 = ignore sharp tears (0 = segment them)")
    tear_thr: float = P(45.0, "tear: thin-line darkness needed")
    tear_min_len: int = P(60, "tear: min length of a sharp line (px)")
    tear_max_width: int = P(10, "tear: max width of a sharp line (px)")
    tear_reach: int = P(55, "tear: a region within this distance (px) of a sharp tear line is dropped ...")
    tear_overlap: float = P(0.03, "... if more than this fraction of it is within that reach")
    edge_refine: int = P(1, "1 = cut each accepted defect at the darkness level where its edge is steepest (precise outline, no spill-over)")
    refine_max_frac: float = P(0.28, "edge refinement: highest cut level tried (fraction of the defect's peak darkness)")
    rim_hug_dist: int = P(90, "rim shading rule: a region lying within this distance (px) of the lens rim ...")
    rim_hug_len: int = P(250, "... that is an arc at least this long (px), elongated (aspect >= 3.5) ...")
    rim_hug_peak: float = P(90.0, "... and not darker than this at its peak is rim shading, not a defect (a very dark smear along the rim is kept)")
    spur_k: int = P(15, "thin appendages narrower than this (px) are trimmed off wide defects, e.g. number strokes touching a smear (0 = off)")
    conf_ref: float = P(150.0, "peak darkness that counts as 100 % confidence")
    min_solidity: float = P(0.35, "drop net-like / branchy regions")
    max_excl_frac: float = P(0.50, "drop a region if more than this fraction of its surroundings lies in the excluded ring / pattern zones (slivers cut by the exclusion)")

    # ---------------- inpainting (all px values are for the 2048 working scale; scaled automatically to the real image) ----
    inpaint_grow: int = P(3, "inpaint: the mask is dilated by this many px before filling (removes the faint halo; bigger = touches more good pixels)")
    inpaint_rim_grow: int = P(1, "inpaint: same growth, but only on the rim line (keep 0-2 so the good rim line is not overwritten)")
    inpaint_feather: int = P(5, "inpaint: width (px) of the eased soft blend into the original (0 = hard edge, seam may show; never applied on the rim)")
    inpaint_method: str = P("auto", "inpaint: auto (blend Telea and Navier-Stokes fills) | telea | ns | smooth")
    inpaint_radius: int = P(4, "inpaint: Telea/NS neighbourhood radius (px); bigger = smoother continuation but more blur")
    inpaint_blend_dist: float = P(14.0, "inpaint: depth (px) over which auto blends Telea into Navier-Stokes inpainting")
    inpaint_rim_band: int = P(8, "inpaint: half-width (px) of the rim-line zone; set >= the error of the circle fit")
    inpaint_rim_zone: int = P(60, "inpaint: how far inside the lens (px) the rim shading is modelled; ~ width of the dark shading band")
    inpaint_flatten: int = P(1, "inpaint: 1 = subtract the radial rim-shading profile before filling and add it back after (0 = off)")
    inpaint_noise: int = P(1, "inpaint: 1 = re-create sensor grain in the filled area")
    inpaint_noise_gain: float = P(1.0, "inpaint: grain strength relative to the measured noise (0 = smooth / plastic, 1 = same as surroundings)")
    inpaint_margin: int = P(80, "inpaint: context (px) taken around each defect; should exceed blend_dist + feather")
    inpaint_rim_bridge: int = P(60, "inpaint: a mask that ends within this many px of the rim line is extended across the rim exclusion band, so the stub of a smear left on the rim by the segmentation is removed too (0 = off)")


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


# ======================================================================================
#  INPAINTING  (standalone: only numpy + opencv; copy these functions into any other script)
# ======================================================================================
def _ell_odd(k):
    k = max(1, int(k)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _smooth_fill(a, valid):
    """Multi-scale normalized-convolution fill, with Telea for any unsupported deep pixels."""
    out = a.astype(np.float32).copy()
    w = valid.astype(np.float32)
    filled = valid.copy()
    s = 2.0
    while not filled.all() and s <= max(a.shape):
        num = cv2.GaussianBlur(out * w, (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        new = (~filled) & (den > 0.02)
        out[new] = num[new] / den[new]
        w[new] = 1.0
        filled |= new
        s *= 2.0
    if not filled.all():
        out[~filled] = _telea(out, filled, min(32, max(1, max(a.shape) // 16)))[~filled]
    return out


def _telea(a, valid, radius, ns=False):
    lo, hi = float(a[valid].min()), float(a[valid].max())
    if hi - lo < 1:
        hi = lo + 1
    u8 = np.clip((a - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    hole = (~valid).astype(np.uint8) * 255
    r = cv2.inpaint(u8, hole, max(1, int(radius)), cv2.INPAINT_NS if ns else cv2.INPAINT_TELEA)
    return r.astype(np.float32) * ((hi - lo) / 255.0) + lo


def _fill(a, valid, method, radius, blend_dist):
    if method == "smooth":
        return _smooth_fill(a, valid)
    if method == "telea":
        return _telea(a, valid, radius)
    if method == "ns":
        return _telea(a, valid, radius, ns=True)
    te = _telea(a, valid, radius)
    ns = _telea(a, valid, radius, ns=True)
    depth = cv2.distanceTransform((~valid).astype(np.uint8), cv2.DIST_L2, 3)
    weight = 0.25 * np.clip(depth / max(blend_dist, 1.0), 0, 1)
    return te * (1 - weight) + ns * weight


def _radial_offset(plane, rr, valid, rim_zone, rim_band):
    """brightness profile as a function of the distance to the rim line (median over the whole circle, minus its value far
    inside the lens). Subtracting it flattens the rim shading + rim line, adding it back restores them."""
    sel = valid & (rr >= -rim_zone) & (rr <= rim_band)
    idx = np.nonzero(sel)
    nb = int(rim_zone + rim_band + 1)
    if idx[0].size < 500:
        return np.zeros(plane.shape, np.float32)
    b = np.round(rr[idx]).astype(int) + rim_zone
    v = plane[idx]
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
    taper = np.clip((rr[inside] + rim_zone) / 10.0, 0, 1)                    # no step where the profile starts
    off[inside] = (prof[bi] * taper).astype(np.float32)
    return off


def inpaint_neat(img, mask, circle=None, *,
                 grow=3, rim_grow=1, feather=5,
                 method="auto", radius=4, blend_dist=14,
                 rim_band=8, rim_zone=60, flatten=True,
                 noise=True, noise_gain=1.0,
                 margin=80, px_scale=1.0, seed=0, return_hole=False):
    """
    Fill every masked pixel from its neighbours, with special care at the lens rim.

    img      uint8 / uint16 gray or colour image
    mask     defect mask (non-zero = defect); resized (nearest) if its size differs from img
    circle   (cx, cy, r) lens rim in the SAME pixel coordinates as img, or None -> enables rim-aware mode
    px_scale all pixel parameters are multiplied by this (use max(H, W) / work_size when they were tuned for 2048 px)

    grow / rim_grow   mask growth (px) everywhere / on the rim line only
    feather           soft-blend width (px) into the original (not applied on the rim)
    method            "auto" (Telea/NS) | "telea" | "ns" | "smooth"
    radius            Telea radius (px)
    blend_dist        depth (px) over which auto blends Telea into NS
    rim_band          half-width (px) of the rim-line zone (>= circle-fit error)
    rim_zone          how far inside the lens the rim shading is modelled (px)
    flatten           subtract / restore the radial rim-shading profile
    noise, noise_gain re-create sensor grain (gain 1 = like the surroundings)
    margin            context around each defect (px)
    return_hole       also return the boolean mask of replaced pixels
    """
    arr = np.asarray(img)
    H, W = arr.shape[:2]
    s = float(px_scale)
    Pm = lambda v: int(round(v * s))
    grow, rim_grow, feather, radius, rim_band, rim_zone, margin = Pm(grow), Pm(rim_grow), Pm(feather), max(1, Pm(radius)), \
        max(1, Pm(rim_band)), max(5, Pm(rim_zone)), max(20, Pm(margin))
    blend_dist = float(blend_dist) * s

    m = np.asarray(mask) > 0
    if m.ndim == 3:
        m = m.any(axis=2)
    if m.shape != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    if not m.any():
        return (arr.copy(), np.zeros((H, W), bool)) if return_hole else arr.copy()

    # zones around the rim: 0 = lens interior, 1 = rim line band, 2 = outside the lens
    rr = None
    zone = np.zeros((H, W), np.uint8)
    near = np.zeros((H, W), bool)
    if circle is not None:
        cx, cy, r = (float(v) for v in circle)
        yy, xx = np.ogrid[0:H, 0:W]
        rr = (np.hypot(xx - cx, yy - cy) - r).astype(np.float32)
        zone = np.where(rr < -rim_band, 0, np.where(rr <= rim_band, 1, 2)).astype(np.uint8)
        near = np.abs(rr) <= rim_band

    # hole = mask grown by `grow` (only by `rim_grow` on the rim line)
    mu = m.astype(np.uint8)
    hole = (cv2.dilate(mu, _ell_odd(2 * grow + 1)) > 0) if grow > 0 else m.copy()
    if circle is not None:
        g2 = (cv2.dilate(mu, _ell_odd(2 * rim_grow + 1)) > 0) if rim_grow > 0 else m
        hole = m | (hole & ~near) | (g2 & near)

    # Ease the feather transition so its slope is zero at both the mask edge and outer edge.
    if feather > 0:
        dist = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3)
        t = np.clip(dist / float(feather), 0, 1)
        alpha = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
    else:
        alpha = np.zeros((H, W), np.float32)
    alpha[hole] = 1.0
    if circle is not None:
        alpha[~hole & near] = 0.0
    region = alpha > 0

    # group nearby holes so each group is processed in a small crop
    n, gl, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(region.astype(np.uint8), _ell_odd(margin // 2 | 1)))
    rng = np.random.default_rng(seed)

    planes = [arr] if arr.ndim == 2 else [arr[..., c] for c in range(arr.shape[2])]
    out_planes = []
    for plane in planes:
        pf = plane.astype(np.float32)
        off = np.zeros((H, W), np.float32)
        if circle is not None and flatten:
            off = _radial_offset(pf, rr, ~region, rim_zone, rim_band)
        a = pf - off
        res = a.copy()
        for i in range(1, n):
            x, y, w_, h_, _a = st[i]
            y0, y1, x0, x1 = max(y - margin, 0), min(y + h_ + margin, H), max(x - margin, 0), min(x + w_ + margin, W)
            sl = (slice(y0, y1), slice(x0, x1))
            fr, zr, ar = region[sl], zone[sl], a[sl]
            own_all = fr & (gl[sl] == i)
            for z in np.unique(zr[own_all]):
                tgt = fr & (zr == z)
                unknown = tgt | (zr != z) if circle is not None else tgt        # source pixels only from the same zone
                valid = ~unknown
                if valid.sum() < 50:
                    unknown = tgt
                    valid = ~unknown
                    if valid.sum() < 50:
                        continue
                fill = _fill(ar, valid, method, radius, blend_dist)
                put = tgt & own_all
                if noise and noise_gain > 0:
                    d_in = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)       # distance to the hole
                    ringv = valid & (d_in >= 3) & (d_in <= 25)
                    if ringv.sum() > 100:
                        hp = ar - cv2.GaussianBlur(ar, (0, 0), 1.5)
                        sd = 1.4826 * float(np.median(np.abs(hp[ringv] - np.median(hp[ringv]))))
                        nz = cv2.GaussianBlur(rng.standard_normal(ar.shape).astype(np.float32), (0, 0), 0.7)
                        nz *= 1.0 / max(float(nz.std()), 1e-6)
                        d_out = cv2.distanceTransform(unknown.astype(np.uint8), cv2.DIST_L2, 3)  # distance to valid pixels
                        fill = fill + nz * sd * noise_gain * np.clip(d_out / 3.0, 0, 1)
                sub = res[sl]
                sub[put] = fill[put]
        final = np.where(region, pf * (1 - alpha) + (res + off) * alpha, pf)
        if np.issubdtype(plane.dtype, np.integer):
            info = np.iinfo(plane.dtype)
            final = np.clip(np.rint(final), info.min, info.max)
        out_planes.append(final.astype(plane.dtype))
    out = out_planes[0] if arr.ndim == 2 else np.stack(out_planes, axis=-1)
    return (out, region) if return_hole else out


def inpaint_from_segmentation(color, mask, dbg, p: Params):
    """glue: run inpaint_neat on a segmented image. `dbg` is the debug dict of segment() (lens circle is in work-resolution px)."""
    s = dbg.get("scale") if dbg else None
    circ = dbg.get("circle") if dbg else None
    circle = (circ[0] / s, circ[1] / s, circ[2] / s) if (circ is not None and s) else None     # -> full-resolution px
    px_scale = (1.0 / s) if s else max(color.shape[:2]) / float(p.work_size)
    if circle is not None and p.inpaint_rim_bridge > 0 and np.any(mask):
        H, W = mask.shape[:2]
        yy, xx = np.ogrid[0:H, 0:W]
        rr = np.abs(np.hypot(xx - circle[0], yy - circle[1]) - circle[2])
        b = max(1, int(round(p.inpaint_rim_bridge * px_scale)))
        band = rr <= (p.ring_margin + 4) * px_scale                  # the band the segmentation excludes around the rim line
        near = cv2.dilate((mask > 0).astype(np.uint8), ell(2 * b + 1)) > 0
        mask = ((mask > 0) | (near & band)).astype(np.uint8)         # the rim line itself is rebuilt by the rim-aware fill
    return inpaint_neat(color, mask, circle=circle, px_scale=px_scale,
                        grow=p.inpaint_grow, rim_grow=p.inpaint_rim_grow, feather=p.inpaint_feather,
                        method=p.inpaint_method, radius=p.inpaint_radius, blend_dist=p.inpaint_blend_dist,
                        rim_band=p.inpaint_rim_band, rim_zone=p.inpaint_rim_zone, flatten=bool(p.inpaint_flatten),
                        noise=bool(p.inpaint_noise), noise_gain=p.inpaint_noise_gain, margin=p.inpaint_margin,
                        return_hole=True)


# ======================================================================================
#  SEGMENTATION
# ======================================================================================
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


_OCR = {}


def ocr_text_mask(g, p: Params):
    """Optional: text boxes from an OCR detector (detection only). Returns a bool mask (padded)."""
    z = np.zeros(g.shape, np.uint8)
    try:
        import easyocr
    except ImportError:
        if not _OCR.get("warned"):
            print("WARNING: --ocr-text 1 needs `pip install easyocr`; continuing without OCR")
            _OCR["warned"] = True
        return z > 0
    if "reader" not in _OCR:
        _OCR["reader"] = easyocr.Reader(["en"], gpu=False, verbose=False)
    img = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    try:
        hl, fl = _OCR["reader"].detect(img, text_threshold=0.3, low_text=0.2)
    except Exception as e:
        print("WARNING: OCR detect failed:", e)
        return z > 0
    for bx in (hl[0] if hl else []):
        x0, x1, y0, y1 = (int(v) for v in bx)
        if (x1 - x0) * (y1 - y0) <= p.ocr_box_max:
            cv2.rectangle(z, (x0, y0), (x1, y1), 1, -1)
    for q in (fl[0] if fl else []):
        q = np.array(q, np.int32)
        if cv2.contourArea(q) <= p.ocr_box_max:
            cv2.fillPoly(z, [q], 1)
    return cv2.dilate(z, ell(2 * p.text_pad + 1)) > 0


def _glyph_pixels(ds, p: Params):
    """glyph detector (separate letter-sized components, similar height, sitting together). Returns uint8 mask or None."""
    mt = cv2.morphologyEx((ds > p.text_thr).astype(np.uint8), cv2.MORPH_CLOSE, ell(3))
    lab = label(mt)
    cand = []
    for r in regionprops(lab):
        y0, x0, y1, x1 = r.bbox
        h, w = y1 - y0, x1 - x0
        if r.area < p.text_glyph_min or r.area > p.text_glyph_max:
            continue
        if not (20 <= max(h, w) <= 170) or min(h, w) < 10:
            continue
        if r.area / float(h * w) > 0.80 and r.euler_number >= 1 and min(h, w) > 45:
            continue                                   # big solid blob = smear, not a letter
        if max(h, w) / float(max(min(h, w), 1)) > 3.5:
            continue                                   # long thin streak, not a letter
        if ds[r.slice][lab[r.slice] == r.label].max() > p.text_peak_max:
            continue                                   # too dark for engraving: a real defect
        cand.append((r.centroid[1], r.centroid[0], r.label, float(min(h, w))))
    if len(cand) < p.text_cluster_n:
        return None
    c = np.array([(x, y) for x, y, _, _ in cand]); sz = np.array([q for *_, q in cand])
    keep = []
    for x, y, l, q in cand:
        near = (np.hypot(c[:, 0] - x, c[:, 1] - y) < p.text_cluster_dist) & (sz > q / 1.8) & (sz < q * 1.8)
        if int(near.sum()) >= p.text_cluster_n:
            keep.append(l)
    return np.isin(lab, keep).astype(np.uint8) if keep else None


def find_text(ds, p: Params):
    """Engraved numbers, found by THREE independent detectors that are OR-ed together:
         1. thin-stroke clusters   - strokes thinner than text_open_k that sit together (works when letters touch / blur together)
         2. thin-stroke blobs with holes (>= 2 holes = 8, B, 0 ... merged letters)
         3. letter-sized glyph clusters (the old detector)
       Every line of text is turned into the CONVEX HULL of its strokes (+ text_pad). That area is removed before any seed
       or mask exists, so a number can never become a defect.
       Returns (stroke halo, number-area zone, hull of every line of text, thin-stroke map for the per-region number test)."""
    zb = np.zeros(ds.shape, bool)
    thin_ref = zb.copy()
    if p.text_cluster_n < 2:
        return zb, zb.copy(), zb.copy(), thin_ref
    k = max(int(p.text_open_k), 3)
    all_pix = np.zeros(ds.shape, np.uint8)
    for li, thr in enumerate((p.text_thr, 0.6 * p.text_thr)):      # faint numbers are found at the lower level
        mt = (ds > thr).astype(np.uint8)
        if not mt.any():
            continue
        keep = cv2.dilate(cv2.morphologyEx(mt, cv2.MORPH_OPEN, ell(k)), ell(k + 2))      # wide bodies = smears
        strokes = (mt > 0) & (keep == 0)
        if li == 0:
            thin_ref = strokes.copy()
        n, lab, st, cen = cv2.connectedComponentsWithStats(strokes.astype(np.uint8), connectivity=8)
        props = {r.label: r for r in regionprops(lab, intensity_image=ds)} if n > 1 else {}
        cand = []
        for i in range(1, n):
            a_, w_, h_ = st[i, cv2.CC_STAT_AREA], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
            if a_ < p.text_min_stroke_area or a_ > p.text_stroke_max or max(w_, h_) < p.text_stroke_min_len \
                    or max(w_, h_) > p.text_region_len:
                continue
            if props[i].intensity_max > p.text_peak_max:           # black dust
                continue
            cand.append(i)
        if not cand:
            continue
        c = np.array([cen[i] for i in cand])
        text_ids = []
        for a_, i in enumerate(cand):
            holes = 1 - props[i].euler_number
            near = int((np.hypot(c[:, 0] - c[a_, 0], c[:, 1] - c[a_, 1]) < p.text_cluster_dist).sum())
            if near >= p.text_cluster_n or (holes >= 2 and st[i, cv2.CC_STAT_AREA] >= 150):
                text_ids.append(i)
        if text_ids:
            all_pix |= np.isin(lab, text_ids).astype(np.uint8)
    gl = _glyph_pixels(ds, p)
    if gl is not None:
        all_pix |= gl
    # 4. letter-sized blob with enclosed holes (8, 4, 6, 9, 0, A, B ... even when strokes are wide / letters merged); smears are solid
    lab20 = label((ds > p.text_thr).astype(np.uint8))
    for r in regionprops(lab20, intensity_image=ds):
        h_, w_ = r.bbox[2] - r.bbox[0], r.bbox[3] - r.bbox[1]
        if 600 <= r.area <= 9000 and max(h_, w_) <= p.text_region_len and min(h_, w_) >= 15 \
                and r.euler_number < 1 and r.intensity_max <= p.text_peak_max:
            all_pix[r.slice][r.image] = 1
    if not all_pix.any():
        return zb, zb.copy(), zb.copy(), thin_ref
    grp = cv2.dilate(all_pix, ell(2 * p.text_group_dist + 1))                       # one hull per line of text
    n, glab = cv2.connectedComponents(grp)
    hull = np.zeros(ds.shape, np.uint8)
    for i in range(1, n):
        pts = np.argwhere((glab == i) & (all_pix > 0))
        if len(pts) < 10:
            continue
        tmp = np.zeros(ds.shape, np.uint8)
        cv2.fillConvexPoly(tmp, cv2.convexHull(pts[:, ::-1].astype(np.int32)), 1)
        if tmp.sum() <= p.text_hull_max:
            hull |= tmp
    hull = cv2.dilate(hull, ell(2 * p.text_pad + 1))
    return cv2.dilate(all_pix, ell(15)) > 0, cv2.dilate(all_pix, ell(81)) > 0, hull > 0, thin_ref


def strong_reason(r, p, peak_min, mean_min, min_area):
    """None = passes the (original) strong gates, else the reject reason."""
    if r.area > p.max_area: return "too_big"
    if r.axis_major_length < p.min_len: return "too_short"
    if r.area < min_area and not (r.axis_major_length >= p.streak_len and r.area >= p.streak_area): return "too_small"
    if r.intensity_max < peak_min: return "peak_low"
    if r.intensity_mean < min(mean_min, max(15.0, 0.30 * r.intensity_max)): return "mean_low"
    if r.solidity < p.min_solidity: return "low_solidity"
    if r.area < p.particle_area and r.intensity_mean > p.particle_mean: return "black_particle"
    if r.area < 1200 and r.axis_major_length / max(r.axis_minor_length, 1) < p.round_max_aspect: return "round_dot"
    return None


def faint_reason(r, p):
    asp = r.axis_major_length / max(r.axis_minor_length, 1)
    if r.area > p.faint_max_area: return "too_big"
    if r.area < p.faint_min_area: return "too_small"
    if r.axis_major_length < p.faint_min_len: return "too_short"
    if r.axis_minor_length < p.faint_min_width: return "too_thin"
    if r.intensity_max < p.faint_peak_min: return "peak_low"
    if r.intensity_mean < min(p.faint_mean_min, max(12.0, 0.30 * r.intensity_max)): return "mean_low"
    if r.solidity < p.faint_min_solidity: return "low_solidity"
    if asp > p.faint_max_aspect: return "too_elongated"
    if r.area < p.particle_area and r.intensity_mean > p.particle_mean: return "black_particle"
    if asp < 1.6 and r.intensity_max < p.faint_round_peak: return "faint_round"
    return None


def refine_edge(footprint, tight, ds, peak, floor, fmin, fmax):
    """Cut the defect at the darkness level (fraction of its own peak) where its outline sits on the steepest edge,
    so the mask follows the visible border instead of spilling into the faint halo."""
    ys, xs = np.nonzero(footprint)
    if ys.size == 0:
        return footprint
    y0, y1 = max(ys.min() - 4, 0), min(ys.max() + 5, ds.shape[0])
    x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, ds.shape[1])
    d = ds[y0:y1, x0:x1]
    fp = footprint[y0:y1, x0:x1]
    tt = tight[y0:y1, x0:x1]
    gm = np.hypot(cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3))
    bypass = fp & (d <= 0)                       # pixels added across the rim / exclusion zones keep their place
    best = None
    for f in np.arange(fmin, fmax + 1e-6, 0.04):
        mk = (((d > max(floor, f * peak)) | bypass) & fp).astype(np.uint8)
        n_, l_ = cv2.connectedComponents(mk)
        hit = np.unique(l_[tt]); hit = hit[hit > 0]
        if not hit.size:
            continue
        mk = np.isin(l_, hit)
        edge = mk & ~(cv2.erode(mk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if edge.sum() < 20:
            continue
        sc = float(gm[edge].mean())
        if best is None or sc > best[0]:
            best = (sc, mk)
    if best is None:
        return footprint
    out = np.zeros_like(footprint)
    mk = cv2.morphologyEx(best[1].astype(np.uint8), cv2.MORPH_CLOSE, ell(5)) > 0
    out[y0:y1, x0:x1] = mk & fp
    return out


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
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    rim_band = np.zeros(g.shape, bool)
    if circle is not None:
        rr = np.hypot(xx - circle[0], yy - circle[1]) - circle[2]          # signed distance to the rim line
        if p.inside_only:
            excl |= rr > 0
        if p.rim_inner > 0:
            rim_band = (rr < 0) & (rr > -p.rim_inner)                      # dark rim shading just inside the circle
    valid = inner & ~excl
    lens_mode = circle is not None or bool(pattern.any())
    peak_min, mean_min, core_frac, min_area = (p.peak_min, p.mean_min, p.core_frac, p.min_area) if lens_mode else \
        (p.nolens_peak_min, p.nolens_mean_min, p.nolens_core_frac, p.nolens_min_area)

    d = np.clip(bg - gb, 0, None) * (p.norm_ref / np.maximum(bg, p.norm_floor))
    d[~valid] = 0
    ds = cv2.GaussianBlur(d, (0, 0), p.smear_blur)
    ds[~valid] = 0
    ds_raw = ds.copy()                                                     # darkness map BEFORE any filtering

    # seeds + per-defect adaptive growth (every defect is cut at a fraction of ITS OWN peak, so a faint smear next to a
    # very dark one is not lost, and low = 1 no longer merges everything into one giant region)
    text_pix, text_zone, text_hull, thin_ref = find_text(ds, p)             # engraved numbers: found FIRST, removed from everything
    if p.ocr_text:
        text_hull = text_hull | ocr_text_mask(g, p)
    text_cut = text_pix | text_hull
    free = ~rim_band & ~text_cut
    seed_bin = ((ds > p.high) & free).astype(np.uint8)
    nseed, seedlab = cv2.connectedComponents(seed_bin)
    weak = (ds > p.low) & free
    tear_mask = None
    if p.tear_ignore:                                                       # sharp tears: thin, very dark, razor-edged lines
        g1 = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
        bh1 = cv2.morphologyEx(np.clip(g1, 0, 255).astype(np.uint8), cv2.MORPH_BLACKHAT, ell(11)).astype(np.float32) \
            * (150 / np.maximum(bg, p.norm_floor))
        ln = ((bh1 > p.tear_thr) & ~(cv2.dilate((ring > 0).astype(np.uint8), ell(7)) > 0)
              & ~(cv2.dilate(pattern.astype(np.uint8), ell(15)) > 0)).astype(np.uint8)
        ln[~inner] = 0
        ll = label(ln, connectivity=2)
        keep_t = [r.label for r in regionprops(ll) if r.area >= 40 and r.axis_major_length >= p.tear_min_len
                  and r.axis_minor_length <= p.tear_max_width]
        if keep_t:
            tear_mask = cv2.dilate(np.isin(ll, keep_t).astype(np.uint8), ell(2 * p.tear_reach + 1)) > 0
    ds_full = rimzone = None
    if p.rim_regrow > 0 and circle is not None:
        ds_full = cv2.GaussianBlur(np.clip(bg - gb, 0, None) * (p.norm_ref / np.maximum(bg, p.norm_floor)), (0, 0), p.smear_blur)
        ds_full[~inner] = 0
        rimzone = rim_band & (rr < -p.ring_margin)                              # inner rim shading only (not the rim line or its halo)
    floor = max(p.low, p.grow_floor)
    if nseed > 1:
        peaks = np.asarray(ndi_max(ds, seedlab, np.arange(1, nseed)))
        reach = cv2.dilate(seed_bin, ell(2 * p.grow_reach + 1)) > 0
        basins = watershed(-ds, markers=seedlab, mask=(weak & reach) | (seedlab > 0))

    def grow(frac, fl):
        tof = np.zeros(nseed, np.float32)
        tof[1:] = np.maximum(fl, frac * peaks) if frac > 0 else fl
        tmap = tof[basins]
        g_ = ((ds > tmap) & (basins > 0)).astype(np.uint8)
        _, gl_ = cv2.connectedComponents(g_)
        hit_ = np.unique(gl_[seedlab > 0]); hit_ = hit_[hit_ > 0]
        return np.isin(gl_, hit_).astype(np.uint8), tmap

    def build(frac, fl):
        """mask of all defects, every one cut at `frac` of its own peak darkness"""
        if nseed <= 1:
            return np.zeros(ds.shape, np.uint8)
        mm, thr_img = grow(frac, fl)
        for f in (0.25, 0.40):                      # a region that exploded (merged with shading / neighbours) is re-cut higher
            if f <= frac:
                continue
            lab_g = label(mm)
            bad = [r.label for r in regionprops(lab_g) if r.area > p.max_area or r.solidity < 0.40]
            if not bad:
                break
            badmask = np.isin(lab_g, bad)
            m2, t2 = grow(f, fl)
            mm[badmask] = 0
            mm = np.maximum(mm, (m2 > 0) & badmask)
            thr_img = np.where(badmask, t2, thr_img)
        mm = cv2.morphologyEx(mm.astype(np.uint8), cv2.MORPH_CLOSE, ell(p.close_k))
        mm[~valid] = 0
        mm[text_cut] = 0
        if p.spur_k > 1 and mm.any():                                        # trim thin appendages (e.g. number strokes) off wide defects
            n_c, l_c, st_c, _ = cv2.connectedComponentsWithStats(mm)
            k_ = ell(p.spur_k)
            for i_ in range(1, n_c):
                x_, y_, w_, h_, a_ = st_c[i_]
                if a_ < 4 * p.spur_k * p.spur_k:                             # only bodies big enough to have a spur-free core
                    continue
                y0_, y1_, x0_, x1_ = max(y_ - 8, 0), min(y_ + h_ + 8, mm.shape[0]), max(x_ - 8, 0), min(x_ + w_ + 8, mm.shape[1])
                comp = (l_c[y0_:y1_, x0_:x1_] == i_).astype(np.uint8)
                op = cv2.morphologyEx(comp, cv2.MORPH_OPEN, k_)
                if 0.5 * comp.sum() <= op.sum() < comp.sum():                # wide body: keep body, drop the spurs
                    keep_ = cv2.dilate(op, ell(5)) & comp
                    sub = mm[y0_:y1_, x0_:x1_]
                    sub[comp > 0] = 0
                    sub |= keep_
        if text_zone.any():                                                  # cut thin leftovers of the number off the defect
            op = cv2.morphologyEx(mm, cv2.MORPH_OPEN, ell(15))
            mm = np.where(text_zone, op, mm).astype(np.uint8)
        if rimzone is not None and mm.any():        # defects crossing the lens rim: grow back into the rim shading (limited, dark only)
            near = cv2.dilate(mm, ell(2 * p.rim_regrow + 1)) > 0
            thr_near = cv2.dilate(np.where(mm > 0, thr_img, 0).astype(np.float32), ell(2 * p.rim_regrow + 1))
            thr_rg = np.maximum(thr_near, p.grow_floor) * (2.5 if frac > 0 else 1.0)    # ~0.4 x the defect's peak
            add = near & rimzone & (ds_full > thr_rg) & ~text_cut
            mm = np.maximum(mm, add.astype(np.uint8))
            mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, ell(p.close_k + 6))
        mm[text_cut] = 0
        return mm

    m = build(p.detect_frac, max(floor, p.detect_floor))                                                # tight mask: used to decide what is a defect
    m_full = build(core_frac, floor) if 0 < core_frac < p.detect_frac else m       # fuller mask: what is output for the accepted ones
    full_lab = label(m_full)

    lab = label(m); out = np.zeros_like(m)
    conf_map = np.zeros(m.shape, np.uint8)
    regions, cands = [], []
    sc = 1.0 / s                                                           # work px -> full-res px
    for r in regionprops(lab, intensity_image=ds):
        sl = r.slice
        reg = lab[sl] == r.label
        why = strong_reason(r, p, peak_min, mean_min, min_area)
        cls = "strong"
        if why is not None and lens_mode:
            why_f = faint_reason(r, p)
            if why_f is None:
                why, cls = None, "faint"
            else:
                why = f"{why}|faint:{why_f}"
        if why is None and r.area < 5000 and r.euler_number < 1:
            why = "hollow_ring"                                            # air bubble / engraved character
        holes = int(1 - r.euler_number)
        thin_frac = float(thin_ref[sl][reg].mean())
        ncomp, _, stc, _ = cv2.connectedComponentsWithStats((thin_ref[sl] & reg).astype(np.uint8), connectivity=8)
        n_strokes = int(sum(stc[i, cv2.CC_STAT_AREA] >= p.text_min_stroke_area for i in range(1, ncomp)))
        if why is None and r.area <= p.text_region_max and r.axis_major_length <= p.text_region_len and (
                (thin_frac >= p.text_thin_frac and (holes >= 1 or n_strokes >= 3)) or holes >= 2):
            why = "number_like"                                            # all thin strokes + holes / several letters = engraved number
        if why is None and text_hull[sl][reg].mean() > 0.2:
            why = "part_of_number"
        if why is None and circle is not None and r.axis_major_length >= p.rim_hug_len \
                and r.axis_major_length / max(r.axis_minor_length, 1) >= 3.5 and r.intensity_max < p.rim_hug_peak:
            rrs = rr[sl][reg]
            if float(np.mean((rrs > -p.rim_hug_dist) & (rrs < 25))) >= 0.85:
                why = "rim_shading"
        if why is None and tear_mask is not None and tear_mask[sl][reg].mean() > p.tear_overlap:
            why = "sharp_tear"
        if why is None and r.area <= p.text_blob_max and text_zone[sl][reg].mean() > 0.5:
            why = "part_of_number"                                         # small blob inside a number area
        if why is None:
            halo = cv2.dilate(reg.astype(np.uint8), ell(31)) > 0
            if excl[sl][halo].mean() > p.max_excl_frac:
                why = "on_rim_or_pattern"
        conf = min(100.0, 100.0 * r.intensity_max / p.conf_ref)
        rec = dict(cx=r.centroid[1] * sc, cy=r.centroid[0] * sc,
                   x0=r.bbox[1] * sc, y0=r.bbox[0] * sc, x1=r.bbox[3] * sc, y1=r.bbox[2] * sc,
                   area_px=r.area * sc * sc, length_px=r.axis_major_length * sc, width_px=r.axis_minor_length * sc,
                   peak_darkness=float(r.intensity_max), mean_darkness=float(r.intensity_mean),
                   confidence_pct=conf, solidity=float(r.solidity), cls=cls, mode="lens" if lens_mode else "no-lens",
                   thin_frac=thin_frac, holes=holes, n_strokes=n_strokes)
        if why is None:
            ids_f = np.unique(full_lab[sl][reg]); ids_f = ids_f[ids_f > 0]
            fm_ = np.isin(full_lab, ids_f)
            if ids_f.size and fm_.sum() <= 4 * r.area + 800 and fm_.sum() <= p.max_area:
                fm_ = fm_ | (lab == r.label)                               # fuller footprint (never smaller than the tight one)
            else:
                fm_ = lab == r.label
            if p.edge_refine:
                fm_ = refine_edge(fm_, lab == r.label, ds, float(r.intensity_max), max(p.low, p.grow_floor),
                                  core_frac, p.refine_max_frac)
            fm_ = fm_ & ~text_cut                                           # never inside a number
            out[fm_] = 1
            conf_map[fm_] = int(round(conf * 2.55))
            rec["area_px"] = float(fm_.sum()) * sc * sc
            regions.append(rec)
        cands.append(dict(rec, accepted=why is None, reason=why or "accepted"))
    out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
    if return_debug:
        return out, dict(ring=ring, pattern=pattern, text=text_hull.astype(np.uint8), circle=circle, scale=s, valid=valid, ds=ds_raw, excl=excl,
                         lens_mode=lens_mode, regions=regions, candidates=cands,
                         conf_map=cv2.resize(conf_map, (W, H), interpolation=cv2.INTER_NEAREST))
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
    for key, col in (("ring", (255, 128, 0)), ("pattern", (0, 200, 0)), ("text", (255, 0, 255))):
        z = cv2.resize(dbg[key], (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col, max(2, H // 1000))
    return out


REGION_COLS = ["image", "region_id", "cx", "cy", "x0", "y0", "x1", "y1", "area_px", "length_px", "width_px",
               "peak_darkness", "mean_darkness", "confidence_pct", "solidity", "class", "mode"]
CAND_COLS = ["image", "cand_id", "accepted", "reason", "cx", "cy", "area_px", "length_px", "width_px",
             "peak_darkness", "mean_darkness", "confidence_pct", "solidity", "class", "thin_frac", "holes", "n_strokes"]


def region_rows(name, regions):
    return [[name, i] + [round(r[k], 2) for k in ("cx", "cy", "x0", "y0", "x1", "y1", "area_px", "length_px", "width_px",
                                                  "peak_darkness", "mean_darkness", "confidence_pct", "solidity")]
            + [r["cls"], r["mode"]] for i, r in enumerate(regions, 1)]


def write_candidates(outd, stem, color, dbg):
    """dark_pixels/: raw darkness map + every candidate region before filtering (kept = green, rejected = yellow).
    Returns the candidate rows (written to ONE csv for all images by main)."""
    H, W = color.shape[:2]
    ds = cv2.resize(dbg["ds"], (W, H), interpolation=cv2.INTER_LINEAR)
    write_image(outd / "dark_pixels" / f"{stem}_darkness.png", np.clip(ds, 0, 255).astype(np.uint8), ".png")
    heat = cv2.applyColorMap(np.clip(ds * 2.55, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    a = np.clip(ds / 40.0, 0, 1)[..., None] * 0.7
    write_image(outd / "dark_pixels" / f"{stem}_darkmap.jpg", (color * (1 - a) + heat * a).astype(np.uint8), ".jpg")
    ov = color.copy()
    th = max(3, H // 700)
    rows = []
    for i, c in enumerate(dbg["candidates"], 1):
        rows.append([stem, i, int(c["accepted"]), c["reason"]] + [round(c[k], 2) for k in
                    ("cx", "cy", "area_px", "length_px", "width_px", "peak_darkness", "mean_darkness", "confidence_pct", "solidity")]
                    + [c["cls"], round(c["thin_frac"], 3), c["holes"], c["n_strokes"]])
        col = (0, 200, 0) if c["accepted"] else (0, 220, 255)
        x0, y0, x1, y1 = (int(c[k]) for k in ("x0", "y0", "x1", "y1"))
        cv2.rectangle(ov, (x0, y0), (x1, y1), col, th)
        cv2.putText(ov, str(i), (x0, max(y0 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, H / 1800.0, col, th)
    write_image(outd / "dark_pixels" / f"{stem}_candidates.jpg", ov, ".jpg")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", default=r"C:\Users\EmageVision\Downloads\ST48_WorkonContamination\ST48_WorkonContamination\lens", help="a single image file OR a folder containing images")
    ap.add_argument("-o", "--output", default="./results_v6_impaint2", help="folder for results")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--highlight-ext", default=".bmp", choices=[".bmp", ".jpg", ".png"])
    ap.add_argument("--inpaint-ext", default=".png", choices=[".bmp", ".jpg", ".png"], help="file type of the inpainted image (png / bmp = lossless)")
    ap.add_argument("--no-inpaint", action="store_true", help="segmentation only, skip inpainting")
    ap.add_argument("--save-debug", action="store_true", help="write debug overlay showing excluded ring/pattern zones")
    ap.add_argument("--config", help="JSON file with parameter values")
    ap.add_argument("--save-config", help="write the effective parameters to this JSON file and exit")
    add_param_args(ap.add_argument_group("sensitivity / size / inpaint parameters"))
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
    subs = ["masks", "highlights", "dark_pixels"] + (["debug"] if a.save_debug else []) + ([] if a.no_inpaint else ["inpainted"])
    for sub in subs:
        (outd / sub).mkdir(parents=True, exist_ok=True)

    rows, all_regions, all_cands = [], [], []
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
            write_image(outd / "masks" / f"{f.stem}_confidence.png", dbg["conf_map"], ".png")
            all_regions += region_rows(f.name, dbg["regions"])
            all_cands += write_candidates(outd, f.stem, color, dbg)
            nreg = int(label(m).max())
            pk = [r["peak_darkness"] for r in dbg["regions"]]
            cf = [r["confidence_pct"] for r in dbg["regions"]]
            rows.append((f.name, nreg, int(m.sum()), "lens" if dbg["lens_mode"] else "no-lens",
                         round(min(cf), 1) if cf else "", round(max(cf), 1) if cf else "",
                         round(min(pk), 1) if pk else "", round(max(pk), 1) if pk else ""))
            msg = (f"[{k}/{len(files)}] {f.name}: {nreg} region(s), {int(m.sum())} px"
                   + (f", confidence {min(cf):.0f}-{max(cf):.0f} %" if cf else ""))
            if not a.no_inpaint:                                                   # ---- inpaint every segmented mask
                clean, hole = inpaint_from_segmentation(color, m, dbg, params)
                write_image(outd / "inpainted" / f"{f.stem}_inpainted{a.inpaint_ext}", clean, a.inpaint_ext)
                write_image(outd / "inpainted" / f"{f.stem}_inpaint_area.png", hole.astype(np.uint8) * 255, ".png")
                msg += f", inpainted {int(hole.sum())} px"
            print(msg)
        except Exception as e:
            print(f"[{k}/{len(files)}] {f.name}: FAILED ({e})")

    with open(outd / "masks" / "confidence.csv", "w", newline="") as fh:          # ONE csv for all images
        w = csv.writer(fh)
        w.writerow(REGION_COLS)
        w.writerows(all_regions)
    with open(outd / "dark_pixels" / "candidates.csv", "w", newline="") as fh:   # ONE csv for all images
        w = csv.writer(fh)
        w.writerow(CAND_COLS)
        w.writerows(all_cands)
    with open(outd / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "regions", "mask_pixels", "mode", "conf_min_pct", "conf_max_pct", "peak_min", "peak_max"])
        w.writerows(rows)
    cmin = [r[4] for r in rows if r[4] != ""]; cmax = [r[5] for r in rows if r[5] != ""]
    if cmin:
        print(f"\nConfidence over all segmented regions: lowest {min(cmin)} %, highest {max(cmax)} %")
    print(f"\nDone. Results in: {outd.resolve()}")


if __name__ == "__main__":
    main()