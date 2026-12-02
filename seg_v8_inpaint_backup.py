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

v4: * faint-but-real smears are accepted by a second, shape-guarded "faint" class (--faint-*)
    * engraved numbers are removed (thin-stroke clusters, --text-*), smears next to them are kept
    * dark lens-rim shading is cut away from the hysteresis so it can not swallow nearby defects (--rim-inner)
    * every accepted region gets a confidence value (masks/*_confidence.png, ONE masks/confidence.csv for all images, summary.csv)
    * dark_pixels/ folder: the darkness map and ALL candidates before filtering, with the reject reason

+ INPAINTING: Every pixel of every accepted mask is replaced from the neighbouring grey values.
    Use --no-inpaint to switch it off. All inpaint knobs are --inpaint-* options.

INPUT can be a single image file OR a folder of images.
All px parameters refer to a fixed working resolution (--work-size, default 2048, longest side);
the mask is resized back to the original size.

Usage:
    python segment_defects.py -i image.bmp -o ./out
    python segment_defects.py -i ./folder -o ./out --recursive
    python segment_defects.py -i img.bmp -o ./out --save-debug        # also writes debug overlay
    python segment_defects.py --save-config params.json               # dump parameters template

Output:
    <out>/inpainted/<name>_inpainted.png     the image with ALL segmented defects removed (inpainted)
    <out>/inpainted/<name>_inpaint_area.png  pixels that were actually replaced (grown mask + feather), for checking
    <out>/masks/<name>_mask.png            binary mask, full resolution (255 = defect)
    <out>/masks/<name>_confidence.png      same regions, pixel value = confidence % x 2.55 (0 = background)
    <out>/masks/confidence.csv             ONE csv for all images: one row per segmented region (image, position, area, peak/mean darkness, confidence)
    <out>/dark_pixels/<name>_darkness.png  raw darkness map (0-255, same units as the thresholds) BEFORE any filtering
    <out>/dark_pixels/<name>_darkmap.jpg   heat-map of the dark pixels over the image
    <out>/dark_pixels/<name>_candidates.jpg every candidate region: green = kept, yellow = rejected (numbered)
    <out>/dark_pixels/candidates.csv       ONE csv for all images: every candidate with accepted / reject reason
    <out>/highlights/highlight_<name>.bmp  red tint + contour on the original
    <out>/debug/<name>_debug.jpg           (with --save-debug) excluded zones in colour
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
    faint_min_solidity: float = P(0.40, "faint class: min solidity")
    faint_max_area: int = P(15000, "faint class: max area (px^2) - huge faint regions are shading / dish edges")
    faint_max_aspect: float = P(12.0, "faint class: max major/minor ratio")
    faint_round_peak: float = P(55.0, "faint class: round blobs (aspect < 1.6) need at least this peak darkness")
    # engraved numbers / text
    text_thr: float = P(20.0, "text detection: darkness level used to find the number strokes (independent of the final mask)")
    text_blob_max: int = P(2500, "small blobs (px^2) lying inside a detected number area are removed as part of the number")
    text_cluster_n: int = P(3, "text: at least this many similar-height glyphs must sit together (0 = text removal off)")
    text_cluster_dist: int = P(150, "text: ...within this distance (px) of each other")
    text_nb_radius: int = P(110, "text (thin-line detector): a number is judged inside this radius (px) around each outline fragment")
    text_nb_n: int = P(3, "text: at least this many outline fragments inside that radius")
    text_nb_big: int = P(3, "text: at least this many letter-sized (>= 18 px) fragments, all of about the same size ...")
    text_nb_cv: float = P(0.40, "text: ... (size spread / mean at most this)")
    text_line_max_aspect: float = P(3.2, "text (thin-line detector): letters are compact; longer / thinner pieces are streak edges")
    text_line_peak_max: float = P(110.0, "text (thin-line detector): outline pieces darker than this are never text")
    text_protect_k: int = P(13, "number removal never touches the THICK part of a defect (wider than this, px): engraved strokes are thin, defect bodies are wide")
    text_group_compact: int = P(130, "text (thin-line detector): without a loop letter (B 8 0 9 6 4 ...) the fragments must be at least this compact (extent, px)")
    text_line_thr: float = P(12.0, "text (thin-line detector): thin dark outline strength needed (0 = this detector off)")
    text_leftover_min: int = P(150, "text: if less than this (px^2) of a defect is left after removing the number pixels, the defect is dropped")
    text_peak_max: float = P(85.0, "text: glyphs darker than this are not engraved text (keeps real dark smears next to a number)")
    text_glyph_min: int = P(120, "text: smallest glyph (px^2)")
    text_glyph_max: int = P(9000, "text: largest glyph (px^2)")
    # sharp tears (thin, very dark, razor-edged cracks) are ignored
    tear_ignore: int = P(1, "1 = ignore sharp tears (0 = segment them)")
    tear_thr: float = P(45.0, "tear: thin-line darkness needed")
    tear_min_len: int = P(60, "tear: one sharp line this long (px) is a tear by itself")
    tear_piece_len: int = P(15, "tear: shortest sharp crack piece (px) counted in a crack network")
    tear_group_len: int = P(150, "tear: a network of crack pieces whose total length (px) reaches this is a tear")
    tear_group_gap: int = P(30, "tear: crack pieces closer than this (px) belong to the same tear")
    tear_max_width: int = P(10, "tear: max width of a sharp line (px)")
    tear_reach: int = P(70, "tear: a region within this distance (px) of a sharp tear line is dropped ...")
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
    inpaint_clone: int = P(1, "inpaint: 1 = copy REAL background texture (grain, mottling) from the best-matching clean stretch and Poisson-blend it in, so the fill is not smooth / blurry; 0 = smooth interpolation only")
    inpaint_clone_grow: int = P(5, "inpaint: the cloned area extends this many px (2048 scale) beyond the hole, so its edge lies where the defect's tail is gone")
    inpaint_clone_band: int = P(10, "inpaint: px (2048 scale) either side of the tracked rim line that are NOT cloned but interpolated along the line")
    inpaint_clone_lp: int = P(0, "inpaint: >0 = take brightness larger than this scale (px, 2048 scale) from the smooth fill instead of the clone (use if a clone ever shows a bright / dark patch)")
    inpaint_halo: int = P(1, "inpaint: 1 = also remove the pale soft tail a tight mask leaves behind (no ghost outline); 0 = off")
    inpaint_halo_iters: int = P(4, "inpaint: how many growth steps (each ~5 px at 2048 scale) the halo removal may take; more = follows a partly-masked defect further, but risks eating real structure")
    inpaint_halo_k: float = P(2.5, "inpaint: a pixel next to the hole counts as halo when it is darker than the interpolated background by this many noise sigmas (smaller = removes more)")
    inpaint_polar: int = P(1, "inpaint: 1 = near / outside the lens rim fill in unrolled polar coordinates (continues the rim line along the rim); 0 = old 2-D fill")
    inpaint_polar_in: int = P(140, "inpaint: polar fill is used from this many px inside the rim line ...")
    inpaint_polar_out: int = P(800, "inpaint: ... to this many px outside it (deeper inside the lens the 2-D fill is used)")
    inpaint_rim_track: int = P(1, "inpaint: 1 = follow the real rim line (it drifts / wobbles away from the fitted circle) and continue it as ONE line")
    inpaint_grain: float = P(1.0, "inpaint: polar fill: 1 = transplant real grain from the nearest clean stretch, 0 = smooth")
    inpaint_feather: int = P(5, "inpaint: width (px) of the soft blend into the original (0 = hard edge, seam may show; never applied on the rim)")
    inpaint_method: str = P("auto", "inpaint: auto (Telea at the edge + smooth fill inside) | telea | ns | smooth")
    inpaint_radius: int = P(4, "inpaint: Telea/NS neighbourhood radius (px); bigger = smoother continuation but more blur")
    inpaint_blend_dist: float = P(14.0, "inpaint: depth (px) over which Telea hands over to the smooth fill (auto mode)")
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
# ======================================================================================================================
#  small helpers
# ======================================================================================================================
def _ell_odd(k):
    k = max(1, int(k)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _rect(k):
    k = max(1, int(k)) | 1
    return np.ones((k, k), np.uint8)


def _smooth_fill(a, valid):
    """multi-scale normalised-convolution fill (2-D). Large areas are solved at 1/4 resolution (it is smooth by nature)."""
    h, w = a.shape
    if min(h, w) < 700:
        return _smooth_fill_core(a, valid)
    f = 4
    wv = valid.astype(np.float32)
    sz = (max(2, w // f), max(2, h // f))
    a_s = cv2.resize(a.astype(np.float32) * wv, sz, interpolation=cv2.INTER_AREA)
    w_s = cv2.resize(wv, sz, interpolation=cv2.INTER_AREA)
    v_s = w_s > 0.5
    out_s = _smooth_fill_core(a_s / np.maximum(w_s, 1e-4), v_s) if v_s.any() else a_s
    out = cv2.resize(out_s, (w, h), interpolation=cv2.INTER_LINEAR)
    out[valid] = a[valid]
    return out


def _smooth_fill_core(a, valid):
    out = a.astype(np.float32).copy()
    w = valid.astype(np.float32)
    filled = valid.copy()
    for s in (2, 4, 8, 16, 32, 64, 128):
        if filled.all():
            break
        num = cv2.GaussianBlur(out * w, (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        new = (~filled) & (den > 0.02)
        out[new] = num[new] / den[new]
        w[new] = 1.0
        filled |= new
    if not filled.all():
        out[~filled] = float(a[valid].mean()) if valid.any() else 0.0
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
    if method in ("telea", "ns"):
        return _telea(a, valid, radius, ns=(method == "ns"))
    sm = _smooth_fill(a, valid)
    te = _telea(a, valid, radius)
    d = cv2.distanceTransform((~valid).astype(np.uint8), cv2.DIST_L2, 3)
    w = np.clip(d / max(blend_dist, 1.0), 0, 1)
    return te * (1 - w) + sm * w


def _mad_sd(x, default=2.0):
    if x.size < 200:
        return default
    return max(1.4826 * float(np.median(np.abs(x - np.median(x)))), 0.5)


# ======================================================================================================================
#  POLAR machinery: the strip around the lens rim is unrolled (x = angle along the rim, y = distance from the rim line).
#  The rim line, the rim shading and the dish rings then run HORIZONTALLY, so a hole is filled by continuing them along
#  their own direction (per-row interpolation between the two sides of the hole) - exactly what a retoucher does.
# ======================================================================================================================
class _Polar:
    """unrolled strip around the rim. `off` (one value per column) straightens the real rim line: the strip row of the line is
    the same in every column, so a hole can be bridged by continuing ONE line instead of blending two offset ones."""
    def __init__(self, circle, rho0, rho1, shape, off=None):
        H, W = shape
        cx, cy, r = (float(v) for v in circle)
        self.cx, self.cy, self.r, self.rho0 = cx, cy, r, int(rho0)
        self.Nt = int(round(2 * np.pi * r))
        self.Nr = int(rho1) - int(rho0) + 1
        self.off = np.zeros(self.Nt, np.float32) if off is None else off.astype(np.float32)
        th = np.arange(self.Nt, dtype=np.float32) * (2 * np.pi / self.Nt)
        rho = np.arange(self.Nr, dtype=np.float32)[:, None] + self.rho0 + self.off[None, :]
        self.mx = (cx + (r + rho) * np.cos(th)[None, :]).astype(np.float32)
        self.my = (cy + (r + rho) * np.sin(th)[None, :]).astype(np.float32)
        self.inside = (self.mx >= 0) & (self.mx <= W - 1) & (self.my >= 0) & (self.my <= H - 1)

    def strip(self, img):
        return cv2.remap(img.astype(np.float32), self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def strip_mask(self, m):
        return cv2.remap(m.astype(np.uint8) * 255, self.mx, self.my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 8

    def _off_at(self, u):
        u0 = np.floor(u).astype(np.int64)
        f = (u - u0).astype(np.float32)
        return self.off[u0 % self.Nt] * (1 - f) + self.off[(u0 + 1) % self.Nt] * f

    def coords(self, ys, xs):
        dx, dy = xs - self.cx, ys - self.cy
        rho = np.hypot(dx, dy) - self.r
        th = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        u = th * (self.Nt / (2 * np.pi))
        return u, rho - self.rho0 - self._off_at(u), rho

    def sample(self, F, u, v):
        """bilinear sample of a strip (periodic in x)"""
        v = np.clip(v, 0, self.Nr - 1)
        u0 = np.floor(u).astype(np.int64)
        v0 = np.minimum(np.floor(v).astype(np.int64), self.Nr - 2)
        fu, fv = (u - u0).astype(np.float32), (v - v0).astype(np.float32)
        u0 %= self.Nt
        u1 = (u0 + 1) % self.Nt
        return ((F[v0, u0] * (1 - fu) + F[v0, u1] * fu) * (1 - fv) + (F[v0 + 1, u0] * (1 - fu) + F[v0 + 1, u1] * fu) * fv)

    def sample_nearest(self, F, u, v):
        return F[np.clip(np.rint(v).astype(np.int64), 0, self.Nr - 1), np.rint(u).astype(np.int64) % self.Nt]


def _track_rim(lum, hole, circle, wl, s):
    """Follow the real rim line along the whole circle. The line is a continuous dark ridge that wobbles / drifts away from the
    fitted circle; a dynamic-programming (Viterbi) path with a smoothness penalty tracks it, so dust, shading and holes cannot
    pull it off. Across a hole the path simply continues straight. Returns one offset (rows of the strip) per column."""
    H, W = lum.shape
    cx, cy, r = (float(v) for v in circle)
    Nt = int(round(2 * np.pi * r))
    rho = np.arange(-wl, wl + 1, dtype=np.float32)
    nr = rho.size
    zero = np.zeros(Nt, np.float32)
    th = np.arange(Nt, dtype=np.float32) * (2 * np.pi / Nt)
    mx = (cx + (r + rho)[:, None] * np.cos(th)[None, :]).astype(np.float32)
    my = (cy + (r + rho)[:, None] * np.sin(th)[None, :]).astype(np.float32)
    if mx.min() < 0 or my.min() < 0 or mx.max() > W - 1 or my.max() > H - 1:
        return zero                                                     # rim leaves the image: no tracking
    S = cv2.remap(lum.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    bad = cv2.remap(hole.astype(np.uint8) * 255, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 8
    badc = bad.any(0)
    pad = int(60 * s)                                                   # wrap-around padding (path is closed)
    Sp = np.concatenate([S[:, -pad:], S, S[:, :pad]], axis=1)
    bp = np.concatenate([badc[-pad:], badc, badc[:pad]])
    Ss = cv2.GaussianBlur(Sp, (0, 0), sigmaX=2 * s, sigmaY=1.0 * s)
    ref = np.percentile(Ss, 80, axis=0)
    d = np.clip((ref[None, :] - Ss) / np.maximum(ref[None, :], 20.0), 0, 1)       # relative darkness of the line
    good = ~bp
    if good.sum() < 0.2 * bp.size or float(np.median(d.max(0)[good])) < 0.15:
        return zero                                                     # no clear dark line: do not guess
    cost = -d
    cost[:, bp] = 0.0                                                   # unknown columns: no preference, just continue
    cost += 0.03 * np.abs(rho)[:, None] / wl                            # mild prior: the circle was fitted on this line
    lam = 0.15
    steps = (-2, -1, 0, 1, 2)
    n = cost.shape[1]
    acc = np.empty_like(cost)
    arg = np.zeros(cost.shape, np.int8)
    acc[:, 0] = cost[:, 0]
    big = 1e9
    for t in range(1, n):
        prev = acc[:, t - 1]
        best = np.full(nr, big, np.float32)
        bi = np.zeros(nr, np.int8)
        for k in steps:
            sh = np.full(nr, big, np.float32)
            if k > 0:
                sh[k:] = prev[:-k]
            elif k < 0:
                sh[:k] = prev[-k:]
            else:
                sh = prev
            v = sh + lam * k * k
            m = v < best
            best[m] = v[m]
            bi[m] = k
        acc[:, t] = best + cost[:, t]
        arg[:, t] = bi
    path = np.empty(n, np.int64)
    path[-1] = int(np.argmin(acc[:, -1]))
    for t in range(n - 1, 0, -1):
        path[t - 1] = path[t] - arg[path[t], t]
    y = rho[path].astype(np.float32)
    # sub-pixel refinement: centroid of the darkness around the path (a thick line has a flat bottom)
    ww = np.exp(-0.5 * ((rho[:, None] - y[None, :]) / (6.0 * s)) ** 2) * d
    yc = (ww * rho[:, None]).sum(0) / np.maximum(ww.sum(0), 1e-6)
    yc = np.where(bp | (ww.sum(0) < 1e-3), y, yc)
    k = int(max(10 * s, 5)) | 1
    yc = cv2.GaussianBlur(yc.astype(np.float32)[None, :], (0, 0), sigmaX=k / 2.5, sigmaY=0.01)[0]
    return np.clip(yc[pad:-pad], -0.9 * wl, 0.9 * wl).astype(np.float32)


def _blur_norm(S, valid, sig_t, sig_r, periodic):
    """normalised (valid-pixel-only) anisotropic gaussian. sig_t along the rim, sig_r across it."""
    w = valid.astype(np.float32)
    a = S * w
    if periodic:
        pad = int(3 * sig_t) + 2
        a = np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1)
        w = np.concatenate([w[:, -pad:], w, w[:, :pad]], axis=1)
    num = cv2.GaussianBlur(a, (0, 0), sigmaX=sig_t, sigmaY=sig_r, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(w, (0, 0), sigmaX=sig_t, sigmaY=sig_r, borderType=cv2.BORDER_REPLICATE)
    if periodic:
        num, den = num[:, pad:-pad], den[:, pad:-pad]
    return num / np.maximum(den, 1e-4)


def _robust_L(S, valid, sig_t, sig_r, periodic):
    """background anchors that ignore isolated dark / bright specks (dust, grain clumps) next to the hole, so a speck is never
    stretched across the hole as a streak"""
    good = valid
    g = np.abs(np.gradient(cv2.GaussianBlur(S, (0, 0), 1.0), axis=0))   # steepness ACROSS the rim: a line that wobbles by a pixel
    for _ in range(2):                                                  # moves a lot there, so it gets a wide tolerance, while a
        Lrow = _blur_norm(S, good, sig_t, 0.3, periodic)                # speck on a flat background gets a tight one
        res = S - Lrow
        sd = _mad_sd(res[valid][::7])
        good = valid & (np.abs(res) <= max(3.5 * sd, 3.0) + 2.5 * g)
    return _blur_norm(S, good, sig_t, sig_r, periodic)


def _interp_rows(L, valid, hole, period, fallback):
    """every row: linear interpolation ALONG the rim between the nearest valid values on both sides of the hole"""
    out = L.copy()
    for j in np.nonzero(hole.any(1))[0]:
        v = np.nonzero(valid[j])[0]
        h = np.nonzero(hole[j])[0]
        if v.size >= 4:
            out[j, h] = np.interp(h, v, L[j, v], period=period)
        else:
            out[j, h] = fallback
    return out


def _windows(mask, Nt, margin, rowpad, min_total=0):
    """split the unrolled strip into independent windows (angular runs of holes + margin); yields (cols, r0, r1, periodic)"""
    colany = mask.any(0)
    cols = np.nonzero(colany)[0]
    if cols.size == 0:
        return
    br = np.nonzero(np.diff(cols) > 2 * margin)[0]
    runs = list(zip(np.r_[cols[0], cols[br + 1]], np.r_[cols[br], cols[-1]]))
    if len(runs) > 1 and runs[0][0] + Nt - runs[-1][1] <= 2 * margin:
        last, first = runs.pop(), runs.pop(0)
        runs.append((last[0], first[1] + Nt))
    for a, b in runs:
        m = max(margin, int(1.2 * (b - a + 1)))
        if (b - a + 1) + 2 * m >= Nt:
            idx, periodic = np.arange(Nt), True
        else:
            idx, periodic = np.arange(a - m, b + m + 1) % Nt, False
        sub = mask[:, idx]
        rows = np.nonzero(sub.any(1))[0]
        yield idx, max(rows[0] - rowpad, 0), min(rows[-1] + rowpad + 1, mask.shape[0]), periodic


def _row_window(hole, pad):
    rows = np.nonzero(hole.any(1))[0]
    if rows.size == 0:
        return None
    return max(rows[0] - pad, 0), min(rows[-1] + pad + 1, hole.shape[0])


def _polar_grow(Pz, S, hole, sig_t, sig_r, ring, k, iters):
    """halo-aware growth: a pixel next to the hole that is darker than the background interpolated from BOTH sides of the
    hole (by more than k x noise) still belongs to the defect's soft edge -> add it to the hole."""
    out = hole.copy()
    margin = int(6 * sig_t) + ring * iters + 20
    for idx, r0, r1, per in _windows(hole, Pz.Nt, margin, ring * iters + int(3 * sig_r) + 6):
        S_, ins, H = S[r0:r1][:, idx], Pz.inside[r0:r1][:, idx], hole[r0:r1][:, idx].copy()
        for _ in range(iters):
            rg = cv2.dilate(H.astype(np.uint8), _ell_odd(2 * ring + 1)) > 0
            valid = ~rg & ins
            if valid.sum() < 2000:
                break
            L = _robust_L(S_, valid, sig_t, sig_r, per)
            Lf = _interp_rows(L, valid, rg, Pz.Nt if per else None, float(S_[valid].mean()))
            res = S_ - Lf
            near = valid & (cv2.dilate(rg.astype(np.uint8), _rect(41)) > 0)
            T = max(k * _mad_sd((S_ - L)[near]), 2.0)
            add = rg & ~H & ins & (res < -T)
            if not add.any():
                break
            n, lab = cv2.connectedComponents((add | H).astype(np.uint8), connectivity=8)
            touched = np.unique(lab[H]); touched = touched[touched > 0]
            add &= np.isin(lab, touched)
            if not add.any():
                break
            H |= cv2.dilate(add.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        blk = out[r0:r1]
        blk[:, idx] = H
    return out


def _polar_fill(Pz, S, Hs, sig_t, sig_r, rng, grain):
    """returns the filled strip (original values outside the hole)"""
    out = S.copy()
    margin = int(6 * sig_t) + 60
    for idx, r0, r1, per in _windows(Hs, Pz.Nt, margin, int(3 * sig_r) + 6):
        S_, H, ins = S[r0:r1][:, idx], Hs[r0:r1][:, idx], Pz.inside[r0:r1][:, idx]
        Ww = S_.shape[1]
        valid = ~H & ins
        L = _robust_L(S_, valid, sig_t, sig_r, per)                 # smooth background (valid pixels only, specks ignored)
        Lf = _interp_rows(L, valid, H, Pz.Nt if per else None, float(S_[valid].mean()) if valid.any() else 0.0)
        near = valid & (cv2.dilate(H.astype(np.uint8), _rect(61)) > 0)
        sd = _mad_sd((S_ - L)[near])
        D = S_ - L                                                  # grain / micro-texture
        spk = cv2.dilate((np.abs(D) > 2.5 * sd).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        D[spk | ~valid] = 0                                         # dust specks / edges are NOT transplanted (grain only)
        Df = np.zeros_like(S_)
        n, lab, st, _ = cv2.connectedComponentsWithStats(H.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            mine = lab[y:y + h, x:x + w] == i
            cols = np.arange(x, x + w)
            src = None
            for gap in (4, 12, 30, 60, 120, 250, 500):              # transplant real grain from the nearest clean stretch
                for sg in (1, -1):
                    sc = cols + sg * (w + gap)
                    if per:
                        sc = sc % Ww
                    elif sc.min() < 0 or sc.max() >= Ww:
                        continue
                    if valid[y:y + h][:, sc].all() and float(D[y:y + h][:, sc].std()) <= 1.5 * sd:
                        src = sc
                        break
                if src is not None:
                    break
            if src is not None:
                Df[y:y + h, x:x + w][mine] = D[y:y + h][:, src][mine]
            else:
                nz = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.8)
                Df[y:y + h, x:x + w][mine] = (nz / max(float(nz.std()), 1e-6) * sd)[mine]
        F = S_.copy()
        F[H] = (Lf + grain * Df)[H]
        blk = out[r0:r1]
        blk[:, idx] = F
    return out


# ======================================================================================================================
#  2-D (non-rim) halo growth + radial profile
# ======================================================================================================================
def _radial_offset(plane, rr, valid, rim_zone, rim_band):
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
    taper = np.clip((rr[inside] + rim_zone) / 10.0, 0, 1)
    off[inside] = (prof[bi] * taper).astype(np.float32)
    return off


def _halo_grow_2d(a, hole, zone, skip, ring, k, iters, margin):
    """same idea as _polar_grow for ordinary (non-rim) areas. `skip` = pixels that must not be added (handled by the polar pass)"""
    H_, W_ = hole.shape
    n, gl, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(hole.astype(np.uint8), _rect(margin // 2 | 1)))
    out = hole.copy()
    for i in range(1, n):
        x, y, w_, h_, _a = st[i]
        y0, y1, x0, x1 = max(y - margin, 0), min(y + h_ + margin, H_), max(x - margin, 0), min(x + w_ + margin, W_)
        sl = (slice(y0, y1), slice(x0, x1))
        ho, ar, zr, sk = out[sl].copy(), a[sl], zone[sl], skip[sl]
        if sk[ho].all():                                  # whole defect is handled by the polar pass
            continue
        for _ in range(iters):
            rg = cv2.dilate(ho.astype(np.uint8), _ell_odd(2 * ring + 1)) > 0
            add = np.zeros_like(ho)
            for z in np.unique(zr[ho]):
                unk = rg | (zr != z)
                valid = ~unk
                if valid.sum() < 500:
                    continue
                fill = _smooth_fill(ar, valid)
                res = ar - fill
                near = valid & (cv2.dilate(rg.astype(np.uint8), _rect(41)) > 0)
                T = max(k * _mad_sd(res[near]), 2.0)
                add |= rg & ~ho & (zr == z) & (res < -T) & ~sk
            if not add.any():
                break
            nn, lab = cv2.connectedComponents((add | ho).astype(np.uint8), connectivity=8)
            touched = np.unique(lab[ho]); touched = touched[touched > 0]
            add &= np.isin(lab, touched)
            if not add.any():
                break
            ho |= cv2.dilate(add.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out[sl] = ho
    return out


# ======================================================================================================================
#  TEXTURE CLONING: instead of synthesising texture, copy REAL background from the best-matching clean stretch nearby and blend
#  it in with Poisson (gradient-domain) cloning, so grain, mottling and dust-free micro-structure are real and the brightness
#  at the hole edge matches exactly.
# ======================================================================================================================
def _remap(img, x, y, interp):
    """sample img at float coordinates (any shape; long point lists are folded into a 2-D map because remap limits each side)"""
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    if x.ndim == 2 and x.shape[0] < 30000 and x.shape[1] > 1:
        return cv2.remap(img, x, y, interp, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    shp, n = x.shape, x.size
    w = 1024
    m = -(-n // w)
    xf = np.zeros(m * w, np.float32); yf = np.zeros(m * w, np.float32)
    xf[:n], yf[:n] = x.ravel(), y.ravel()
    out = cv2.remap(img, xf.reshape(m, w), yf.reshape(m, w), interp, borderMode=cv2.BORDER_REFLECT)
    return out.ravel()[:n].reshape(shp).astype(np.float32)


def _clone(src, dst, mask):
    """Poisson-clone `src` into `dst` inside `mask` (float arrays of equal shape). Returns the new dst."""
    ys, xs = np.nonzero(mask)
    bx, by, bw, bh = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    lo = float(min(src[mask].min(), dst[~mask].min()))
    hi = float(max(src[mask].max(), dst[~mask].max()))
    if hi - lo < 1:
        hi = lo + 1
    k = 255.0 / (hi - lo)
    s8 = np.clip(np.rint((src - lo) * k), 0, 255).astype(np.uint8)
    d8 = np.clip(np.rint((dst - lo) * k), 0, 255).astype(np.uint8)
    out = cv2.seamlessClone(cv2.merge([s8, s8, s8]), cv2.merge([d8, d8, d8]), mask.astype(np.uint8) * 255,
                            (int(bx + bw // 2), int(by + bh // 2)), cv2.NORMAL_CLONE)
    res = dst.copy()
    res[mask] = (out[..., 0].astype(np.float32) / k + lo)[mask]
    return res


def _rim_xy(Pz, xs, ys, du):
    """where does pixel (x, y) land when its stretch of the rim is moved `du` columns along the rim? (rim line stays on the line)"""
    dx, dy = xs - Pz.cx, ys - Pz.cy
    rho = np.hypot(dx, dy) - Pz.r
    u = np.mod(np.arctan2(dy, dx), 2 * np.pi) * (Pz.Nt / (2 * np.pi))
    v = rho - Pz._off_at(u)
    u2 = u + du
    th2 = u2 * (2 * np.pi / Pz.Nt)
    r2 = Pz.r + v + Pz._off_at(u2)
    return Pz.cx + r2 * np.cos(th2), Pz.cy + r2 * np.sin(th2)


def _despeckle(src, thr, s):
    """remove dust specks / hot spots from the source patch (they are tiny: refill them from their surroundings)"""
    bl = cv2.GaussianBlur(src, (0, 0), max(2.0, 3.0 * s))
    sp = np.abs(src - bl) > thr
    if not sp.any():
        return src
    sp = cv2.dilate(sp.astype(np.uint8), _ell_odd(int(4 * s) | 1)) > 0
    w = (~sp).astype(np.float32)
    sg = max(2.0, 4.0 * s)
    num = cv2.GaussianBlur(src * w, (0, 0), sg)
    den = cv2.GaussianBlur(w, (0, 0), sg)
    out = src.copy()
    ok = sp & (den > 0.05)
    out[ok] = (num / np.maximum(den, 1e-4))[ok]
    return out


def _pick(n, k):
    if n <= k:
        return np.arange(n)
    return np.linspace(0, n - 1, k).astype(np.int64)


def _plan_polar(lum, hp, invalid, comp_ys, comp_xs, ring_ys, ring_xs, Pz, s):
    """best shift (in columns along the rim) whose stretch of the rim looks like the surroundings of this hole"""
    H, W = lum.shape
    Dv = lum[ring_ys, ring_xs]
    rms_ring = float(np.sqrt(np.mean(hp[ring_ys, ring_xs] ** 2))) + 1e-3
    fi = _pick(comp_ys.size, 2500)
    fy, fx = comp_ys[fi].astype(np.float32), comp_xs[fi].astype(np.float32)
    ri = _pick(ring_ys.size, 9000)
    ry, rx = ring_ys[ri].astype(np.float32), ring_xs[ri].astype(np.float32)
    Dr = Dv[ri]
    allx, ally = np.concatenate([fx, rx]), np.concatenate([fy, ry])
    cy_all, cx_all = comp_ys.astype(np.float32), comp_xs.astype(np.float32)
    ext = max(float(np.ptp(comp_xs)), float(np.ptp(comp_ys)))
    dmax = int(min(Pz.Nt // 2, 3 * ext + 900 * s))
    dmin = int(max(4, 0.5 * ext))
    step = int(max(6 * s, 3))

    def evaluate(du):
        sx, sy = _rim_xy(Pz, allx, ally, du)
        if sx.min() < 2 or sy.min() < 2 or sx.max() > W - 3 or sy.max() > H - 3:
            return None
        if invalid[np.rint(sy).astype(np.int64), np.rint(sx).astype(np.int64)].any():
            return None
        nf = fx.size
        hpf = _remap(hp, sx[:nf].reshape(-1, 1), sy[:nf].reshape(-1, 1), cv2.INTER_LINEAR)
        if np.sqrt(np.mean(hpf ** 2)) > 1.6 * rms_ring + 1.0 or np.mean(np.abs(hpf) > 5 * rms_ring + 3) > 0.02:
            return None                                              # engraved number / tear / dust cluster: do not copy
        Sv = _remap(lum, sx[nf:].reshape(-1, 1), sy[nf:].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        return float(np.var(Dr - Sv)) * (1.0 + abs(du) / 4000.0)

    def clean(du):                                                    # the WHOLE patch must be free of specks
        sx, sy = _rim_xy(Pz, cx_all, cy_all, du)
        if sx.min() < 2 or sy.min() < 2 or sx.max() > W - 3 or sy.max() > H - 3:
            return False
        if invalid[np.rint(sy).astype(np.int64), np.rint(sx).astype(np.int64)].any():
            return False
        hpf = _remap(hp, sx.reshape(-1, 1), sy.reshape(-1, 1), cv2.INTER_LINEAR)
        return float(np.mean(np.abs(hpf) > 6 * rms_ring + 4)) <= 0.04    # a few specks are removed later; big structure is not copied

    cands = {}
    for du in list(range(-dmax, -dmin + 1, step)) + list(range(dmin, dmax + 1, step)):
        c = evaluate(du)
        if c is not None:
            cands[du] = c
    if not cands:
        return None
    for du0 in sorted(cands, key=cands.get)[:4]:                    # refine around the best few
        for du in range(du0 - step, du0 + step + 1, 2):
            if du not in cands:
                c = evaluate(du)
                if c is not None:
                    cands[du] = c
    for du in sorted(cands, key=cands.get)[:12]:
        if clean(du):
            return du, rms_ring
    return None


def _plan_2d(lum, hp, invalid, comp, ring, bbox, s):
    """best translation (dy, dx) for an ordinary hole, found by masked template matching on the high-passed image"""
    H, W = lum.shape
    y0, y1, x0, x1 = bbox
    ext = max(y1 - y0, x1 - x0)
    E = int(max(250 * s / 2.5, 1.2 * ext)) + 20
    sy0, sy1, sx0, sx1 = max(y0 - E, 0), min(y1 + E, H), max(x0 - E, 0), min(x1 + E, W)
    A = hp[sy0:sy1, sx0:sx1].astype(np.float32)
    inv = invalid[sy0:sy1, sx0:sx1].astype(np.float32)
    ty0, ty1, tx0, tx1 = y0 - sy0, y1 - sy0, x0 - sx0, x1 - sx0
    T = A[ty0:ty1, tx0:tx1].copy()
    Mk = ring[ty0:ty1, tx0:tx1].astype(np.float32)
    if Mk.sum() < 50 or T.shape[0] >= A.shape[0] or T.shape[1] >= A.shape[1]:
        return None
    T[Mk == 0] = 0
    cost = cv2.matchTemplate(A, T, cv2.TM_SQDIFF, mask=Mk) / float(Mk.sum())
    bad = cv2.matchTemplate(inv, np.ones(T.shape, np.float32), cv2.TM_CCORR) > 0.5
    en = cv2.boxFilter(A * A, -1, (T.shape[1], T.shape[0]), normalize=True, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    en = en[:cost.shape[0], :cost.shape[1]]
    e_ring = float((A[ty0:ty1, tx0:tx1] ** 2)[Mk > 0].mean()) + 1e-3
    bad |= en > 1.8 * e_ring + 2.0                                     # number / tear / pattern in the source window
    cost = np.where(bad, np.inf, cost)
    yy, xx = np.mgrid[0:cost.shape[0], 0:cost.shape[1]]
    cost = cost * (1.0 + np.hypot(yy - ty0, xx - tx0) / 800.0)
    fin = np.isfinite(cost)
    if not fin.any():
        return None
    flat = np.where(fin, cost, np.inf).ravel()
    k = int(min(300, fin.sum()))
    order = np.argpartition(flat, k - 1)[:k]
    order = order[np.argsort(flat[order])]
    rms_ring = float(np.sqrt(e_ring))
    for o in order:                                                    # first candidate whose WHOLE patch is free of specks
        jy, jx = np.unravel_index(int(o), cost.shape)
        win = A[jy:jy + T.shape[0], jx:jx + T.shape[1]]
        if float(np.mean(np.abs(win[comp]) > 6 * rms_ring + 4)) <= 0.04:
            return (int(jy - ty0), int(jx - tx0)), rms_ring
    return None


# ======================================================================================================================
#  MAIN FUNCTION
# ======================================================================================================================
def inpaint_neat(img, mask, circle=None, *,
                 grow=3, feather=5, halo=True, halo_k=2.5, halo_ring=5, halo_iters=4,
                 polar=True, polar_in=140, polar_out=800, polar_ramp=30, polar_sig_t=6.0, polar_sig_r=0.4, grain=1.0, rim_track=True, clone=True, clone_ring=4, clone_grow=5, clone_band=10, clone_lp=0,
                 method="auto", radius=4, blend_dist=14,
                 rim_band=8, rim_zone=60, flatten=True,
                 noise=True, noise_gain=1.0,
                 margin=80, px_scale=1.0, seed=0, return_hole=False, rim_grow=None):
    """
    Fill every masked pixel from its neighbours, artifact-free, with special care at the lens rim.

    img      uint8 / uint16 gray or colour image
    mask     defect mask (non-zero = defect); resized (nearest) if its size differs from img
    circle   (cx, cy, r) lens rim in the SAME pixel coordinates as img, or None -> rim-aware polar mode
    px_scale all pixel parameters are multiplied by this (use max(H, W) / work_size when they were tuned for 2048 px)

    grow          mask growth (px) before filling
    feather       soft-blend width (px) into the original
    halo          True = also remove the soft, pale tail of a defect that the (tight) mask leaves behind
    halo_k        a pixel next to the hole counts as halo if it is darker than the interpolated background by k x noise
                  (smaller = removes more of the tail, larger = removes less)
    halo_ring     px per growth step ; halo_iters = max number of steps
    polar         True = near the rim, fill in unrolled polar coordinates (continues the rim line / shading / dish rings
                  along the rim). False = the older 2-D method everywhere
    polar_in/out  px inside / outside the rim line that are handled by the polar fill
    polar_ramp    px over which the polar fill hands over to the 2-D fill at the edge of that band
    polar_sig_t/r smoothing along / across the rim used to measure the background anchors (px)
    clone         True = copy REAL background texture from the best-matching clean stretch nearby and Poisson-blend it in
                  (keeps grain / mottling / brightness exactly like the surroundings); False = smooth interpolation only
    clone_grow    px (2048 scale) the cloned area extends beyond the hole, so its edge lies where the defect's soft tail is gone
    clone_lp      px (2048 scale): the cloned patch contributes detail finer than this; the larger-scale brightness comes from the
                  boundary-matched smooth fill (prevents bright / dark leaks from the source). Smaller = more of the source's mottling; 0 = off (default)
    clone_band    px (2048 scale) either side of the tracked rim line that are NOT cloned but interpolated along the line
                  (a copied rim stretch can never match the exact line position)
    clone_ring    px (at 2048 scale) of surrounding pixels that are matched when choosing the source
    rim_track     True = follow the real rim line (it wobbles a few px around the fitted circle) so it is continued as ONE line
    grain         1 = transplant the real grain from the nearest clean stretch, 0 = smooth
    method, radius, blend_dist   2-D method (outside the polar band): "auto" | "telea" | "ns" | "smooth"
    rim_band, rim_zone, flatten  2-D method near the rim (see v1 notes)
    noise, noise_gain  grain synthesis of the 2-D method
    margin        context around each defect for the 2-D method (px)
    """
    arr = np.asarray(img)
    H, W = arr.shape[:2]
    s = float(px_scale)
    Pm = lambda v: int(round(v * s))
    grow, feather, radius, rim_band, rim_zone, margin = Pm(grow), Pm(feather), max(1, Pm(radius)), max(1, Pm(rim_band)), \
        max(5, Pm(rim_zone)), max(20, Pm(margin))
    halo_ring, polar_in, polar_out, polar_ramp = max(2, Pm(halo_ring)), Pm(polar_in), Pm(polar_out), max(1, Pm(polar_ramp))
    sig_t, sig_r = max(2.0, polar_sig_t * s), max(0.8, polar_sig_r * s)
    blend_dist = float(blend_dist) * s

    m = np.asarray(mask) > 0
    if m.ndim == 3:
        m = m.any(axis=2)
    if m.shape != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    if not m.any():
        return (arr.copy(), np.zeros((H, W), bool)) if return_hole else arr.copy()

    lum = (arr.astype(np.float32) if arr.ndim == 2 else arr.astype(np.float32).mean(axis=2))

    # ---- geometry of the rim
    use_polar = bool(circle is not None and polar and polar_in + polar_out > 20)
    rr = None
    zone = np.zeros((H, W), np.uint8)
    Pz = None
    if circle is not None:
        cx, cy, r = (float(v) for v in circle)
        yy, xx = np.ogrid[0:H, 0:W]
        rr = (np.hypot(xx - cx, yy - cy) - r).astype(np.float32)
        zone = np.where(rr < -rim_band, 0, np.where(rr <= rim_band, 1, 2)).astype(np.uint8)

    # ---- hole = mask grown by `grow`
    hole = (cv2.dilate(m.astype(np.uint8), _ell_odd(2 * grow + 1)) > 0) if grow > 0 else m.copy()
    if use_polar:                                       # unrolled strip only as wide as the defects need
        padp = halo_ring * halo_iters + int(3 * sig_r) + feather + polar_ramp + 12
        rh = rr[hole]
        rho0, rho1 = max(int(rh.min()) - padp, -polar_in), min(int(rh.max()) + padp, polar_out)
        if rho1 - rho0 >= 6:
            off = _track_rim(lum, cv2.dilate(hole.astype(np.uint8), _rect(2 * halo_ring * halo_iters + 3)) > 0, circle,
                             max(10, Pm(30)), s) if rim_track else None
            Pz = _Polar(circle, rho0, rho1, (H, W), off)
        else:
            use_polar = False

    # ---- halo-aware growth (removes the pale tail the tight mask leaves behind)
    if halo:
        inband = np.zeros((H, W), bool)
        if use_polar:
            inband = (rr > max(-polar_in, Pz.rho0) + 2) & (rr < min(polar_out, Pz.rho0 + Pz.Nr - 1) - 2)
            S = Pz.strip(lum)
            Hg = _polar_grow(Pz, S, Pz.strip_mask(hole), sig_t, sig_r, halo_ring, halo_k, halo_iters)
            cand = cv2.dilate(hole.astype(np.uint8), _rect(2 * halo_ring * halo_iters + 3)) > 0
            ys, xs = np.nonzero(cand & inband & ~hole)
            if ys.size:
                u, v, _ = Pz.coords(ys.astype(np.float32), xs.astype(np.float32))
                hit = Pz.sample_nearest(Hg, u, v)
                hole[ys[hit], xs[hit]] = True
            del S
        hole = _halo_grow_2d(lum, hole, zone, inband, halo_ring, halo_k, halo_iters, margin)

    # ---- feather: alpha = 1 on the hole, falls to 0 over `feather` px
    if feather > 0:
        dist = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3)
        alpha = np.clip(1.0 - dist / float(feather + 1), 0, 1).astype(np.float32)
    else:
        alpha = np.zeros((H, W), np.float32)
    alpha[hole] = 1.0
    region = alpha > 0

    # ---- weights of the polar fill (1 inside the band, ramping to 0 at its edges)
    wpol = np.zeros((H, W), np.float32)
    if use_polar:
        lo_b, hi_b = max(-polar_in, Pz.rho0 + 3), min(polar_out, Pz.rho0 + Pz.Nr - 4)
        wpol = np.clip(np.minimum(rr - lo_b, hi_b - rr) / float(polar_ramp), 0, 1).astype(np.float32)
        wpol[~region] = 0
    need2d = region & (wpol < 1.0)

    rng = np.random.default_rng(seed)
    planes = [arr] if arr.ndim == 2 else [arr[..., c] for c in range(arr.shape[2])]

    # ---- texture cloning plan: for every hole, find the real background patch that fits its surroundings best
    clone_plans = []
    if clone:
        hp_full = lum - cv2.GaussianBlur(lum, (0, 0), max(2.0, 3.0 * s))
        invalid = cv2.dilate(hole.astype(np.uint8), _rect(2 * Pm(2) + 1)) > 0
        invalid[:4], invalid[-4:], invalid[:, :4], invalid[:, -4:] = True, True, True, True
        rw = max(6, Pm(clone_ring))
        cg = min(Pm(clone_grow), feather)                          # the cloned area stays inside the smooth-filled (tail-free) ring
        nC, labC, stC, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
        lo_b = max(-polar_in, Pz.rho0 + 3) if use_polar else 0
        hi_b = min(polar_out, Pz.rho0 + Pz.Nr - 4) if use_polar else 0
        for i in range(1, nC):
            x, y, w_, h_, area = stC[i]
            if area < 40:
                continue
            mp = rw + cg + 8
            y0, y1, x0, x1 = y - mp, y + h_ + mp, x - mp, x + w_ + mp
            if y0 < 4 or x0 < 4 or y1 > H - 4 or x1 > W - 4:
                continue                                          # touches the image border: keep the smooth fill
            comp0 = labC[y0:y1, x0:x1] == i
            comp = (cv2.dilate(comp0.astype(np.uint8), _ell_odd(2 * cg + 1)) > 0) if cg > 0 else comp0
            kind, shift = None, None
            if use_polar:
                rc = rr[y0:y1, x0:x1][comp0]
                if np.mean((rc > lo_b) & (rc < hi_b)) > 0.5:
                    kind = "p"
                    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    dxx, dyy = gx - Pz.cx, gy - Pz.cy
                    uu = np.mod(np.arctan2(dyy, dxx), 2 * np.pi) * (Pz.Nt / (2 * np.pi))
                    vrect = np.hypot(dxx, dyy) - Pz.r - Pz._off_at(uu)
                    comp = comp & (np.abs(vrect) > Pm(clone_band))      # the rim line itself is interpolated, not copied
            if comp.sum() < 40:
                continue
            ring = (cv2.dilate(comp.astype(np.uint8), _ell_odd(2 * rw + 1)) > 0) & ~comp & ~invalid[y0:y1, x0:x1]
            if ring.sum() < 80:
                continue
            ys_c, xs_c = np.nonzero(comp)
            ys_c, xs_c = ys_c + y0, xs_c + x0
            if kind == "p":
                ys_r, xs_r = np.nonzero(ring)
                shift = _plan_polar(lum, hp_full, invalid, ys_c, xs_c, ys_r + y0, xs_r + x0, Pz, s)
            else:
                kind = "t"
                inv2 = invalid
                if circle is not None:                            # a source must lie on the same side of the rim as the hole
                    zc = int(np.bincount(zone[y0:y1, x0:x1][comp0]).argmax())
                    inv2 = invalid | (zone != zc)
                shift = _plan_2d(lum, hp_full, inv2, comp, ring, (y0, y1, x0, x1), s)
            if shift is not None:
                clone_plans.append((y0, y1, x0, x1, comp, kind, shift[0], shift[1]))
        del hp_full

    # strip coordinates of the pixels that the polar fill replaces
    if use_polar:
        pys, pxs = np.nonzero(region & (wpol > 0))
        pu, pv, _ = Pz.coords(pys.astype(np.float32), pxs.astype(np.float32))
        pw = wpol[pys, pxs]
        Hs = Pz.strip_mask(region)

    n, gl, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(need2d.astype(np.uint8), _rect(margin // 2 | 1)))
    out_planes = []
    for plane in planes:
        rng = np.random.default_rng(seed)                     # same grain for every colour channel (no chroma noise)
        pf = plane.astype(np.float32)
        # ---------- 2-D fill (outside the polar band / in the ramp)
        res = pf.copy()
        if n > 1:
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
                own_all = need2d[sl] & (gl[sl] == i)
                for z in np.unique(zr[own_all]):
                    tgt = fr & (zr == z)
                    unknown = tgt | (zr != z) if circle is not None else tgt
                    valid = ~unknown
                    if valid.sum() < 50:
                        unknown = tgt
                        valid = ~unknown
                        if valid.sum() < 50:
                            continue
                    fill = _fill(ar, valid, method, radius, blend_dist)
                    put = tgt & own_all
                    if noise and noise_gain > 0:
                        d_in = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
                        ringv = valid & (d_in >= 3) & (d_in <= 25)
                        if ringv.sum() > 100:
                            hp = ar - cv2.GaussianBlur(ar, (0, 0), 1.5)
                            sd = _mad_sd(hp[ringv])
                            nz = cv2.GaussianBlur(rng.standard_normal(ar.shape).astype(np.float32), (0, 0), 0.7)
                            nz *= 1.0 / max(float(nz.std()), 1e-6)
                            d_out = cv2.distanceTransform(unknown.astype(np.uint8), cv2.DIST_L2, 3)
                            fill = fill + nz * sd * noise_gain * np.clip(d_out / 3.0, 0, 1)
                    sub = res[sl]
                    sub[put] = fill[put]
            res = res + off
        # ---------- polar fill (rim band)
        if use_polar and pys.size:
            S = Pz.strip(pf)
            F = _polar_fill(Pz, S, Hs, sig_t, sig_r, rng, grain)
            F = np.where(Hs, F, S)
            pval = Pz.sample(F, pu, pv)
            res[pys, pxs] = pw * pval + (1.0 - pw) * res[pys, pxs]
            del S, F
        # ---------- texture clone (real background copied in, Poisson-blended)
        if clone_plans:
            base = pf.copy()
            base[region] = res[region]                        # smooth fill first: it supplies the rim-line band and the TAIL-FREE values
                                                              # that the clone's edge is matched to (original pixels still carry the tail)
            done = np.zeros((H, W), bool)
            for (y0, y1, x0, x1, comp, kind, shift, rms) in clone_plans:
                if kind == "p":
                    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    sx, sy = _rim_xy(Pz, gx, gy, shift)
                    src = _remap(pf, sx, sy, cv2.INTER_CUBIC)
                else:
                    dy, dx = shift
                    src = pf[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
                src = _despeckle(src, 4 * rms + 2, s)
                try:
                    old = base[y0:y1, x0:x1].copy()
                    new = _clone(src, _despeckle(old, 4 * rms + 2, s), comp)   # a speck ON the boundary must not steer the clone
                    if clone_lp > 0:                              # optional: large-scale brightness from the smooth fill
                        sg = max(4.0, clone_lp * s)
                        new[comp] += (cv2.GaussianBlur(old, (0, 0), sg) - cv2.GaussianBlur(new, (0, 0), sg))[comp]
                    base[y0:y1, x0:x1] = new
                    done[y0:y1, x0:x1] |= comp
                except cv2.error:
                    continue
            if done.any():
                res[done] = base[done]                        # (alpha is left alone: the feather still fades the edge into the original)
        final = np.where(region, pf * (1 - alpha) + res * alpha, pf)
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
                        grow=p.inpaint_grow, feather=p.inpaint_feather, halo=bool(p.inpaint_halo), halo_k=p.inpaint_halo_k, halo_iters=p.inpaint_halo_iters,
                        clone=bool(p.inpaint_clone), clone_grow=p.inpaint_clone_grow, clone_band=p.inpaint_clone_band, clone_lp=p.inpaint_clone_lp,
                        polar=bool(p.inpaint_polar), polar_in=p.inpaint_polar_in, polar_out=p.inpaint_polar_out,
                        rim_track=bool(p.inpaint_rim_track), grain=p.inpaint_grain,
                        method=p.inpaint_method, radius=p.inpaint_radius, blend_dist=p.inpaint_blend_dist,
                        rim_band=p.inpaint_rim_band, rim_zone=p.inpaint_rim_zone, flatten=bool(p.inpaint_flatten),
                        noise=bool(p.inpaint_noise), noise_gain=p.inpaint_noise_gain, margin=p.inpaint_margin,
                        return_hole=True)

# ======================================================================================
#  ORIGINAL SEG_V8 SEGMENTATION LOGIC (Undisturbed)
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


def find_text(ds, p: Params):
    """Engraved numbers = a row of letter-sized outline glyphs. Glyph candidates are small compact components found at a
    FIXED darkness level (text_thr); a candidate counts as text when >= text_cluster_n similar-height glyphs sit together.
    Returns (glyph pixels incl. halo to remove, number-area zone)."""
    empty = np.zeros(ds.shape, bool)
    if p.text_cluster_n < 2:
        return empty, empty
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
        return empty, empty
    c = np.array([(x, y) for x, y, _, _ in cand]); sz = np.array([q for *_, q in cand])
    keep = []
    for x, y, l, q in cand:
        near = (np.hypot(c[:, 0] - x, c[:, 1] - y) < p.text_cluster_dist) & (sz > q / 1.8) & (sz < q * 1.8)
        if int(near.sum()) >= p.text_cluster_n:
            keep.append(l)
    if not keep:
        return empty, empty
    t = np.isin(lab, keep).astype(np.uint8)
    return cv2.dilate(t, ell(15)) > 0, cv2.dilate(t, ell(81)) > 0


def find_text_lines(g, bg, ring, pattern, inner, ds, p: Params):
    """Second number detector: engraved characters are THIN dark outlines. Find thin-line components of letter size
    (hollow / line-like, not compact dots, not long hairs) and keep them where >= text_cluster_n of them sit together.
    Works even when a letter touches a smear. Returns (character pixels incl. halo, number-area zone)."""
    empty = np.zeros(g.shape, bool)
    if p.text_cluster_n < 2 or p.text_line_thr <= 0:
        return empty, empty
    g1 = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
    bh = cv2.morphologyEx(np.clip(g1, 0, 255).astype(np.uint8), cv2.MORPH_BLACKHAT, ell(9)).astype(np.float32) \
        * (150 / np.maximum(bg, p.norm_floor))
    ln = (bh > p.text_line_thr).astype(np.uint8)
    ln[cv2.erode((ring > 0).astype(np.uint8), ell(13)) > 0] = 0            # only the rim line itself (numbers can sit close to the rim)
    if pattern.any():
        ln[cv2.dilate(pattern.astype(np.uint8), ell(15)) > 0] = 0
    ln[~inner] = 0
    ln = cv2.morphologyEx(ln, cv2.MORPH_CLOSE, ell(3))
    lab = label(ln, connectivity=2)
    cand = []
    for r in regionprops(lab):
        y0, x0, y1, x1 = r.bbox
        h, w = y1 - y0, x1 - x0
        if r.area < 30 or r.area > 4000 or not (10 <= max(h, w) <= 170) or min(h, w) < 4:
            continue
        if r.area / float(h * w) > 0.60 and r.euler_number >= 1:
            continue                                       # compact blob (dust), not an outline
        if max(h, w) / float(max(min(h, w), 1)) > p.text_line_max_aspect:
            continue                                       # long thin piece = tip / edge of a streak, not a letter
        if ds[r.slice][lab[r.slice] == r.label].max() > p.text_line_peak_max:
            continue                                       # far too dark for engraving: core of a real defect
        cand.append((r.centroid[1], r.centroid[0], r.label, max(h, w) >= 18, r.euler_number < 1, float(max(h, w))))
    if len(cand) < p.text_nb_n:
        return empty, empty
    c = np.array([(q_[0], q_[1]) for q_ in cand])
    szs = np.array([q_[5] for q_ in cand])
    bigall = np.array([q_[3] for q_ in cand])
    keep = []
    for i, (x, y, l, big, hole, sz_) in enumerate(cand):
        near = np.hypot(c[:, 0] - x, c[:, 1] - y) < p.text_nb_radius
        if int(near.sum()) < p.text_nb_n:
            continue
        bigm = near & bigall
        if int(bigm.sum()) < p.text_nb_big:
            continue
        sizes = szs[bigm]
        if sizes.std() / max(sizes.mean(), 1e-6) > p.text_nb_cv:
            continue                                       # letters of one number have about the same size
        ev = np.linalg.eigvalsh(np.cov(c[near].T))
        extent = 2.0 * float(np.sqrt(max(ev[1], 0.0)))
        if any(cand[j][4] for j in np.where(near)[0]) or extent <= p.text_group_compact:
            keep.append(l)                                 # a row of equal-sized letters with a loop letter (B 8 0 9 6 4) or very compact
    if not keep:
        return empty, empty
    t = np.isin(lab, keep).astype(np.uint8)
    return cv2.dilate(t, ell(23)) > 0, cv2.dilate(t, ell(91)) > 0


def strong_reason(r, p, peak_min, mean_min, min_area):
    """None = passes the (original) strong gates, else the reject reason."""
    if r.area > p.max_area: return "too_big"
    if r.axis_major_length < p.min_len: return "too_short"
    if r.area < min_area and not (r.axis_major_length >= p.streak_len and r.area >= p.streak_area): return "too_small"
    if r.intensity_max < peak_min: return "peak_low"
    if r.intensity_mean >= 110 or r.intensity_max >= 131: return "mean  and peak intensity greater"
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
    if r.intensity_max >= 131: return "peak intensity greater"
    if r.intensity_mean >=120 : return "mean intensity greater"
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
    free = ~rim_band
    seed_bin = ((ds > p.high) & free).astype(np.uint8)
    nseed, seedlab = cv2.connectedComponents(seed_bin)
    weak = (ds > p.low) & free
    text_pix, text_zone = find_text(ds, p)                                  # engraved numbers (darkness-based detector)
    tp2, tz2 = find_text_lines(g, bg, ring, pattern, inner, ds, p)              # engraved numbers (thin-line detector)
    text_pix = text_pix | tp2
    text_zone = text_zone | tz2
    tear_mask = None
    if p.tear_ignore:                                                       # sharp tears: thin, very dark, razor-edged lines
        g1 = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
        bh1 = cv2.morphologyEx(np.clip(g1, 0, 255).astype(np.uint8), cv2.MORPH_BLACKHAT, ell(11)).astype(np.float32) \
            * (150 / np.maximum(bg, p.norm_floor))
        ln = ((bh1 > p.tear_thr) & ~(cv2.dilate((ring > 0).astype(np.uint8), ell(7)) > 0)
              & ~(cv2.dilate(pattern.astype(np.uint8), ell(15)) > 0)).astype(np.uint8)
        ln[~inner] = 0
        ll = label(ln, connectivity=2)
        pieces = [r for r in regionprops(ll) if r.area >= 25 and r.axis_major_length >= p.tear_piece_len
                  and r.axis_minor_length <= p.tear_max_width]
        keep_t = []
        if pieces:
            pm = np.isin(ll, [r.label for r in pieces]).astype(np.uint8)
            _, gl_t = cv2.connectedComponents(cv2.dilate(pm, ell(2 * p.tear_group_gap + 1)))     # crack pieces close together = one tear
            for gi in np.unique(gl_t[pm > 0]):
                members = [r for r in pieces if gl_t[int(r.coords[0][0]), int(r.coords[0][1])] == gi]
                total = sum(r.axis_major_length for r in members)
                longest = max(r.axis_major_length for r in members)
                if longest >= p.tear_min_len or total >= p.tear_group_len:        # one long crack, or a network of short ones
                    keep_t += [r.label for r in members]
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

    removed_all = [np.zeros(ds.shape, bool)]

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
        thick = cv2.morphologyEx(mm, cv2.MORPH_OPEN, ell(p.text_protect_k))
        prot_ = cv2.dilate(thick, ell(5)) > 0                              # thick body of a defect: protected from number removal
        rem = text_pix & ~prot_
        if rem.any() and mm.any():
            n_c, l_c, st_c, _ = cv2.connectedComponentsWithStats(mm)
            for i_ in range(1, n_c):
                x_, y_, w_, h_, a_ = st_c[i_]
                y0_, y1_, x0_, x1_ = max(y_ - 2, 0), min(y_ + h_ + 2, mm.shape[0]), max(x_ - 2, 0), min(x_ + w_ + 2, mm.shape[1])
                comp = l_c[y0_:y1_, x0_:x1_] == i_
                r_ = comp & rem[y0_:y1_, x0_:x1_]
                if not r_.any():
                    continue
                n2, l2, st2, _ = cv2.connectedComponentsWithStats((comp & ~r_).astype(np.uint8))
                areas = sorted(st2[1:, cv2.CC_STAT_AREA], reverse=True)
                if len(areas) >= 2 and areas[0] >= 400 and areas[1] > 0.25 * areas[0]:
                    continue                                               # removal would split a real defect body in two: not a number
                mm[y0_:y1_, x0_:x1_][r_] = 0
                removed_all[0][y0_:y1_, x0_:x1_] |= r_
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
            op = cv2.morphologyEx(mm, cv2.MORPH_OPEN, ell(19))
            mm = np.where(text_zone, op, mm).astype(np.uint8)
        if rimzone is not None and mm.any():        # defects crossing the lens rim: grow back into the rim shading (limited, dark only)
            near = cv2.dilate(mm, ell(2 * p.rim_regrow + 1)) > 0
            thr_near = cv2.dilate(np.where(mm > 0, thr_img, 0).astype(np.float32), ell(2 * p.rim_regrow + 1))
            thr_rg = np.maximum(thr_near, p.grow_floor) * (2.5 if frac > 0 else 1.0)    # ~0.4 x the defect's peak
            add = near & rimzone & (ds_full > thr_rg) & ~text_pix
            mm = np.maximum(mm, add.astype(np.uint8))
            mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, ell(p.close_k + 6))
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
        if why is None and circle is not None and r.axis_major_length >= p.rim_hug_len \
                and r.axis_major_length / max(r.axis_minor_length, 1) >= 3.5 and r.intensity_max < p.rim_hug_peak:
            rrs = rr[sl][reg]
            if float(np.mean((rrs > -p.rim_hug_dist) & (rrs < 25))) >= 0.85:
                why = "rim_shading"
        if why is None and tear_mask is not None and tear_mask[sl][reg].mean() > p.tear_overlap:
            why = "sharp_tear"
        if why is None and r.area <= p.text_blob_max and r.intensity_max < p.text_peak_max and text_zone[sl][reg].mean() > 0.5:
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
                   confidence_pct=conf, solidity=float(r.solidity), cls=cls, mode="lens" if lens_mode else "no-lens")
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
            on_text = int((fm_ & removed_all[0]).sum())
            fm_ = fm_ & ~removed_all[0]                                     # final check: nothing may stay on a number
            if on_text and fm_.sum() < p.text_leftover_min:
                why = "part_of_number"                                     # what was left is only a fragment of the number
            else:
                out[fm_] = 1
                conf_map[fm_] = int(round(conf * 2.55))
                rec["area_px"] = float(fm_.sum()) * sc * sc
                regions.append(rec)
        cands.append(dict(rec, accepted=why is None, reason=why or "accepted"))
    out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
    if return_debug:
        return out, dict(ring=ring, pattern=pattern, circle=circle, scale=s, valid=valid, ds=ds_raw, excl=excl,
                         lens_mode=lens_mode, text=text_pix, regions=regions, candidates=cands,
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
    if "text" in dbg:                                   # detected numbers (magenta)
        z = cv2.resize(dbg["text"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (255, 0, 255), max(2, H // 1000))
    for key, col in (("ring", (255, 128, 0)), ("pattern", (0, 200, 0))):
        z = cv2.resize(dbg[key], (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col, max(2, H // 1000))
    return out


REGION_COLS = ["image", "region_id", "cx", "cy", "x0", "y0", "x1", "y1", "area_px", "length_px", "width_px",
               "peak_darkness", "mean_darkness", "confidence_pct", "solidity", "class", "mode"]
CAND_COLS = ["image", "cand_id", "accepted", "reason", "cx", "cy", "area_px", "length_px", "width_px",
             "peak_darkness", "mean_darkness", "confidence_pct", "solidity", "class"]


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
                    + [c["cls"]])
        col = (0, 200, 0) if c["accepted"] else (0, 220, 255)
        x0, y0, x1, y1 = (int(c[k]) for k in ("x0", "y0", "x1", "y1"))
        cv2.rectangle(ov, (x0, y0), (x1, y1), col, th)
        cv2.putText(ov, str(i), (x0, max(y0 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, H / 1800.0, col, th)
    write_image(outd / "dark_pixels" / f"{stem}_candidates.jpg", ov, ".jpg")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input",default=r"C:\Users\EmageVision\Downloads\ST48_WorkonContamination\ST48_WorkonContamination\lens", help="a single image file OR a folder containing images")
    ap.add_argument("-o", "--output", default="./results_v8_impaint", help="folder for results")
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
    subs = ["masks", "highlights", "dark_pixels"] + (["debug"] if a.save_debug else []) + ([] if getattr(a, 'no_inpaint', False) else ["inpainted"])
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
            
            # ---- inpaint every segmented mask
            if not getattr(a, 'no_inpaint', False):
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