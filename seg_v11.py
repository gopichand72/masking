#!/usr/bin/env python3
"""
Segmentation of dark smears / tears / streaks on lens images (any resolution).

v2 changes (vs. previous version)
- the thin lens circle (rim line) is found and an exclusion band around it is removed
- the printed dot-pattern ring (large textured zone) is found and excluded completely
- huge regions are rejected (--max-area), texture-like / net-like regions are rejected
- masks are tightened to the dark core of each defect (--core-frac) instead of the faint halo
- engraved text / dust / faint blotches rejected by darkness (--peak-min, --mean-min); black round particles rejected

v3: lens rim circle is validated (full dark circle required), so no-lens images no longer get a phantom
    exclusion band cutting through smears; no-lens images automatically use the --nolens-* profile.

v4: * faint-but-real smears are accepted by a second, shape-guarded "faint" class (--faint-*)
- engraved numbers are removed (thin-stroke clusters, --text-*), smears next to them are kept
- dark lens-rim shading is cut away from the hysteresis so it can not swallow nearby defects (--rim-inner)
- every accepted region gets a confidence value (masks/*_confidence.png, ONE masks/confidence.csv for all images, summary.csv)
- dark_pixels/ folder: the darkness map and ALL candidates before filtering, with the reject reason

SPEED (this file = seg_v10_v4_1 with the masking logic UNCHANGED, results bit-identical):
    - all cv2.dilate / erode / morphologyEx calls go through an exact replacement (kernel-row decomposition with doubling tables,
      O(kernel height) instead of O(kernel area)). On the CPU it is already 2-8x faster for the big kernels (>= 45 px);
      with PyTorch-CUDA (or CuPy) the same code runs on the GPU for every kernel >= 9 px.
      A self-test against OpenCV runs at start-up; if the GPU backend is missing or the test is not identical -> automatic CPU fallback.
    - a grey image stored as 3 identical channels (bmp / jpg) is inpainted once instead of 3 times (identical output).
    - switch: USE_GPU in the settings, or --gpu / --no-gpu on the command line.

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
"""
import argparse, csv, json, sys, time
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import maximum as ndi_max
from skimage.measure import label, regionprops
from skimage.segmentation import watershed

IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# ======================================================================================
#  USER SETTINGS  -  edit the values here (True / False). No command line needed.
#  A command-line option with the same name still overrides these if you ever pass one.
# ======================================================================================
INPUT_PATH       = r"C:\Users\EmageVision\Downloads\ST48_WorkonContamination\ST48_WorkonContamination\lens"  # one image file OR a folder
OUTPUT_PATH      = "./results_v11_gpu"   # folder for the results
RECURSIVE        = False   # True = also read images in sub-folders of INPUT_PATH
USE_GPU          = True    # True = run the heavy morphology on the GPU (CuPy, or PyTorch with CUDA - already in most environments).
                           # Falls back to the CPU automatically; results are bit-identical to the CPU path

RUN_INPAINT      = True    # True = inpaint every segmented defect and save the inpainted image
                           # False = segmentation only (no inpainting, no inpainted/ folder)

SAVE_MASKS         = False  # True = masks/ folder (mask png, confidence png, confidence.csv)
SAVE_HIGHLIGHTS    = False  # True = highlights/ folder
SAVE_DARK_PIXELS   = False  # True = dark_pixels/ folder (darkness map, candidates image, candidates.csv)
SAVE_INPAINT_AREA  = False  # True = also save *_inpaint_area.png next to the inpainted image
                           # (the inpainted image itself is always saved when RUN_INPAINT is True)
SAVE_DEBUG         = False  # True = debug/ folder (overlay with text pixels, rim ring and pattern zone)
SAVE_SUMMARY       = True  # True = summary.csv
SAVE_TIMING        = True  # True = timing.csv (time of every step, masked pixels, time per masked pixel)

HIGHLIGHT_EXT    = ".bmp"  # ".bmp" | ".jpg" | ".png"   file type of the highlight images
INPAINT_EXT      = ".png"  # ".bmp" | ".jpg" | ".png"   file type of the inpainted image (png / bmp = lossless)
# ======================================================================================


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

    # ---------------- what is written to disk (true / false). Segmentation + inpainting always run; these only decide what is SAVED ----------------
    save_masks: bool = P(SAVE_MASKS, "true = write the masks/ folder (mask png, confidence png, confidence.csv); false = no masks/ folder")
    save_highlights: bool = P(SAVE_HIGHLIGHTS, "true = write the highlights/ folder; false = no highlights/ folder")
    save_dark_pixels: bool = P(SAVE_DARK_PIXELS, "true = write the dark_pixels/ folder (darkness map, candidates image, candidates.csv); false = no dark_pixels/ folder")
    save_inpaint_area: bool = P(SAVE_INPAINT_AREA, "true = ALSO write the *_inpaint_area.png next to the inpainted image; false = only the inpainted image (the inpainted image itself is always saved unless --no-inpaint)")
    save_summary: bool = P(SAVE_SUMMARY, "true = write summary.csv; false = do not write it")
    save_timing: bool = P(SAVE_TIMING, "true = write timing.csv (time of every step per image); false = do not write it (the time is still printed)")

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
    faint_peak_min: float = P(39.0, "faint class: min peak darkness")
    faint_mean_min: float = P(22.0, "faint class: min mean darkness")
    faint_min_area: int = P(250, "faint class: min area (px^2)")
    faint_min_len: int = P(25, "faint class: min major-axis length (px)")
    faint_min_width: int = P(11, "faint class: min width (minor axis, px) - thin hairlines / scratches are not smears")
    faint_min_solidity: float = P(0.80, "faint class: min solidity")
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
    text_line_max_aspect: float = P(2.8, "text (thin-line detector): letters are compact; longer / thinner pieces are streak edges")
    text_line_max_ell_aspect: float = P(6.0, "text (thin-line detector): orientation-independent shape test. A thin straight diagonal piece (streak edge) has a nearly SQUARE bounding box and slips through the bbox aspect test; its fitted ellipse is very long (>10) while engraved letters are compact (about 1.5-3). Pieces above this ratio are never text (0 = off)")
    text_line_peak_max: float = P(110.0, "text (thin-line detector): outline pieces darker than this are never text")
    text_protect_k: int = P(13, "number removal never touches the THICK part of a defect (wider than this, px): engraved strokes are thin, defect bodies are wide")
    text_group_compact: int = P(115, "text (thin-line detector): without a loop letter (B 8 0 9 6 4 ...) the fragments must be at least this compact (extent, px)")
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
    inpaint_grow: int = P(4, "inpaint: the mask is dilated by this many px before filling (removes the faint halo; bigger = touches more good pixels)")
    inpaint_clone: int = P(1, "inpaint: 1 = copy REAL background texture (grain, mottling) from the best-matching clean stretch and Poisson-blend it in, so the fill is not smooth / blurry; 0 = smooth interpolation only")
    inpaint_clone_grow: int = P(5, "inpaint: the cloned area extends this many px (2048 scale) beyond the hole, so its edge lies where the defect's tail is gone")
    inpaint_clone_band: int = P(10, "inpaint: px (2048 scale) either side of the tracked rim line that are NOT cloned but interpolated along the line")
    inpaint_clone_lp: int = P(0, "inpaint: >0 = take brightness larger than this scale (px, 2048 scale) from the smooth fill instead of the clone (use if a clone ever shows a bright / dark patch)")
    inpaint_halo: int = P(1, "inpaint: 1 = also remove the pale soft tail a tight mask leaves behind (no ghost outline); 0 = off")
    inpaint_halo_iters: int = P(4, "inpaint: how many growth steps (each ~5 px at 2048 scale) the halo removal may take; more = follows a partly-masked defect further, but risks eating real structure")
    inpaint_halo_k: float = P(2.1, "inpaint: a pixel next to the hole counts as halo when it is darker than the interpolated background by this many noise sigmas (smaller = removes more)")
    inpaint_polar: int = P(1, "inpaint: 1 = near / outside the lens rim fill in unrolled polar coordinates (continues the rim line along the rim); 0 = old 2-D fill")
    inpaint_polar_in: int = P(140, "inpaint: polar fill is used from this many px inside the rim line ...")
    inpaint_polar_out: int = P(800, "inpaint: ... to this many px outside it (deeper inside the lens the 2-D fill is used)")
    inpaint_rim_track: int = P(1, "inpaint: 1 = follow the real rim line (it drifts / wobbles away from the fitted circle) and continue it as ONE line")
    inpaint_grain: float = P(1.0, "inpaint: polar fill: 1 = transplant real grain from the nearest clean stretch, 0 = smooth")
    inpaint_feather: int = P(8, "inpaint: width (px) of the soft blend into the original (0 = hard edge, seam may show; never applied on the rim)")
    inpaint_method: str = P("auto", "inpaint: auto (Telea at the edge + smooth fill inside) | telea | ns | smooth")
    inpaint_radius: int = P(4, "inpaint: Telea/NS neighbourhood radius (px); bigger = smoother continuation but more blur")
    inpaint_blend_dist: float = P(14.0, "inpaint: depth (px) over which Telea hands over to the smooth fill (auto mode)")
    inpaint_rim_band: int = P(8, "inpaint: half-width (px) of the rim-line zone; set >= the error of the circle fit")
    inpaint_rim_zone: int = P(80, "inpaint: how far inside the lens (px) the rim shading is modelled; ~ width of the dark shading band")
    inpaint_flatten: int = P(1, "inpaint: 1 = subtract the radial rim-shading profile before filling and add it back after (0 = off)")
    inpaint_noise: int = P(1, "inpaint: 1 = re-create sensor grain in the filled area")
    inpaint_noise_gain: float = P(1.0, "inpaint: grain strength relative to the measured noise (0 = smooth / plastic, 1 = same as surroundings)")
    inpaint_margin: int = P(80, "inpaint: context (px) taken around each defect; should exceed blend_dist + feather")
    inpaint_rim_bridge: int = P(20, "inpaint: a mask that ends within this many px of the rim line is extended across the rim exclusion band, so the stub of a smear left on the rim by the segmentation is removed too (0 = off)")


def _to_bool(v):
    """accepts True/False, 1/0, and the strings true/false/yes/no/on/off/1/0"""
    if isinstance(v, bool):
        return v
    t = str(v).strip().lower()
    if t in ("1", "true", "t", "yes", "y", "on"):
        return True
    if t in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got '{v}'")


class _Stopwatch:
    """Splits one image's processing into consecutive laps. Every lap starts where the previous one ended,
    so the laps ALWAYS add up to the total (no untimed gaps)."""
    def __init__(self):
        self.t0 = self.t = time.perf_counter()
        self.d = {}

    def lap(self, name):
        n = time.perf_counter()
        self.d[name] = self.d.get(name, 0.0) + (n - self.t)
        self.t = n

    def total(self):
        return self.t - self.t0


def add_param_args(ap):
    for f in fields(Params):
        ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name,
                        type=_to_bool if isinstance(f.default, bool) else type(f.default), default=None,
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
        vals[f.name] = _to_bool(vals[f.name]) if isinstance(f.default, bool) else type(f.default)(vals[f.name])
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
#  GPU / FAST MORPHOLOGY  (exact replacement for cv2.dilate / cv2.erode / cv2.morphologyEx)
#  The big elliptical kernels (up to 151 px) make OpenCV's brute-force morphology the slowest part of the whole
#  pipeline (cost ~ kernel_area). The same result is computed here as: for every row of the kernel one horizontal window
#  max/min (from doubling tables, O(1) per pixel) shifted vertically and accumulated  ->  cost ~ kernel_height.
#  The code is written for any array module (numpy or CuPy) and gives BIT-IDENTICAL results to OpenCV (checked for
#  uint8 / float32, binary / grey, odd / even kernels). With CuPy it runs on the GPU. Nothing in the masking logic changes.
# ======================================================================================
_GXP = None                                         # GPU array backend (CuPy or PyTorch-CUDA), set by gpu_init()
_GPU_ON = False                                     # switched on by gpu_init()
_GPU_MIN_PIXELS = 150_000                           # smaller images are faster on the CPU (transfer cost)
_GPU_MIN_KERNEL = 9                                 # small kernels are faster in OpenCV


class _TorchXP:
    """Tiny numpy-like adapter so the SAME morphology code runs on PyTorch CUDA tensors (torch is already installed with most
    deep-learning environments, so no extra package is needed)."""
    def __init__(self, torch):
        self.t = torch
        self.dev = torch.device("cuda")
        self._dt = {np.dtype(np.uint8): torch.uint8, np.dtype(np.float32): torch.float32}
    def full(self, shape, value, dtype):
        return self.t.full(shape, value, dtype=self._dt[np.dtype(dtype)], device=self.dev)
    def maximum(self, a, b, out=None):
        return self.t.maximum(a, b) if out is None else self.t.maximum(a, b, out=out)
    def minimum(self, a, b, out=None):
        return self.t.minimum(a, b) if out is None else self.t.minimum(a, b, out=out)
    def copy(self, a):
        return a.clone()
    def asarray(self, a):
        return self.t.from_numpy(np.ascontiguousarray(a)).to(self.dev)
    def asnumpy(self, a):
        return a.cpu().numpy()


class _CupyXP:
    def __init__(self, cp):
        self.cp = cp
    def full(self, shape, value, dtype):
        return self.cp.full(shape, value, dtype=dtype)
    def maximum(self, a, b, out=None):
        return self.cp.maximum(a, b) if out is None else self.cp.maximum(a, b, out=out)
    def minimum(self, a, b, out=None):
        return self.cp.minimum(a, b) if out is None else self.cp.minimum(a, b, out=out)
    def copy(self, a):
        return a.copy()
    def asarray(self, a):
        return self.cp.asarray(a)
    def asnumpy(self, a):
        return self.cp.asnumpy(a)


class _NumpyXP:
    full = staticmethod(lambda shape, value, dtype: np.full(shape, value, dtype=dtype))
    maximum = staticmethod(np.maximum)
    minimum = staticmethod(np.minimum)
    copy = staticmethod(lambda a: a.copy())
    asarray = staticmethod(np.asarray)
    asnumpy = staticmethod(np.asarray)


def _detect_gpu_backend():
    """CuPy if installed, else PyTorch with CUDA. Returns (backend, device name) or (None, reason)."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            return _CupyXP(cp), cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return _TorchXP(torch), torch.cuda.get_device_name(0)
        return None, "PyTorch found but torch.cuda.is_available() is False"
    except Exception:
        return None, "neither CuPy nor PyTorch (CUDA) found"


def _kernel_rows(kernel):
    """[(dy, lo, hi), ...] : for every kernel row the contiguous runs of ones as x-offsets (OpenCV anchor = size // 2)."""
    kh, kw = kernel.shape[:2]
    ay, ax = kh // 2, kw // 2
    rows = []
    for j in range(kh):
        nz = np.nonzero(kernel[j])[0]
        if nz.size == 0:
            continue
        cut = np.nonzero(np.diff(nz) > 1)[0] + 1
        for run in np.split(nz, cut):
            rows.append((j - ay, int(run[0]) - ax, int(run[-1]) - ax))
    return rows


def _morph_chord(xp, a, kernel, erode, npdt):
    """dilate (erode=False) or erode (erode=True) of the 2-D array `a` (dtype npdt) by `kernel`, OpenCV semantics (border = +-inf)."""
    op = xp.minimum if erode else xp.maximum
    H, W = a.shape
    rows = _kernel_rows(kernel)
    if not rows:
        return xp.copy(a)
    if np.issubdtype(npdt, np.integer):
        info = np.iinfo(npdt); border = int(info.max if erode else info.min)
    else:
        border = float("inf") if erode else float("-inf")
    Py = max(abs(r[0]) for r in rows)
    Px = max(max(abs(r[1]), abs(r[2])) for r in rows)
    ap = xp.full((H + 2 * Py, W + 2 * Px), border, dtype=npdt)
    ap[Py:Py + H, Px:Px + W] = a
    jmax = max(int(np.floor(np.log2(r[2] - r[1] + 1))) for r in rows)
    T = [ap]                                        # T[j][:, x] = op over ap[:, x : x + 2**j]
    for j in range(1, jmax + 1):
        s = 1 << (j - 1)
        prev = T[-1]
        T.append(op(prev[:, :-s], prev[:, s:]))
    groups = {}
    for dy, lo, hi in rows:
        groups.setdefault((lo, hi), []).append(dy)
    out = None
    for (lo, hi), dys in groups.items():
        n = hi - lo + 1
        j = int(np.floor(np.log2(n)))
        t = T[j]
        c0 = Px + lo
        c1 = Px + hi - (1 << j) + 1
        hm = op(t[:, c0:c0 + W], t[:, c1:c1 + W])           # horizontal window op, all (padded) rows
        for dy in dys:
            seg = hm[Py + dy:Py + dy + H]
            if out is None:
                out = xp.copy(seg)
            else:
                op(out, seg, out=out)
    return out


_CPU_CHORD_MIN_KERNEL = 45                          # without a GPU the chord algorithm beats OpenCV from this kernel size on


def _backend_for(src, kernel):
    """_GXP (GPU), _NumpyXP (fast CPU chord algorithm) or None (plain OpenCV)."""
    if src.ndim != 2 or src.dtype not in (np.uint8, np.float32) or src.size < _GPU_MIN_PIXELS:
        return None
    mk = min(kernel.shape[:2])
    if _GPU_ON and mk >= _GPU_MIN_KERNEL:
        return _GXP
    if mk >= _CPU_CHORD_MIN_KERNEL:
        return _NumpyXP
    return None


def _run_ops(xp, src, kernel, ops):
    """ops: string of 'd' (dilate) / 'e' (erode) applied in order; returns a host (numpy) array."""
    d = xp.asarray(src)
    for o in ops:
        d = _morph_chord(xp, d, kernel, o == 'e', src.dtype)
    return xp.asnumpy(d)


def _try_fast(src, kernel, ops):
    """Fast path; returns None when it is not applicable or the GPU failed (then OpenCV is used, same result)."""
    global _GPU_ON
    xp = _backend_for(src, kernel)
    if xp is None:
        return None
    try:
        return _run_ops(xp, src, kernel, ops)
    except Exception as e:                           # e.g. GPU out of memory -> never stop the run, fall back to OpenCV
        if xp is not _NumpyXP:
            _GPU_ON = False
            print(f"[gpu] error ({e}) -> switching to the CPU path")
            return _try_fast(src, kernel, ops)
        return None


def _gdilate(src, kernel, *args, **kw):
    if not args and not kw:
        r = _try_fast(src, kernel, 'd')
        if r is not None:
            return r
    return cv2.dilate(src, kernel, *args, **kw)


def _gerode(src, kernel, *args, **kw):
    if not args and not kw:
        r = _try_fast(src, kernel, 'e')
        if r is not None:
            return r
    return cv2.erode(src, kernel, *args, **kw)


def _gmorph(src, op, kernel, *args, **kw):
    if not args and not kw and op in (cv2.MORPH_CLOSE, cv2.MORPH_OPEN, cv2.MORPH_BLACKHAT):
        r = _try_fast(src, kernel, 'ed' if op == cv2.MORPH_OPEN else 'de')
        if r is not None:
            return r - src if op == cv2.MORPH_BLACKHAT else r    # closing >= src: no saturation / sign issue
    return cv2.morphologyEx(src, op, kernel, *args, **kw)


def gpu_init(use_gpu=True, verbose=True):
    """Switch the GPU morphology on if CuPy or PyTorch-CUDA is there AND a self-test against OpenCV is bit-identical."""
    global _GPU_ON, _GXP
    _GPU_ON, _GXP = False, None
    if not use_gpu:
        if verbose: print("[gpu] disabled (CPU)")
        return False
    xp, info = _detect_gpu_backend()
    if xp is None:
        if verbose: print(f"[gpu] no usable GPU ({info}) -> running on the CPU, results are identical")
        return False
    try:
        rng = np.random.default_rng(0)
        ok = True
        for dt in (np.uint8, np.float32):
            a = (rng.random((600, 700)) * 255).astype(dt)
            b = (rng.random((600, 700)) > 0.97).astype(dt)
            for k in (9, 31, 40):
                K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                for arr in (a, b):
                    ok &= np.array_equal(_run_ops(xp, arr, K, 'd'), cv2.dilate(arr, K))
                    ok &= np.array_equal(_run_ops(xp, arr, K, 'e'), cv2.erode(arr, K))
                    ok &= np.array_equal(_run_ops(xp, arr, K, 'de'), cv2.morphologyEx(arr, cv2.MORPH_CLOSE, K))
                    ok &= np.array_equal(_run_ops(xp, arr, K, 'ed'), cv2.morphologyEx(arr, cv2.MORPH_OPEN, K))
        if not ok:
            raise RuntimeError("GPU morphology differs from OpenCV")
        _GXP, _GPU_ON = xp, True
        if verbose: print(f"[gpu] ON: {info} via {type(xp).__name__[1:-2]} (self-test identical to OpenCV)")
    except Exception as e:
        _GPU_ON, _GXP = False, None
        if verbose: print(f"[gpu] self-test failed ({e}) -> running on the CPU")
    return _GPU_ON


def _ell_odd(k):
    k = max(1, int(k)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

def _rect(k):
    k = max(1, int(k)) | 1
    return np.ones((k, k), np.uint8)

def _smooth_fill(a, valid):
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

class _Polar:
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
        return zero
    S = cv2.remap(lum.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    bad = cv2.remap(hole.astype(np.uint8) * 255, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 8
    badc = bad.any(0)
    pad = int(60 * s)
    # --- seam fix: the strip starts/ends at theta=0 and the Viterbi path below is NOT periodic.
    # If the hole touches the seam, the path jumps there (visible step in the rim). Rotate the
    # strip so the seam lies in the middle of the longest clean stretch, track, rotate back.
    shift = 0
    if badc[:pad].any() or badc[-pad:].any():
        gd = ~badc
        if gd.any():
            gg = np.concatenate([gd, gd]).astype(np.int8)
            best_len, best_mid, run = 0, 0, 0
            for i_ in range(gg.size):
                run = run + 1 if gg[i_] else 0
                if run > best_len and run <= Nt:
                    best_len, best_mid = run, i_ - run // 2
            shift = int(best_mid % Nt)
    if shift:
        S = np.roll(S, -shift, axis=1)
        badc = np.roll(badc, -shift)
    Sp = np.concatenate([S[:, -pad:], S, S[:, :pad]], axis=1)
    bp = np.concatenate([badc[-pad:], badc, badc[:pad]])
    Ss = cv2.GaussianBlur(Sp, (0, 0), sigmaX=2 * s, sigmaY=1.0 * s)
    ref = np.percentile(Ss, 80, axis=0)
    d = np.clip((ref[None, :] - Ss) / np.maximum(ref[None, :], 20.0), 0, 1)

    corridor_lim = max(6.0 * s, min(0.35 * wl, 12.0 * s))
    corridor = np.abs(rho) <= corridor_lim
    if corridor.any():
        d = np.where(corridor[:, None], d, 0.0)

    good = ~bp
    if good.sum() < 0.2 * bp.size or float(np.median(d.max(0)[good])) < 0.15:
        return zero
    cost = -d
    cost[:, bp] = 0.0
    cost += 0.05 * np.abs(rho)[:, None] / max(float(wl), 1.0)
    lam = 0.75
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
    ww = np.exp(-0.5 * ((rho[:, None] - y[None, :]) / (6.0 * s)) ** 2) * d
    yc = (ww * rho[:, None]).sum(0) / np.maximum(ww.sum(0), 1e-6)
    yc = np.where(bp | (ww.sum(0) < 1e-3), y, yc)

    k = int(max(32 * s, 17)) | 1
    yc = cv2.GaussianBlur(yc.astype(np.float32)[None, :], (0, 0), sigmaX=k / 2.5, sigmaY=0.01)[0]
    max_off = min(0.45 * wl, max(8.0 * s, 14.0))
    res = np.clip(yc[pad:-pad], -max_off, max_off).astype(np.float32)
    return np.roll(res, shift) if shift else res

def _blur_norm(S, valid, sig_t, sig_r, periodic):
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
    good = valid
    g = np.abs(np.gradient(cv2.GaussianBlur(S, (0, 0), 1.0), axis=0))
    for _ in range(2):
        Lrow = _blur_norm(S, good, sig_t, 0.3, periodic)
        res = S - Lrow
        sd = _mad_sd(res[valid][::7])
        good = valid & (np.abs(res) <= max(3.5 * sd, 3.0) + 2.5 * g)
    return _blur_norm(S, good, sig_t, sig_r, periodic)

def _interp_rows(L, valid, hole, period, fallback):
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
    out = hole.copy()
    margin = int(6 * sig_t) + ring * iters + 20
    for idx, r0, r1, per in _windows(hole, Pz.Nt, margin, ring * iters + int(3 * sig_r) + 6):
        S_, ins, H = S[r0:r1][:, idx], Pz.inside[r0:r1][:, idx], hole[r0:r1][:, idx].copy()
        for _ in range(iters):
            rg = _gdilate(H.astype(np.uint8), _ell_odd(2 * ring + 1)) > 0
            valid = ~rg & ins
            if valid.sum() < 2000:
                break
            L = _robust_L(S_, valid, sig_t, sig_r, per)
            Lf = _interp_rows(L, valid, rg, Pz.Nt if per else None, float(S_[valid].mean()))
            res = S_ - Lf
            near = valid & (_gdilate(rg.astype(np.uint8), _rect(41)) > 0)
            T = max(k * _mad_sd((S_ - L)[near]), 2.0)
            add = rg & ~H & ins & (res < -T)
            if not add.any():
                break
            n, lab = cv2.connectedComponents((add | H).astype(np.uint8), connectivity=8)
            touched = np.unique(lab[H]); touched = touched[touched > 0]
            add &= np.isin(lab, touched)
            if not add.any():
                break
            H |= _gdilate(add.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        blk = out[r0:r1]
        blk[:, idx] = H
    return out

def _polar_fill(Pz, S, Hs, sig_t, sig_r, rng, grain):
    out = S.copy()
    margin = int(6 * sig_t) + 60
    for idx, r0, r1, per in _windows(Hs, Pz.Nt, margin, int(3 * sig_r) + 6):
        S_, H, ins = S[r0:r1][:, idx], Hs[r0:r1][:, idx], Pz.inside[r0:r1][:, idx]
        Ww = S_.shape[1]
        valid = ~H & ins
        L = _robust_L(S_, valid, sig_t, sig_r, per)
        Lf = _interp_rows(L, valid, H, Pz.Nt if per else None, float(S_[valid].mean()) if valid.any() else 0.0)
        near = valid & (_gdilate(H.astype(np.uint8), _rect(61)) > 0)
        sd = _mad_sd((S_ - L)[near])
        D = S_ - L
        spk = _gdilate((np.abs(D) > 2.5 * sd).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        D[spk | ~valid] = 0
        Df = np.zeros_like(S_)
        n, lab, st, _ = cv2.connectedComponentsWithStats(H.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            mine = lab[y:y + h, x:x + w] == i
            cols = np.arange(x, x + w)
            src = None
            for gap in (4, 12, 30, 60, 120, 250, 500):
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
        rim_row = -Pz.rho0 - r0
        row_grid = np.arange(S_.shape[0], dtype=np.float32)[:, None]
        rim_half_w = max(4.0, 2.5 * float(sig_r))
        Df_mod = np.where(np.abs(row_grid - rim_row) <= rim_half_w, 0.0, Df)
        rim_damp = np.clip(np.abs(row_grid - rim_row) / 3.0, 0.25, 1.0)
        F = S_.copy()
        F[H] = (Lf + grain * Df_mod * rim_damp)[H]
        blk = out[r0:r1]
        blk[:, idx] = F
    return out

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
    H_, W_ = hole.shape
    n, gl, st, _ = cv2.connectedComponentsWithStats(_gdilate(hole.astype(np.uint8), _rect(margin // 2 | 1)))
    out = hole.copy()
    for i in range(1, n):
        x, y, w_, h_, _a = st[i]
        y0, y1, x0, x1 = max(y - margin, 0), min(y + h_ + margin, H_), max(x - margin, 0), min(x + w_ + margin, W_)
        sl = (slice(y0, y1), slice(x0, x1))
        ho, ar, zr, sk = out[sl].copy(), a[sl], zone[sl], skip[sl]
        if sk[ho].all():
            continue
        for _ in range(iters):
            rg = _gdilate(ho.astype(np.uint8), _ell_odd(2 * ring + 1)) > 0
            add = np.zeros_like(ho)
            for z in np.unique(zr[ho]):
                unk = rg | (zr != z)
                valid = ~unk
                if valid.sum() < 500:
                    continue
                fill = _smooth_fill(ar, valid)
                res = ar - fill
                near = valid & (_gdilate(rg.astype(np.uint8), _rect(41)) > 0)
                T = max(k * _mad_sd(res[near]), 2.0)
                add |= rg & ~ho & (zr == z) & (res < -T) & ~sk
            if not add.any():
                break
            nn, lab = cv2.connectedComponents((add | ho).astype(np.uint8), connectivity=8)
            touched = np.unique(lab[ho]); touched = touched[touched > 0]
            add &= np.isin(lab, touched)
            if not add.any():
                break
            ho |= _gdilate(add.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out[sl] = ho
    return out

def _remap(img, x, y, interp):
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
    dx, dy = xs - Pz.cx, ys - Pz.cy
    rho = np.hypot(dx, dy) - Pz.r
    u = np.mod(np.arctan2(dy, dx), 2 * np.pi) * (Pz.Nt / (2 * np.pi))
    v = rho - Pz._off_at(u)
    u2 = u + du
    th2 = u2 * (2 * np.pi / Pz.Nt)
    r2 = Pz.r + v + Pz._off_at(u2)
    return Pz.cx + r2 * np.cos(th2), Pz.cy + r2 * np.sin(th2)

def _despeckle(src, thr, s):
    bl = cv2.GaussianBlur(src, (0, 0), max(2.0, 3.0 * s))
    sp = np.abs(src - bl) > thr
    if not sp.any():
        return src
    sp = _gdilate(sp.astype(np.uint8), _ell_odd(int(4 * s) | 1)) > 0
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
            return None
        Sv = _remap(lum, sx[nf:].reshape(-1, 1), sy[nf:].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        return float(np.var(Dr - Sv)) * (1.0 + abs(du) / 4000.0)

    def clean(du):
        sx, sy = _rim_xy(Pz, cx_all, cy_all, du)
        if sx.min() < 2 or sy.min() < 2 or sx.max() > W - 3 or sy.max() > H - 3:
            return False
        if invalid[np.rint(sy).astype(np.int64), np.rint(sx).astype(np.int64)].any():
            return False
        hpf = _remap(hp, sx.reshape(-1, 1), sy.reshape(-1, 1), cv2.INTER_LINEAR)
        return float(np.mean(np.abs(hpf) > 6 * rms_ring + 4)) <= 0.04

    cands = {}
    for du in list(range(-dmax, -dmin + 1, step)) + list(range(dmin, dmax + 1, step)):
        c = evaluate(du)
        if c is not None:
            cands[du] = c
    if not cands:
        return None
    for du0 in sorted(cands, key=cands.get)[:4]:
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
    bad |= en > 1.8 * e_ring + 2.0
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
    for o in order:
        jy, jx = np.unravel_index(int(o), cost.shape)
        win = A[jy:jy + T.shape[0], jx:jx + T.shape[1]]
        if float(np.mean(np.abs(win[comp]) > 6 * rms_ring + 4)) <= 0.04:
            return (int(jy - ty0), int(jx - tx0)), rms_ring
    return None

def _inpaint_neat_impl(img, mask, circle=None, *,
                 grow=3, feather=5, halo=True, halo_k=2.5, halo_ring=5, halo_iters=4,
                 polar=True, polar_in=140, polar_out=800, polar_ramp=30, polar_sig_t=6.0, polar_sig_r=0.4, grain=1.0, rim_track=True, clone=True, clone_ring=4, clone_grow=5, clone_band=10, clone_lp=0,
                 method="auto", radius=4, blend_dist=14,
                 rim_band=8, rim_zone=60, flatten=True,
                 noise=True, noise_gain=1.0,
                 margin=80, px_scale=1.0, seed=0, return_hole=False, rim_grow=None):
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

    use_polar = bool(circle is not None and polar and polar_in + polar_out > 20)
    rr = None
    zone = np.zeros((H, W), np.uint8)
    Pz = None
    if circle is not None:
        cx, cy, r = (float(v) for v in circle)
        yy, xx = np.ogrid[0:H, 0:W]
        rr = (np.hypot(xx - cx, yy - cy) - r).astype(np.float32)
        zone = np.where(rr < -rim_band, 0, np.where(rr <= rim_band, 1, 2)).astype(np.uint8)

    hole = (_gdilate(m.astype(np.uint8), _ell_odd(2 * grow + 1)) > 0) if grow > 0 else m.copy()
    if use_polar:
        padp = halo_ring * halo_iters + int(3 * sig_r) + feather + polar_ramp + 12
        rh = rr[hole]
        rho0, rho1 = max(int(rh.min()) - padp, -polar_in), min(int(rh.max()) + padp, polar_out)
        if rho1 - rho0 >= 6:
            off = _track_rim(lum, _gdilate(hole.astype(np.uint8), _rect(2 * halo_ring * halo_iters + 3)) > 0, circle,
                             max(10, Pm(30)), s) if rim_track else None
            Pz = _Polar(circle, rho0, rho1, (H, W), off)
        else:
            use_polar = False

    if halo:
        inband = np.zeros((H, W), bool)
        if use_polar:
            inband = (rr > max(-polar_in, Pz.rho0) + 2) & (rr < min(polar_out, Pz.rho0 + Pz.Nr - 1) - 2)
            S = Pz.strip(lum)
            Hg = _polar_grow(Pz, S, Pz.strip_mask(hole), sig_t, sig_r, halo_ring, halo_k, halo_iters)
            cand = _gdilate(hole.astype(np.uint8), _rect(2 * halo_ring * halo_iters + 3)) > 0
            ys, xs = np.nonzero(cand & inband & ~hole)
            if ys.size:
                u, v, _ = Pz.coords(ys.astype(np.float32), xs.astype(np.float32))
                hit = Pz.sample_nearest(Hg, u, v)
                hole[ys[hit], xs[hit]] = True
            del S
        hole = _halo_grow_2d(lum, hole, zone, inband, halo_ring, halo_k, halo_iters, margin)

    if feather > 0:
        dist = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3)
        alpha = np.clip(1.0 - dist / float(feather + 1), 0, 1).astype(np.float32)
    else:
        alpha = np.zeros((H, W), np.float32)
    alpha[hole] = 1.0
    region = alpha > 0

    wpol = np.zeros((H, W), np.float32)
    if use_polar:
        lo_b, hi_b = max(-polar_in, Pz.rho0 + 3), min(polar_out, Pz.rho0 + Pz.Nr - 4)
        wpol = np.clip(np.minimum(rr - lo_b, hi_b - rr) / float(polar_ramp), 0, 1).astype(np.float32)
        wpol[~region] = 0
    need2d = region & (wpol < 1.0)

    rng = np.random.default_rng(seed)
    planes = [arr] if arr.ndim == 2 else [arr[..., c] for c in range(arr.shape[2])]

    clone_plans = []
    if clone:
        hp_full = lum - cv2.GaussianBlur(lum, (0, 0), max(2.0, 3.0 * s))
        invalid = _gdilate(hole.astype(np.uint8), _rect(2 * Pm(2) + 1)) > 0
        invalid[:4], invalid[-4:], invalid[:, :4], invalid[:, -4:] = True, True, True, True
        rw = max(6, Pm(clone_ring))
        cg = min(Pm(clone_grow), feather)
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
                continue
            comp0 = labC[y0:y1, x0:x1] == i
            comp = (_gdilate(comp0.astype(np.uint8), _ell_odd(2 * cg + 1)) > 0) if cg > 0 else comp0
            kind, shift = None, None
            if use_polar:
                rc = rr[y0:y1, x0:x1][comp0]
                if np.mean((rc > lo_b) & (rc < hi_b)) > 0.5:
                    kind = "p"
                    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    dxx, dyy = gx - Pz.cx, gy - Pz.cy
                    uu = np.mod(np.arctan2(dyy, dxx), 2 * np.pi) * (Pz.Nt / (2 * np.pi))
                    vrect = np.hypot(dxx, dyy) - Pz.r - Pz._off_at(uu)
                    comp = comp & (np.abs(vrect) > max(6.0 * s, 2.0 * Pm(clone_band)))
            if comp.sum() < 40:
                continue
            ring = (_gdilate(comp.astype(np.uint8), _ell_odd(2 * rw + 1)) > 0) & ~comp & ~invalid[y0:y1, x0:x1]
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
                if circle is not None:
                    zc = int(np.bincount(zone[y0:y1, x0:x1][comp0]).argmax())
                    inv2 = invalid | (zone != zc)
                shift = _plan_2d(lum, hp_full, inv2, comp, ring, (y0, y1, x0, x1), s)
            if shift is not None:
                clone_plans.append((y0, y1, x0, x1, comp, kind, shift[0], shift[1]))
        del hp_full

    if use_polar:
        pys, pxs = np.nonzero(region & (wpol > 0))
        pu, pv, _ = Pz.coords(pys.astype(np.float32), pxs.astype(np.float32))
        pw = wpol[pys, pxs]
        Hs = Pz.strip_mask(region)

    n, gl, st, _ = cv2.connectedComponentsWithStats(_gdilate(need2d.astype(np.uint8), _rect(margin // 2 | 1)))
    out_planes = []
    for plane in planes:
        rng = np.random.default_rng(seed)
        pf = plane.astype(np.float32)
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
        if use_polar and pys.size:
            S = Pz.strip(pf)
            F = _polar_fill(Pz, S, Hs, sig_t, sig_r, rng, grain)
            F = np.where(Hs, F, S)
            pval = Pz.sample(F, pu, pv)
            res[pys, pxs] = pw * pval + (1.0 - pw) * res[pys, pxs]
            del S, F
        if clone_plans:
            base = pf.copy()
            base[region] = res[region]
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
                    new = _clone(src, _despeckle(old, 4 * rms + 2, s), comp)
                    if clone_lp > 0:
                        sg = max(4.0, clone_lp * s)
                        new[comp] += (cv2.GaussianBlur(old, (0, 0), sg) - cv2.GaussianBlur(new, (0, 0), sg))[comp]
                    base[y0:y1, x0:x1] = new
                    done[y0:y1, x0:x1] |= comp
                except cv2.error:
                    continue
            if done.any():
                res[done] = base[done]
        final = np.where(region, pf * (1 - alpha) + res * alpha, pf)
        if np.issubdtype(plane.dtype, np.integer):
            info = np.iinfo(plane.dtype)
            final = np.clip(np.rint(final), info.min, info.max)
        out_planes.append(final.astype(plane.dtype))
    out = out_planes[0] if arr.ndim == 2 else np.stack(out_planes, axis=-1)
    return (out, region) if return_hole else out


def inpaint_neat(img, mask, circle=None, **kw):
    """Exact speed-up: a grey image stored as 3 identical channels (BGR bmp / jpg) is filled ONCE and copied to the 3 channels
    (the three per-channel fills were bit-identical copies of each other)."""
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] >= 2 and all(np.array_equal(arr[..., 0], arr[..., c]) for c in range(1, arr.shape[2])):
        res = _inpaint_neat_impl(np.ascontiguousarray(arr[..., 0]), mask, circle, **kw)
        rep = lambda o: np.repeat(o[..., None], arr.shape[2], axis=2)
        if kw.get("return_hole"):
            return rep(res[0]), res[1]
        return rep(res)
    return _inpaint_neat_impl(img, mask, circle, **kw)

# ======================================================================================
#  THE TEXT "TAKE OUT AND RESTORE" WRAPPER
# ======================================================================================
def inpaint_from_segmentation(color, mask, dbg, p: Params):
    """
    Glue: Run inpaint_neat on a segmented image.
    To perfectly preserve text: we extract the text ink, add the text zone to the
    inpainting hole so it doesn't bleed, run the smooth inpainter, and then paste
    the exact original text ink back on top of the filled area.
    """
    s = dbg.get("scale") if dbg else None
    circ = dbg.get("circle") if dbg else None
    circle = (circ[0] / s, circ[1] / s, circ[2] / s) if (circ is not None and s) else None
    px_scale = (1.0 / s) if s else max(color.shape[:2]) / float(p.work_size)

    H, W = color.shape[:2]

    # 1. Base defect mask
    m_bool = np.asarray(mask) > 0
    if m_bool.ndim == 3:
        m_bool = m_bool.any(axis=2)
    if m_bool.shape != (H, W):
        m_soft = cv2.resize(m_bool.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        m_bool = cv2.GaussianBlur(m_soft, (0, 0), max(1.0, 1.5 * px_scale)) > 0.5

    fill_mask = m_bool.copy()

    if circle is not None and p.inpaint_rim_bridge > 0 and np.any(fill_mask):
        yy, xx = np.ogrid[0:H, 0:W]
        rr = np.abs(np.hypot(xx - circle[0], yy - circle[1]) - circle[2])
        b = max(1, int(round(p.inpaint_rim_bridge * px_scale)))
        band = rr <= (p.ring_margin + 4) * px_scale
        near = _gdilate(fill_mask.astype(np.uint8), ell(2 * b + 1)) > 0
        fill_mask = fill_mask | (near & band)

    # 2. Extract Text (Take out)
    text_ink_full = None
    if dbg is not None and "text_ink" in dbg:
        raw_ink = dbg["text_ink"]

        if raw_ink is not None and raw_ink.any():
            text_ink_full = cv2.resize(raw_ink.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            near_defect = _gdilate(fill_mask.astype(np.uint8), ell(25)) > 0
            text_ink_full = _gdilate(text_ink_full.astype(np.uint8), ell(9)) > 0
            text_to_inpaint = text_ink_full & near_defect
            fill_mask |= text_to_inpaint

    # 3. Mask the area (Run the inpainter on the combined defect + text hole)
    clean, hole = inpaint_neat(color, fill_mask.astype(np.uint8), circle=circle, px_scale=px_scale,
                        grow=p.inpaint_grow, feather=p.inpaint_feather, halo=bool(p.inpaint_halo), halo_k=p.inpaint_halo_k, halo_iters=p.inpaint_halo_iters,
                        clone=bool(p.inpaint_clone), clone_grow=p.inpaint_clone_grow, clone_band=p.inpaint_clone_band, clone_lp=p.inpaint_clone_lp,
                        polar=bool(p.inpaint_polar), polar_in=p.inpaint_polar_in, polar_out=p.inpaint_polar_out,
                        rim_track=bool(p.inpaint_rim_track), grain=p.inpaint_grain,
                        method=p.inpaint_method, radius=p.inpaint_radius, blend_dist=p.inpaint_blend_dist,
                        rim_band=p.inpaint_rim_band, rim_zone=p.inpaint_rim_zone, flatten=bool(p.inpaint_flatten),
                        noise=bool(p.inpaint_noise), noise_gain=p.inpaint_noise_gain, margin=p.inpaint_margin,
                        return_hole=True)

    # 4. Restore the exact text pixels back onto the clean image
    if text_ink_full is not None:
        restore = text_ink_full & hole
        if restore.any():
            clean[restore] = color[restore]
            hole[restore] = False

    return clean, hole


# ======================================================================================
#  ORIGINAL SEG_V8 SEGMENTATION LOGIC (Undisturbed)
# ======================================================================================

def fit_circle(pts):
    """Least-squares circle through Nx2 points (x, y). Returns cx, cy, r."""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x ** 2 + y ** 2
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(c[0]), float(c[1]), float(np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1.0)))


def fit_circle_geometric(pts, init_circle, iters=3):
    """Iterative radial-inlier refinement around init_circle (cx, cy, r)."""
    if pts is None or len(pts) < 10 or init_circle is None:
        return init_circle
    xy = pts.astype(np.float64)
    cx, cy, r = (float(v) for v in init_circle)
    for idx in range(iters):
        tol = max(1.5, 4.0 * (0.65 ** idx))
        dists = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
        inl = np.abs(dists - r) <= tol
        if int(inl.sum()) < max(200, int(0.25 * len(xy))):
            break
        cx, cy, r = fit_circle(xy[inl])
    return (float(cx), float(cy), float(r))


def ransac_circle(pts, rmin, rmax, tol=3.0, iters=3000, seed=0):
    """RANSAC circle fit with tight radial inlier refinement; returns (cx, cy, r) or None."""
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
    dists = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    inl = dists < tol
    if int(inl.sum()) < 200:
        inl = dists < tol * 1.5
    refined = fit_circle(pts[inl])
    return fit_circle_geometric(pts, refined, iters=3)

def refine_circle_angular(pts, circle, n_bins=72, band=2.5):
    """Balance inliers around the circumference so localized rim marks don't bias the fit."""
    if pts is None or len(pts) < 60 or circle is None:
        return circle
    cx, cy, r = (float(v) for v in circle)
    xy = pts.astype(np.float64)
    dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
    dist = np.hypot(dx, dy)
    err = np.abs(dist - r)
    mask = err <= band
    if int(mask.sum()) < 60:
        return circle
    ang = np.mod(np.arctan2(dy[mask], dx[mask]), 2.0 * np.pi)
    bins = np.clip((ang / (2.0 * np.pi) * n_bins).astype(int), 0, n_bins - 1)
    sub_xy = xy[mask]
    sub_err = err[mask]
    picked = []
    for b in range(n_bins):
        idx = np.nonzero(bins == b)[0]
        if idx.size > 0:
            # Keep up to 15 tightest points in each angular sector
            order = idx[np.argsort(sub_err[idx])[:15]]
            picked.append(sub_xy[order])
    if not picked:
        return circle
    bal_pts = np.vstack(picked)
    if len(bal_pts) < 30:
        return circle
    refined = fit_circle(bal_pts)
    return fit_circle_geometric(pts, refined, iters=3)

def find_ring_and_pattern(gb, bg, p: Params):
    """Thin-line detector -> (ring exclusion band, pattern exclusion zone, circle)."""
    H, W = gb.shape
    gbu = np.clip(gb, 0, 255).astype(np.uint8)
    bh = _gmorph(gbu, cv2.MORPH_BLACKHAT, ell(21)).astype(np.float32) * (150 / np.maximum(bg, p.norm_floor))
    m = _gmorph((bh > 6).astype(np.uint8), cv2.MORPH_CLOSE, ell(7))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = max(H, W)
    ring = np.zeros((H, W), np.uint8)
    pattern = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= p.pattern_area:
            pattern[lab == i] = 1
    line = (bh > 11).astype(np.uint8)
    crowd = cv2.blur(line.astype(np.float32), (41, 41))
    ys, xs = np.nonzero((line > 0) & (crowd < 0.55))
    circle = None
    if len(xs) > 3000:
        circle = ransac_circle(np.c_[xs, ys], 0.27 * big, 0.38 * big,tol=2.0)
        circle = refine_circle_angular(np.c_[xs, ys], circle)
    if circle is not None:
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
        pattern = _gmorph(pattern, cv2.MORPH_CLOSE, ell(61))
        pattern = _gdilate(pattern, ell(2 * p.pattern_pad))
    return ring, pattern, circle

def find_text(ds, p: Params):
    """Engraved numbers = a row of letter-sized outline glyphs."""
    empty = np.zeros(ds.shape, bool)
    if p.text_cluster_n < 2:
        return empty, empty, empty
    mt = _gmorph((ds > p.text_thr).astype(np.uint8), cv2.MORPH_CLOSE, ell(3))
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
            continue
        if max(h, w) / float(max(min(h, w), 1)) > 3.5:
            continue
        if ds[r.slice][lab[r.slice] == r.label].max() > p.text_peak_max:
            continue
        cand.append((r.centroid[1], r.centroid[0], r.label, float(min(h, w))))
    if len(cand) < p.text_cluster_n:
        return empty, empty, empty
    c = np.array([(x, y) for x, y, _, _ in cand]); sz = np.array([q for *_, q in cand])
    keep = []
    for x, y, l, q in cand:
        near = (np.hypot(c[:, 0] - x, c[:, 1] - y) < p.text_cluster_dist) & (sz > q / 1.8) & (sz < q * 1.8)
        if int(near.sum()) >= p.text_cluster_n:
            keep.append(l)
    if not keep:
        return empty, empty, empty
    t = np.isin(lab, keep).astype(np.uint8)
    ink = _gdilate(t, ell(5)) > 0
    return _gdilate(t, ell(15)) > 0, _gdilate(t, ell(81)) > 0, ink

def find_text_lines(g, bg, ring, pattern, inner, ds, p: Params):
    """Second number detector: engraved characters are THIN dark outlines."""
    empty = np.zeros(g.shape, bool)
    if p.text_cluster_n < 2 or p.text_line_thr <= 0:
        return empty, empty, empty
    g1 = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
    bh = _gmorph(np.clip(g1, 0, 255).astype(np.uint8), cv2.MORPH_BLACKHAT, ell(9)).astype(np.float32) \
        * (150 / np.maximum(bg, p.norm_floor))
    ln = (bh > p.text_line_thr).astype(np.uint8)
    ln[_gerode((ring > 0).astype(np.uint8), ell(13)) > 0] = 0
    if pattern.any():
        ln[_gdilate(pattern.astype(np.uint8), ell(15)) > 0] = 0
    ln[~inner] = 0
    ln = _gmorph(ln, cv2.MORPH_CLOSE, ell(3))
    lab = label(ln, connectivity=2)
    cand = []
    for r in regionprops(lab):
        y0, x0, y1, x1 = r.bbox
        h, w = y1 - y0, x1 - x0
        if r.area < 30 or r.area > 4000 or not (10 <= max(h, w) <= 170) or min(h, w) < 4:
            continue
        if r.area / float(h * w) > 0.60 and r.euler_number >= 1:
            continue
        if max(h, w) / float(max(min(h, w), 1)) > p.text_line_max_aspect:
            continue
        if p.text_line_max_ell_aspect > 0 and r.axis_major_length / max(r.axis_minor_length, 1.0) > p.text_line_max_ell_aspect:
            continue
        if ds[r.slice][lab[r.slice] == r.label].max() > p.text_line_peak_max:
            continue
        cand.append((r.centroid[1], r.centroid[0], r.label, max(h, w) >= 18, r.euler_number < 1, float(max(h, w))))
    if len(cand) < p.text_nb_n:
        return empty, empty, empty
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
            continue
        ev = np.linalg.eigvalsh(np.cov(c[near].T))
        extent = 2.0 * float(np.sqrt(max(ev[1], 0.0)))
        if any(cand[j][4] for j in np.where(near)[0]) or extent <= p.text_group_compact:
            keep.append(l)
    if not keep:
        return empty, empty, empty
    t = np.isin(lab, keep).astype(np.uint8)
    merged = _gdilate(t, ell(91)) > 0
    nearby_lines = (_gdilate(t, ell(7)) > 0) & (bh > p.text_line_thr * 0.5)
    raw_ink = (t > 0) | (nearby_lines & (ds > 5) & (ds <= p.text_line_peak_max))
    ink = _gdilate(raw_ink.astype(np.uint8), ell(5)) > 0
    return _gdilate(t, ell(23)) > 0, merged, ink


def strong_reason(r, p, peak_min, mean_min, min_area):
    """None = passes the (original) strong gates, else the reject reason."""
    if r.area > p.max_area: return "too_big"
    if r.axis_major_length < p.min_len: return "too_short"
    if r.area < min_area and not (r.axis_major_length >= p.streak_len and r.area >= p.streak_area): return "too_small"
    if r.intensity_max < peak_min: return "peak_low"
    if r.intensity_max >= 131: return "peak intensity greater"
    if r.intensity_mean >= 110: return "mean  greater"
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
    if r.intensity_mean >= 120: return "mean intensity greater"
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
    bypass = fp & tt
    best = None
    for f in np.arange(fmin, fmax + 1e-6, 0.04):
        mk = (((d > max(floor, f * peak)) | bypass) & fp).astype(np.uint8)
        n_, l_ = cv2.connectedComponents(mk)
        hit = np.unique(l_[tt]); hit = hit[hit > 0]
        if not hit.size:
            continue
        mk = np.isin(l_, hit)
        edge = mk & ~(_gerode(mk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if edge.sum() < 20:
            continue
        sc = float(gm[edge].mean())
        if best is None or sc > best[0]:
            best = (sc, mk)
    if best is None:
        return footprint
    out = np.zeros_like(footprint)
    mk = _gmorph(best[1].astype(np.uint8), cv2.MORPH_CLOSE, ell(5)) > 0
    out[y0:y1, x0:x1] = (mk | tt) & fp
    return out

def segment(g_full, p: Params, return_debug=False):
    H, W = g_full.shape
    s = p.work_size / max(H, W)
    g = cv2.resize(g_full, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)

    pad = int(p.bg_k)
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    gb = cv2.GaussianBlur(gp, (0, 0), p.pre_blur)
    bg = _gmorph(gb, cv2.MORPH_CLOSE, ell(p.bg_k))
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
        rr = np.hypot(xx - circle[0], yy - circle[1]) - circle[2]
        if p.inside_only:
            excl |= rr > 0
        if p.rim_inner > 0:
            rim_band = (rr < 0) & (rr > -p.rim_inner)
    valid = inner & ~excl
    lens_mode = circle is not None or bool(pattern.any())
    peak_min, mean_min, core_frac, min_area = (p.peak_min, p.mean_min, p.core_frac, p.min_area) if lens_mode else \
        (p.nolens_peak_min, p.nolens_mean_min, p.nolens_core_frac, p.nolens_min_area)

    d = np.clip(bg - gb, 0, None) * (p.norm_ref / np.maximum(bg, p.norm_floor))
    d[~valid] = 0
    ds = cv2.GaussianBlur(d, (0, 0), p.smear_blur)
    ds[~valid] = 0
    ds_raw = ds.copy()

    free = ~rim_band
    seed_bin = ((ds > p.high) & free).astype(np.uint8)
    nseed, seedlab = cv2.connectedComponents(seed_bin)
    weak = (ds > p.low) & free

    text_pix, text_zone, ink1 = find_text(ds, p)
    tp2, tz2, ink2 = find_text_lines(g, bg, ring, pattern, inner, ds, p)
    text_pix = text_pix | tp2
    text_zone = text_zone | tz2
    text_ink = ink1 | ink2

    tear_mask = None
    if p.tear_ignore:
        g1 = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
        bh1 = _gmorph(np.clip(g1, 0, 255).astype(np.uint8), cv2.MORPH_BLACKHAT, ell(11)).astype(np.float32) \
            * (150 / np.maximum(bg, p.norm_floor))
        ln = ((bh1 > p.tear_thr) & ~(_gdilate((ring > 0).astype(np.uint8), ell(7)) > 0)
              & ~(_gdilate(pattern.astype(np.uint8), ell(15)) > 0)).astype(np.uint8)
        ln[~inner] = 0
        ll = label(ln, connectivity=2)
        pieces = [r for r in regionprops(ll) if r.area >= 25 and r.axis_major_length >= p.tear_piece_len
                  and r.axis_minor_length <= p.tear_max_width]
        keep_t = []
        if pieces:
            pm = np.isin(ll, [r.label for r in pieces]).astype(np.uint8)
            _, gl_t = cv2.connectedComponents(_gdilate(pm, ell(2 * p.tear_group_gap + 1)))
            for gi in np.unique(gl_t[pm > 0]):
                members = [r for r in pieces if gl_t[int(r.coords[0][0]), int(r.coords[0][1])] == gi]
                total = sum(r.axis_major_length for r in members)
                longest = max(r.axis_major_length for r in members)
                if longest >= p.tear_min_len or total >= p.tear_group_len:
                    keep_t += [r.label for r in members]
        if keep_t:
            tear_mask = _gdilate(np.isin(ll, keep_t).astype(np.uint8), ell(2 * p.tear_reach + 1)) > 0
    ds_full = rimzone = None
    if p.rim_regrow > 0 and circle is not None:
        ds_full = cv2.GaussianBlur(np.clip(bg - gb, 0, None) * (p.norm_ref / np.maximum(bg, p.norm_floor)), (0, 0), p.smear_blur)
        ds_full[~inner] = 0
        rimzone = rim_band & (rr < -p.ring_margin)
    floor = max(p.low, p.grow_floor)
    if nseed > 1:
        peaks = np.asarray(ndi_max(ds, seedlab, np.arange(1, nseed)))
        reach = _gdilate(seed_bin, ell(2 * p.grow_reach + 1)) > 0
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
        for f in (0.25, 0.40):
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
        mm = _gmorph(mm.astype(np.uint8), cv2.MORPH_CLOSE, ell(p.close_k))
        mm[~valid] = 0
        thick = _gmorph(mm, cv2.MORPH_OPEN, ell(p.text_protect_k))
        prot_ = _gdilate(thick, ell(5)) > 0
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
                    continue
                mm[y0_:y1_, x0_:x1_][r_] = 0
                removed_all[0][y0_:y1_, x0_:x1_] |= r_
        if p.spur_k > 1 and mm.any():
            n_c, l_c, st_c, _ = cv2.connectedComponentsWithStats(mm)
            k_ = ell(p.spur_k)
            for i_ in range(1, n_c):
                x_, y_, w_, h_, a_ = st_c[i_]
                if a_ < 4 * p.spur_k * p.spur_k:
                    continue
                y0_, y1_, x0_, x1_ = max(y_ - 8, 0), min(y_ + h_ + 8, mm.shape[0]), max(x_ - 8, 0), min(x_ + w_ + 8, mm.shape[1])
                comp = (l_c[y0_:y1_, x0_:x1_] == i_).astype(np.uint8)
                op = _gmorph(comp, cv2.MORPH_OPEN, k_)
                if 0.5 * comp.sum() <= op.sum() < comp.sum():
                    keep_ = _gdilate(op, ell(5)) & comp
                    sub = mm[y0_:y1_, x0_:x1_]
                    sub[comp > 0] = 0
                    sub |= keep_
        if text_zone.any():
            op = _gmorph(mm, cv2.MORPH_OPEN, ell(19))
            mm = np.where(text_zone, op, mm).astype(np.uint8)
        if rimzone is not None and mm.any():
            near = _gdilate(mm, ell(2 * p.rim_regrow + 1)) > 0
            thr_near = _gdilate(np.where(mm > 0, thr_img, 0).astype(np.float32), ell(2 * p.rim_regrow + 1))
            thr_rg = np.maximum(thr_near, p.grow_floor) * (2.5 if frac > 0 else 1.0)
            add = near & rimzone & (ds_full > thr_rg) & ~text_pix
            mm = np.maximum(mm, add.astype(np.uint8))
            mm = _gmorph(mm, cv2.MORPH_CLOSE, ell(p.close_k))
        return mm

    m = build(p.detect_frac, max(floor, p.detect_floor))
    full_frac = max(core_frac, 0.20) if core_frac < p.detect_frac else core_frac
    m_full = build(full_frac, max(floor, 0.75 * p.detect_floor)) if 0 < full_frac < p.detect_frac else m
    full_lab = label(m_full)

    lab = label(m); out = np.zeros_like(m)
    conf_map = np.zeros(m.shape, np.uint8)
    regions, cands = [], []
    sc = 1.0 / s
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
            why = "hollow_ring"
        if why is None and circle is not None and r.axis_major_length >= p.rim_hug_len \
                and r.axis_major_length / max(r.axis_minor_length, 1) >= 3.5 and r.intensity_max < p.rim_hug_peak:
            rrs = rr[sl][reg]
            if float(np.mean((rrs > -p.rim_hug_dist) & (rrs < 25))) >= 0.85:
                why = "rim_shading"
        if why is None and tear_mask is not None and tear_mask[sl][reg].mean() > p.tear_overlap:
            why = "sharp_tear"
        if why is None and r.area <= p.text_blob_max and r.intensity_max < p.text_peak_max and text_zone[sl][reg].mean() > 0.5:
            why = "part_of_number"
        if why is None:
            halo = _gdilate(reg.astype(np.uint8), ell(31)) > 0
            if excl[sl][halo].mean() > p.max_excl_frac:
                why = "on_rim_or_pattern"
        conf = min(100.0, 100.0 * r.intensity_max / p.conf_ref)
        rec = dict(cx=r.centroid[1] * sc, cy=r.centroid[0] * sc,
                   x0=r.bbox[1] * sc, y0=r.bbox[0] * sc, x1=r.bbox[3] * sc, y1=r.bbox[2] * sc,
                   area_px=r.area * sc * sc, length_px=r.axis_major_length * sc, width_px=r.axis_minor_length * sc,
                   peak_darkness=float(r.intensity_max), mean_darkness=float(r.intensity_mean),
                   confidence_pct=conf, solidity=float(r.solidity), cls=cls, mode="lens" if lens_mode else "no-lens")
        if why is None:
            tight_reg = lab == r.label
            ids_f = np.unique(full_lab[sl][reg]); ids_f = ids_f[ids_f > 0]
            fm_ = np.isin(full_lab, ids_f)
            if ids_f.size and fm_.sum() <= 3.0 * r.area + 400 and fm_.sum() <= p.max_area:
                fm_ = fm_ | tight_reg
            else:
                fm_ = tight_reg.copy()

            peak_val = float(r.intensity_max)
            cut_val = max(float(p.detect_floor), 0.22 * peak_val)
            fm_ = (fm_ & (ds >= cut_val)) | tight_reg

            _, f_cc = cv2.connectedComponents(fm_.astype(np.uint8))
            keep_ids = np.unique(f_cc[lab == r.label]); keep_ids = keep_ids[keep_ids > 0]
            fm_ = np.isin(f_cc, keep_ids) | tight_reg

            if p.edge_refine:
                fm_ = refine_edge(fm_, tight_reg, ds, peak_val, cut_val,
                                  max(full_frac, 0.22), p.refine_max_frac)
            on_text = int((fm_ & removed_all[0]).sum())
            fm_ = fm_ & ~removed_all[0]
            if on_text and fm_.sum() < p.text_leftover_min:
                why = "part_of_number"
            else:
                out[fm_] = 1
                conf_map[fm_] = int(round(conf * 2.55))
                rec["area_px"] = float(fm_.sum()) * sc * sc
                regions.append(rec)
        cands.append(dict(rec, accepted=why is None, reason=why or "accepted"))
    out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
    if return_debug:
        return out, dict(ring=ring, pattern=pattern, circle=circle, scale=s, valid=valid, ds=ds_raw, excl=excl,
                         lens_mode=lens_mode, text=text_pix, text_ink=text_ink, text_zone=text_zone, regions=regions, candidates=cands,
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
    if "text" in dbg:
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
    ap.add_argument("-i", "--input", default=INPUT_PATH, help="a single image file OR a folder containing images (default: INPUT_PATH in the script)")
    ap.add_argument("-o", "--output", default=OUTPUT_PATH, help="folder for results (default: OUTPUT_PATH in the script)")
    ap.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=RECURSIVE)
    ap.add_argument("--highlight-ext", default=HIGHLIGHT_EXT, choices=[".bmp", ".jpg", ".png"])
    ap.add_argument("--inpaint-ext", default=INPAINT_EXT, choices=[".bmp", ".jpg", ".png"], help="file type of the inpainted image (png / bmp = lossless)")
    ap.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=USE_GPU, help="use the GPU (CuPy) for the heavy morphology; identical results, automatic CPU fallback")
    ap.add_argument("--no-inpaint", action="store_true", help="segmentation only, skip inpainting (overrides RUN_INPAINT)")
    ap.add_argument("--save-debug", action=argparse.BooleanOptionalAction, default=SAVE_DEBUG, help="write debug overlay showing text pixels to restore and excluded zones")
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

    gpu_init(a.gpu)
    inp, outd = Path(a.input), Path(a.output)
    files = collect_images(inp, a.recursive)
    do_inpaint = RUN_INPAINT and not getattr(a, 'no_inpaint', False)
    P_ = params
    # only the folders that are switched on are created
    subs = (["masks"] if P_.save_masks else []) + (["highlights"] if P_.save_highlights else []) \
        + (["dark_pixels"] if P_.save_dark_pixels else []) + (["debug"] if a.save_debug else []) \
        + (["inpainted"] if do_inpaint else [])
    outd.mkdir(parents=True, exist_ok=True)
    for sub in subs:
        (outd / sub).mkdir(parents=True, exist_ok=True)

    # time columns, in processing order. read + segmentation + saving + inpaint + inpaint_save + other = total
    PHASES = ["read", "segmentation", "saving", "inpaint", "inpaint_save"]
    TIME_COLS = ["image", "width", "height", "regions", "mask_pixels", "inpainted_pixels",
                 "read_s", "segmentation_s", "saving_s", "inpaint_s", "inpaint_save_s", "other_s", "total_s",
                 "ms_per_mask_pixel", "us_per_inpainted_pixel", "status"]
    rows, all_regions, all_cands, timing = [], [], [], []
    t_batch = time.perf_counter()
    for k, f in enumerate(files, 1):
        sw = _Stopwatch()
        npx = nreg = ninp = 0
        H_ = W_ = 0
        status = "ok"
        msg = f"[{k}/{len(files)}] {f.name}"
        try:
            color = read_image(f)
            sw.lap("read")
            if color is None:
                status = "unreadable"
                msg += ": unreadable, skipped"
            else:
                H_, W_ = color.shape[:2]
                g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                m, dbg = segment(g, params, return_debug=True)
                m = m.astype(np.uint8)
                npx = int(m.sum())
                nreg = int(label(m).max())
                sw.lap("segmentation")

                # ---- save the segmentation results (only what is switched on)
                if P_.save_masks:
                    write_image(outd / "masks" / f"{f.stem}_mask.png", m * 255, ".png")
                    write_image(outd / "masks" / f"{f.stem}_confidence.png", dbg["conf_map"], ".png")
                if P_.save_highlights:
                    write_image(outd / "highlights" / f"highlight_{f.stem}{a.highlight_ext}", highlight(color, m), a.highlight_ext)
                if a.save_debug:
                    write_image(outd / "debug" / f"{f.stem}_debug.jpg", debug_image(color, m, dbg), ".jpg")
                all_regions += region_rows(f.name, dbg["regions"])
                if P_.save_dark_pixels:
                    all_cands += write_candidates(outd, f.stem, color, dbg)
                pk = [r["peak_darkness"] for r in dbg["regions"]]
                cf = [r["confidence_pct"] for r in dbg["regions"]]
                sw.lap("saving")
                msg += f": {nreg} region(s), {npx} px" + (f", confidence {min(cf):.0f}-{max(cf):.0f} %" if cf else "")

                # ---- inpaint every segmented mask
                if do_inpaint:
                    if npx > 0:
                        clean, hole = inpaint_from_segmentation(color, m, dbg, params)
                    else:                       # nothing segmented -> nothing to inpaint: no time is spent on it
                        clean, hole = color, np.zeros((H_, W_), bool)
                    sw.lap("inpaint")
                    ninp = int(hole.sum())
                    write_image(outd / "inpainted" / f"{f.stem}_inpainted{a.inpaint_ext}", clean, a.inpaint_ext)
                    if P_.save_inpaint_area:
                        write_image(outd / "inpainted" / f"{f.stem}_inpaint_area.png", hole.astype(np.uint8) * 255, ".png")
                    sw.lap("inpaint_save")
                    msg += f", inpainted {ninp} px"

                rows.append([f.name, nreg, npx, "lens" if dbg["lens_mode"] else "no-lens",
                             round(min(cf), 1) if cf else "", round(max(cf), 1) if cf else "",
                             round(min(pk), 1) if pk else "", round(max(pk), 1) if pk else ""])
        except Exception as e:
            status = f"FAILED: {e}"
            msg += f": FAILED ({e})"
        finally:
            sw.lap("other")                      # everything not covered above (bookkeeping), so that the laps add up exactly
            ph = {n: round(sw.d.get(n, 0.0), 3) for n in PHASES}
            total = round(sw.total(), 3)
            other = round(total - sum(ph.values()), 3)
            timing.append([f.name, W_, H_, nreg, npx, ninp, ph["read"], ph["segmentation"], ph["saving"], ph["inpaint"],
                           ph["inpaint_save"], other, total,
                           round(1000.0 * total / npx, 4) if npx else "",
                           round(1e6 * ph["inpaint"] / ninp, 3) if ninp and ph["inpaint"] > 0 else "", status])
            if status == "ok" or status == "unreadable":
                msg += f" | {total:.1f} s (segmentation {ph['segmentation']:.1f}, inpaint {ph['inpaint']:.1f})"
                msg += f" = {1000.0 * total / npx:.3f} ms per mask pixel" if npx else ""
            print(msg)

    if P_.save_masks:
        with open(outd / "masks" / "confidence.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(REGION_COLS)
            w.writerows(all_regions)
    if P_.save_dark_pixels:
        with open(outd / "dark_pixels" / "candidates.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(CAND_COLS)
            w.writerows(all_cands)
    time_of = {r[0]: r[12] for r in timing}
    if P_.save_summary:
        with open(outd / "summary.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "regions", "mask_pixels", "mode", "conf_min_pct", "conf_max_pct", "peak_min", "peak_max", "total_time_s"])
            w.writerows([r + [time_of.get(r[0], "")] for r in rows])
    batch_s = time.perf_counter() - t_batch
    if P_.save_timing:
        with open(outd / "timing.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(TIME_COLS)
            w.writerows(timing)
            tot_px = sum(r[4] for r in timing)
            ssum = lambda c: round(sum(r[c] for r in timing), 3)
            w.writerow(["TOTAL (all images)", "", "", sum(r[3] for r in timing), tot_px, sum(r[5] for r in timing),
                        ssum(6), ssum(7), ssum(8), ssum(9), ssum(10), ssum(11), ssum(12),
                        round(1000.0 * ssum(12) / tot_px, 4) if tot_px else "", "", ""])
    cmin = [r[4] for r in rows if r[4] != ""]; cmax = [r[5] for r in rows if r[5] != ""]
    if cmin:
        print(f"\nConfidence over all segmented regions: lowest {min(cmin)} %, highest {max(cmax)} %")
    print(f"\nAll {len(files)} image(s) processed in {batch_s:.1f} s ({batch_s / max(len(files), 1):.1f} s per image on average)")
    print(f"Done. Results in: {outd.resolve()}")


if __name__ == "__main__":
    main()