#!/usr/bin/env python3
"""
Segmentation of dark smears / tears / blobs on lens images (any resolution). Small dust dots are removed (see --min-area).

INPUT can be a single image file OR a folder of images.

All size parameters are in pixels of a fixed working resolution (--work-size, default 2048,
longest side). The image is resized to that, processed, and the mask is resized back to the
original size. So parameters behave the same on 4096 px JPGs and 5120 px BMPs.

Every sensitivity value is configurable, either:
  * on the command line  (python segment_defects.py --help  lists them all), or
  * in a JSON file       (--config params.json; CLI flags override the file)
  * dump the current values with --save-config params.json to get a template.

Usage:
    python segment_defects.py -i "C:\\path\\image.bmp"  -o "D:\\path\\out"      # single image
    python segment_defects.py -i "C:\\path\\folder"     -o "D:\\path\\out"      # whole folder
    python segment_defects.py -i ./images -o ./results --recursive --highlight-ext .jpg
    python segment_defects.py -i img.bmp -o ./out --low 10 --high 22 --min-area 150 --work-size 2048
    python segment_defects.py -i img.bmp -o ./out --config params.json

Output:
    <out>/masks/<name>_mask.png             binary mask, full resolution (255 = defect)
    <out>/highlights/highlight_<name>.bmp   red tint + contour on the original
    <out>/summary.csv                       image, number of regions, masked pixels
"""
import argparse, csv, json, sys
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
import cv2
import numpy as np
from skimage.measure import label, regionprops

IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# --------------------------------------------------------------------------------------
# Parameters (every value that used to be hard-coded lives here)
# --------------------------------------------------------------------------------------
def P(default, help):
    return field(default=default, metadata={"help": help})


@dataclass
class Params:
    # --- working resolution ---
    work_size: int = P(2048, "working resolution: longest image side is resized to this (px). All px values below refer to it")

    # --- background / vignette model ---
    pre_blur: float = P(2.0, "gaussian sigma applied before background estimation")
    bg_k: int = P(151, "background closing kernel; must be larger than the widest defect you want to capture")
    bg_smooth: float = P(20.0, "gaussian sigma used to smooth the estimated background")
    norm_ref: float = P(150.0, "reference brightness for brightness-normalising the darkness map")
    norm_floor: float = P(60.0, "min background brightness used in normalisation")

    # --- usable field / edges ---
    roi_thr: float = P(45.0, "min background brightness of the usable field (excludes dark vignette)")
    edge_margin: int = P(120, "ignore this many px inside the field edge, image border and lens rim")

    # --- smear detection (hysteresis on blurred darkness) ---
    smear_blur: float = P(3.0, "gaussian sigma on the darkness map; larger = only broad smears survive")
    low: float = P(11.0, "weak darkness threshold (lower = smears grow to their faint soft edges)")
    high: float = P(14.0, "strong darkness threshold (a region must reach this to be a defect)")
    close_k: int = P(15, "closing kernel joining nearby parts of one smear (px)")

    # --- dot / particle removal (component filter) ---
    min_area: int = P(2000, "regions smaller than this are treated as dust DOTS and removed (px^2). Raise to remove more dots")
    min_len: int = P(60, "regions shorter than this (major axis) are removed as dots (px)")
    peak_min: float = P(16.0, "region must contain smoothed darkness at least this high (removes faint blotches)")
    min_solidity: float = P(0.6, "drop branchy / net-like regions (clouds of connected dots). Solidity = area / convex-hull area; smears are > 0.65. Raise to remove more, 0 = off")
    max_edge_frac: float = P(0.10, "drop region if more than this fraction lies in the edge zone (rim / border artefacts)")


def add_param_args(ap):
    for f in fields(Params):
        flag = "--" + f.name.replace("_", "-")
        ap.add_argument(flag, dest=f.name, type=type(f.default), default=None,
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
    for name in vals:                      # CLI overrides file
        v = getattr(args, name, None)
        if v is not None:
            vals[name] = v
    # coerce types to match the declared defaults
    for f in fields(Params):
        vals[f.name] = type(f.default)(vals[f.name])
    return Params(**vals)


# --------------------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------------------
def read_image(p):
    """Unicode/Windows-safe read. Returns BGR uint8 or None."""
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
    """Single file -> [file]; folder -> all supported images in it."""
    if inp.is_file():
        if inp.suffix.lower() not in IMG_EXTS:
            sys.exit(f"Unsupported file type: {inp.suffix} (supported: {', '.join(sorted(IMG_EXTS))})")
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
# Algorithm
# --------------------------------------------------------------------------------------
def segment(g_full, p: Params, return_debug=False):
    H, W = g_full.shape
    s = p.work_size / max(H, W)
    g = cv2.resize(g_full, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)

    # pad so closing / blurring do not create artefacts at the image border
    pad = int(p.bg_k)
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    gb = cv2.GaussianBlur(gp, (0, 0), p.pre_blur)
    bg = cv2.morphologyEx(gb, cv2.MORPH_CLOSE, ell(p.bg_k))          # dark defects vanish, vignette stays
    bg = cv2.GaussianBlur(bg, (0, 0), p.bg_smooth).astype(np.float32)
    gb = gb[pad:-pad, pad:-pad].astype(np.float32)
    bg = bg[pad:-pad, pad:-pad]

    # usable field = bright part of the background; image border counts as outside
    fm = (bg > p.roi_thr).astype(np.uint8)
    fm[0, :] = fm[-1, :] = 0; fm[:, 0] = fm[:, -1] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(fm)
    H2, W2 = g.shape
    if n < 2:
        out = np.zeros((H, W), np.uint8)
        return (out, np.zeros_like(bg), np.zeros_like(fm)) if return_debug else out
    fm = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cn, _ = cv2.findContours(fm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fm = np.zeros_like(fm); cv2.drawContours(fm, cn, -1, 1, -1)
    dist = cv2.distanceTransform(fm, cv2.DIST_L2, 5)
    inner = (dist > p.edge_margin).astype(np.uint8)        # safe interior
    edge_zone = (fm > 0) & (inner == 0)

    # brightness-normalised darkness map
    d = np.clip(bg - gb, 0, None) * (p.norm_ref / np.maximum(bg, p.norm_floor))
    d[inner == 0] = 0

    # hysteresis on the smoothed map -> whole soft smears, not only their dark cores
    ds = cv2.GaussianBlur(d, (0, 0), p.smear_blur)
    weak = (ds > p.low).astype(np.uint8)
    _, wl = cv2.connectedComponents(weak)
    ids = np.unique(wl[ds > p.high]); ids = ids[ids > 0]
    m = np.isin(wl, ids).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(p.close_k))
    m[inner == 0] = 0

    # component filter: remove dots / particles / faint blotches
    lab = label(m); out = np.zeros_like(m)
    for r in regionprops(lab, intensity_image=ds):
        sel = lab == r.label
        if r.area < p.min_area or r.axis_major_length < p.min_len:
            continue
        if r.intensity_max < p.peak_min:
            continue
        if r.solidity < p.min_solidity:
            continue                                    # cloud / chain of connected dots, not a smear
        halo = cv2.dilate(sel.astype(np.uint8), ell(p.edge_margin // 2)) > 0   # region + surroundings
        if edge_zone[halo].sum() > p.max_edge_frac * halo.sum():
            continue                                    # sits on lens rim / image border
        out[sel] = 1
    out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
    return (out, d, fm) if return_debug else out


def highlight(color, mask, alpha=0.4):
    ov = color.copy()
    ov[mask > 0] = (0, 0, 255)
    out = cv2.addWeighted(ov, alpha, color, 1 - alpha, 0)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 0, 255), max(2, color.shape[0] // 1000))
    return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", default=r"C:\Users\EmageVision\Downloads\ST48_WorkonContamination\ST48_WorkonContamination\lens\10_surface defect 2 BF_Blue.bmp", help="a single image file OR a folder containing images")
    ap.add_argument("-o", "--output", default="./with_lens_1", help="folder for results (default ./results)")
    ap.add_argument("--recursive", action="store_true", help="when input is a folder, also search sub-folders")
    ap.add_argument("--highlight-ext", default=".bmp", choices=[".bmp", ".jpg", ".png"],
                    help="format of highlight images (default .bmp)")
    ap.add_argument("--config", help="JSON file with parameter values (CLI flags override it)")
    ap.add_argument("--save-config", help="write the effective parameters to this JSON file and exit")

    grp = ap.add_argument_group("sensitivity / size parameters (px values refer to --work-size resolution)")
    add_param_args(grp)
    a = ap.parse_args()

    params = build_params(a)
    if a.save_config:
        with open(a.save_config, "w", encoding="utf-8") as fh:
            json.dump(asdict(params), fh, indent=2)
        print(f"Parameters written to {a.save_config}")
        return

    inp, outd = Path(a.input), Path(a.output)
    files = collect_images(inp, a.recursive)
    for sub in ("masks", "highlights"):
        (outd / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for k, f in enumerate(files, 1):
        try:
            color = read_image(f)
            if color is None:
                print(f"[{k}/{len(files)}] {f.name}: unreadable, skipped")
                continue
            g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            m = segment(g, params).astype(np.uint8)
            write_image(outd / "masks" / f"{f.stem}_mask.png", m * 255, ".png")
            write_image(outd / "highlights" / f"highlight_{f.stem}{a.highlight_ext}",
                        highlight(color, m), a.highlight_ext)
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