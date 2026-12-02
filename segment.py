import cv2, numpy as np
from skimage.measure import label, regionprops

def load_gray(p):
    g = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    return g

def field_roi(g, thr=35):
    m = (cv2.GaussianBlur(g, (0, 0), 10) > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))

def darkness_map(g, roi, bg_k=151):
    f = g.copy(); f[roi == 0] = int(np.median(g[roi > 0]))
    bg = cv2.medianBlur(f, bg_k).astype(np.float32)
    d = np.clip(bg - cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.float32), 0, None)
    d[roi == 0] = 0
    return d

def pigment_zone(d, dot_thr=40, win=61, density=0.18):
    """Dense dark-dot printing: high local fraction of very dark pixels."""
    dens = cv2.blur((d > dot_thr).astype(np.float32), (win, win))
    z = (dens > density).astype(np.uint8)
    z = cv2.morphologyEx(z, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51)))
    # fill the hollow centre of the ring
    cnts, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(z); cv2.drawContours(filled, cnts, -1, 1, -1)
    return filled

def propose(g, open_k=17, low=14, high=30, min_area=500, bg_k=151):
    roi = field_roi(g)
    d = darkness_map(g, roi, bg_k)

    # Thin structures (rim line, text, hairs, dust, bubbles) vanish under a grayscale
    # opening; thick smears survive.
    d_thick = cv2.morphologyEx(d, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    strong = d_thick > high
    weak = d_thick > low
    n, lab = cv2.connectedComponents(weak.astype(np.uint8))
    keep_ids = np.unique(lab[strong]); keep_ids = keep_ids[keep_ids > 0]
    m = np.isin(lab, keep_ids).astype(np.uint8)          # hysteresis
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))  # undo opening shrink
    m &= (d > low * 0.6).astype(np.uint8)                # snap back to real dark pixels

    pig = pigment_zone(d)
    lab = label(m); out = np.zeros_like(m); info = []
    for p in regionprops(lab, intensity_image=d):
        if p.area < min_area: continue
        overlap = pig[lab == p.label].mean()
        info.append((p.label, p.area, p.mean_intensity, round(float(overlap), 2)))
        out[lab == p.label] = 1
    return out, pig, info