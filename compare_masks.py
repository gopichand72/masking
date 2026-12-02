r"""python compare_masks.py [image.bmp]
Finds out whether a bad result comes from the MASK or from the INPAINTING:
  1. segments the image with your original seg_v12.py (bg_down=1, exact) and with seg_v13_gpu.py -> prints how many mask pixels differ
  2. inpaints the SAME mask with the old CPU inpainter and with the GPU inpainter, and saves a side-by-side of the biggest defect
Needs seg_v12.py, seg_v13_gpu.py, gpu_image_ops.py and gpu_inpaint.py in the same folder. Writes compare_*.png next to the script."""
import sys, time
from pathlib import Path
import numpy as np, cv2
import seg_v12 as A
import seg_v13_gpu as B

path = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(Path(B.INPUT_PATH).glob("*.bmp"))[0]
print("image:", path)
img = B.read_image(path)
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

pa = A.Params(); pa.bg_down = 1            # v12 with the exact (full-resolution) background = the "previous" behaviour
pb = B.Params()
t = time.perf_counter(); ma, da = A.segment(g, pa, return_debug=True); ta = time.perf_counter() - t
B.segment(g, pb, return_debug=True)        # warm-up
t = time.perf_counter(); mb, db = B.segment(g, pb, return_debug=True); tb = time.perf_counter() - t
ma, mb = ma > 0, mb > 0
print(f"segmentation  v12(exact) {ta:.2f}s   v13_gpu {tb:.2f}s")
print(f"mask pixels   v12 {int(ma.sum())}   v13 {int(mb.sum())}   only-v12 {int((ma & ~mb).sum())}   only-v13 {int((mb & ~ma).sum())}")
ov = img.copy(); ov[ma & ~mb] = (0, 0, 255); ov[mb & ~ma] = (0, 255, 0); ov[ma & mb] = (255, 255, 0)
cv2.imwrite("compare_mask_diff.png", ov)

if mb.any() or ma.any():
    m = (ma | mb).astype(np.uint8)
    A._GPU_OK = False
    t = time.perf_counter(); c_cpu, _ = A.inpaint_from_segmentation(img, ma.astype(np.uint8), da, pa); tc = time.perf_counter() - t
    B.inpaint_from_segmentation(img, mb.astype(np.uint8), db, pb)
    t = time.perf_counter(); c_gpu, _ = B.inpaint_from_segmentation(img, mb.astype(np.uint8), db, pb); tg = time.perf_counter() - t
    print(f"inpainting    cpu {tc:.2f}s   gpu {tg:.2f}s   (gpu active: {B._GPU_OK})")
    ys, xs = np.nonzero(m)
    cy, cx = int(ys.mean()), int(xs.mean()); r = 220
    y0, y1, x0, x1 = max(cy - r, 0), cy + r, max(cx - r, 0), cx + r
    cv2.imwrite("compare_inpaint_orig_cpu_gpu.png", np.hstack([img[y0:y1, x0:x1], c_cpu[y0:y1, x0:x1], c_gpu[y0:y1, x0:x1]]))
    print("saved compare_mask_diff.png and compare_inpaint_orig_cpu_gpu.png")
