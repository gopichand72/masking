r"""python profile_run.py [image.bmp]  -> prints the 25 slowest functions of one full run (segmentation + inpaint).
Without an argument the first image found in INPUT_PATH (set at the top of seg_v13_gpu.py) is used."""
import sys, cProfile, pstats, time
from pathlib import Path
import numpy as np, cv2
import seg_v13_gpu as S

if len(sys.argv) > 1:
    path = Path(sys.argv[1])
else:
    files = S.collect_images(Path(S.INPUT_PATH), S.RECURSIVE)
    if not files:
        sys.exit("No image found. Run: python profile_run.py <path to one image>")
    path = files[0]
print("image:", path)
img = S.read_image(path)
params = S.Params()
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
def run():
    m, dbg = S.segment(g, params, return_debug=True)
    m = m.astype(np.uint8)
    if m.sum():
        S.inpaint_from_segmentation(img, m, dbg, params)
run()                                   # warm-up (CUDA init, caches)
t = time.perf_counter(); run(); print(f"second run: {time.perf_counter()-t:.2f} s\n")
pr = cProfile.Profile(); pr.enable(); run(); pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(30)