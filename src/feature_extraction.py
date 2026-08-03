"""
feature_extraction.py
----------------------
Extract ridge-wear features from a PHOTOGRAPHED INK FINGERPRINT (blue ink on
paper, phone camera) as used in the new dataset (new_data/).

These are uncalibrated photos (unknown DPI, varying capture distance), so absolute
millimetre values are NOT reliable. We therefore compute mostly SCALE-INVARIANT
features (ratios / dimensionless indices) that stay comparable across images:

    ridge_thickness_ratio : mean ridge width / mean ridge spacing (dimensionless)
    ridge_break_index     : ridge endings per ridge-spacing of ridge length
    minutiae_visibility   : 0..1 clarity (orientation coherence x contrast)
    ridge_orientation_coherence : 0..1 mean flow consistency
    ink_area_fraction     : fraction of the print ROI covered by ridge ink
    ridge_period_px       : ridge spacing in pixels (raw; NOT scale-calibrated)
    n_endings, n_bifurcations, roi_area_px : QC / raw counts

Pipeline: isolate the blue-ink print (excludes red/pencil corner labels) ->
segment the largest ink blob -> red channel as ridge intensity -> normalise ->
orientation field -> ridge frequency -> binarise -> thin -> minutiae.
"""

from __future__ import annotations

import numpy as np
import cv2
from scipy import ndimage, signal
from skimage.morphology import skeletonize


# --------------------------------------------------------------------------- #
# Load + isolate the blue-ink fingerprint (drop paper and red/pencil labels)
# --------------------------------------------------------------------------- #
def load_and_segment(path: str, target_w: int = 600):
    """Return (ridge_gray float64, roi_mask bool) for the fingerprint region.

    ridge_gray: ridges are DARK (low) on a light background (red channel).
    roi_mask:   True over the fingerprint, False over paper / labels.
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    # downscale big phone photos for speed / consistency
    h, w = bgr.shape[:2]
    if w > target_w:
        s = target_w / w
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    b, g, r = cv2.split(bgr.astype(np.int16))
    # blue ink -> B noticeably greater than R; red pen/pencil -> not
    blueness = (b - r)
    blueness_u8 = np.clip(blueness, 0, 255).astype(np.uint8)

    # threshold the blue ink, then build a solid ROI around the print
    thr = max(8, int(0.6 * blueness_u8[blueness_u8 > 0].mean()) if (blueness_u8 > 0).any() else 8)
    ink = blueness_u8 > thr
    ink = ndimage.binary_opening(ink, structure=np.ones((3, 3)))

    # largest connected ink component = the fingerprint (labels are small/red)
    lbl, n = ndimage.label(ink)
    if n == 0:
        raise ValueError(f"no ink detected in {path}")
    sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
    biggest = int(np.argmax(sizes)) + 1
    roi = lbl == biggest

    # close gaps between ridges & fill so the ROI is the whole print area
    roi = ndimage.binary_closing(roi, structure=np.ones((15, 15)))
    roi = ndimage.binary_fill_holes(roi)
    roi = ndimage.binary_erosion(roi, structure=np.ones((5, 5)))  # trim ragged edge

    ridge_gray = r.astype(np.float64)          # ridges dark in the red channel
    return ridge_gray, roi


def normalize(img, m0=100.0, v0=100.0):
    m, v = img.mean(), max(img.var(), 1e-6)
    return np.where(img > m,
                    m0 + np.sqrt(v0 * (img - m) ** 2 / v),
                    m0 - np.sqrt(v0 * (img - m) ** 2 / v))


# --------------------------------------------------------------------------- #
# Orientation field (structure tensor) + coherence
# --------------------------------------------------------------------------- #
def orientation_field(img, block=16, smooth=4.0):
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    gxx, gyy, gxy = gx * gx, gy * gy, gx * gy
    k = block | 1
    gxx = cv2.GaussianBlur(gxx, (k, k), smooth)
    gyy = cv2.GaussianBlur(gyy, (k, k), smooth)
    gxy = cv2.GaussianBlur(gxy, (k, k), smooth)
    orientation = 0.5 * np.arctan2(2 * gxy, gxx - gyy) + np.pi / 2.0
    coherence = np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2) / (gxx + gyy + 1e-6)
    return orientation, np.clip(coherence, 0, 1)


# --------------------------------------------------------------------------- #
# Ridge frequency / spacing via block projection
# --------------------------------------------------------------------------- #
def _freq_of_block(blk, angle, min_wl, max_wl):
    rot = ndimage.rotate(blk, np.degrees(angle) + 90, reshape=False, order=1, mode="nearest")
    h = rot.shape[0]
    crop = int(round(h / np.sqrt(2)))
    off = (h - crop) // 2
    rot = rot[off:off + crop, off:off + crop]
    if rot.size == 0:
        return 0.0
    proj = np.sum(rot, axis=0); proj = proj - proj.mean()
    peaks, _ = signal.find_peaks(proj, distance=min_wl)
    if len(peaks) < 2:
        return 0.0
    wl = float(np.mean(np.diff(peaks)))
    return 1.0 / wl if min_wl <= wl <= max_wl else 0.0


def ridge_period(img, mask, orientation, block=32, min_wl=4, max_wl=30):
    """Median ridge spacing in pixels over reliable blocks (np.nan if none)."""
    rows, cols = img.shape
    periods = []
    for rr in range(0, rows - block, block):
        for cc in range(0, cols - block, block):
            if mask[rr:rr + block, cc:cc + block].mean() <= 0.6:
                continue
            f = _freq_of_block(img[rr:rr + block, cc:cc + block],
                               orientation[rr + block // 2, cc + block // 2],
                               min_wl, max_wl)
            if f > 0:
                periods.append(1.0 / f)
    return float(np.median(periods)) if periods else np.nan


# --------------------------------------------------------------------------- #
# Binarise + minutiae
# --------------------------------------------------------------------------- #
def binarize_ridges(img, mask, block=16):
    u8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bs = block * 2 + 1
    binr = cv2.adaptiveThreshold(u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, bs, 5)
    ridges = (binr > 0) & mask
    return ndimage.binary_opening(ridges, structure=np.ones((2, 2)))


def crossing_number(skeleton, mask, margin=8):
    sk = skeleton.astype(np.uint8)
    rows, cols = sk.shape
    endings, bifs = [], []
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    ys, xs = np.where(sk == 1)
    for y, x in zip(ys, xs):
        if y < margin or x < margin or y >= rows - margin or x >= cols - margin:
            continue
        if not mask[y, x]:
            continue
        vals = [sk[y + dy, x + dx] for dy, dx in nb]
        cn = sum(abs(int(vals[i]) - int(vals[(i + 1) % 8])) for i in range(8)) // 2
        if cn == 1:
            endings.append((y, x))
        elif cn == 3:
            bifs.append((y, x))
    return endings, bifs


# --------------------------------------------------------------------------- #
# Top-level
# --------------------------------------------------------------------------- #
def extract_features(path: str, debug_overlay: str | None = None) -> dict:
    raw_gray, roi = load_and_segment(path)
    img = normalize(raw_gray)

    orientation, coherence = orientation_field(img)
    period = ridge_period(img, roi, orientation)

    ridges = binarize_ridges(img, roi)
    skeleton = skeletonize(ridges)

    # ridge thickness via distance transform (half-width at skeleton)
    dist = ndimage.distance_transform_edt(ridges)
    sk_pts = skeleton & roi
    thickness_px = float(2.0 * dist[sk_pts].mean()) if sk_pts.any() else np.nan

    endings, bifs = crossing_number(skeleton, roi)
    n_end, n_bif = len(endings), len(bifs)
    ridge_len_px = float(sk_pts.sum())

    # ---- scale-invariant features -----------------------------------------
    thickness_ratio = (thickness_px / period) if period and not np.isnan(period) else np.nan
    # endings per ridge-spacing of ridge length (dimensionless)
    if ridge_len_px > 0 and period and not np.isnan(period):
        break_index = n_end * period / ridge_len_px
    else:
        break_index = np.nan

    roi_area = float(roi.sum())
    ink_fraction = float(ridges.sum()) / roi_area if roi_area else np.nan
    coh = float(coherence[roi].mean()) if roi.any() else 0.0
    contrast = float(raw_gray[roi].std() / 128.0) if roi.any() else 0.0
    visibility = float(np.clip(0.6 * coh + 0.4 * np.clip(contrast, 0, 1), 0, 1))

    if debug_overlay:
        _save_overlay(path, roi, skeleton, endings, bifs, debug_overlay)

    return {
        "ridge_thickness_ratio": round(thickness_ratio, 4) if thickness_ratio == thickness_ratio else np.nan,
        "ridge_break_index": round(break_index, 4) if break_index == break_index else np.nan,
        "minutiae_visibility": round(visibility, 4),
        "ridge_orientation_coherence": round(coh, 4),
        "ink_area_fraction": round(ink_fraction, 4) if ink_fraction == ink_fraction else np.nan,
        "ridge_period_px": round(period, 3) if period == period else np.nan,
        "ridge_thickness_px": round(thickness_px, 3) if thickness_px == thickness_px else np.nan,
        "n_endings": n_end,
        "n_bifurcations": n_bif,
        "roi_area_px": int(roi_area),
    }


def _save_overlay(path, roi, skeleton, endings, bifs, out):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    h, w = roi.shape
    bgr = cv2.resize(bgr, (w, h))
    edge = roi ^ ndimage.binary_erosion(roi, np.ones((3, 3)))
    bgr[edge] = (0, 255, 0)                 # ROI outline green
    bgr[skeleton & roi] = (0, 0, 255)       # skeleton red
    for y, x in endings:
        cv2.circle(bgr, (x, y), 3, (255, 0, 255), 1)   # endings magenta
    for y, x in bifs:
        cv2.circle(bgr, (x, y), 3, (0, 255, 255), 1)   # bifurcations yellow
    cv2.imwrite(out, bgr)


IMAGE_FEATURES = [
    "ridge_thickness_ratio", "ridge_break_index", "minutiae_visibility",
    "ridge_orientation_coherence", "ink_area_fraction", "ridge_period_px",
]


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--overlay", default=None, help="path to save a debug overlay png")
    args = ap.parse_args()
    print(json.dumps(extract_features(args.image, debug_overlay=args.overlay),
                     indent=2, default=str))
