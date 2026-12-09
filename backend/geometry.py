"""Page geometry estimators: sub-0.1 degree deskew and baseline-curvature polynomials.

Deskew combines two independent measurements:

1. Text-baseline projection variance, searched coarse-to-fine down to 0.025 degree steps and refined by a
   parabola through the best three scores (robust on prose pages).
2. Straight rules (table lines, header/footer rules) fitted by least squares on the pre-levelled page.  A rule's
   centre-line is measured to ~0.02 degree, so when rules are present they correct the text estimate.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def _binary_roi(gray: np.ndarray, target_w: int) -> Optional[np.ndarray]:
    h, w = gray.shape
    my, mx = int(h * 0.06), int(w * 0.06)
    roi = gray[my : h - my, mx : w - mx]
    if roi.size == 0:
        return None
    if roi.shape[1] > target_w:
        sc = target_w / roi.shape[1]
        roi = cv2.resize(roi, (target_w, max(64, int(roi.shape[0] * sc))), interpolation=cv2.INTER_AREA)
    thresh_val = min(195.0, float(np.percentile(roi, 85)) - 28.0)
    binary = (roi < thresh_val).astype(np.uint8) * 255
    ink_ratio = float(np.count_nonzero(binary)) / max(1, binary.size)
    if ink_ratio < 0.0015 or ink_ratio > 0.65:
        return None
    return binary


def _rotate_binary(binary: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 1e-4:
        return binary
    sh, sw = binary.shape
    mat = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, 1.0)
    return cv2.warpAffine(binary, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)


def _projection_score(binary: np.ndarray, angle: float) -> float:
    rot = _rotate_binary(binary, angle)
    row_sums = rot.sum(axis=1, dtype=np.float32)
    diffs = np.diff(row_sums)
    return float(np.var(row_sums) + 0.5 * np.mean(diffs * diffs))


def text_skew_angle(gray: np.ndarray, max_angle: float) -> Tuple[float, float]:
    """(angle_deg, confidence) from projection variance; confidence = best score / score at 0 degrees."""
    coarse = _binary_roi(gray, 780)
    if coarse is None:
        return 0.0, 1.0
    base = _projection_score(coarse, 0.0)
    best_ang, best_score = 0.0, base
    for ang in np.arange(-max_angle, max_angle + 0.01, 0.5):
        sc = _projection_score(coarse, float(ang))
        if sc > best_score:
            best_ang, best_score = float(ang), sc
    for ang in np.arange(best_ang - 0.5, best_ang + 0.51, 0.1):
        if abs(ang) <= max_angle + 1e-6:
            sc = _projection_score(coarse, float(ang))
            if sc > best_score:
                best_ang, best_score = float(ang), sc
    # Sub-step refinement on a finer raster
    fine = _binary_roi(gray, 1500)
    if fine is not None:
        angles = np.arange(best_ang - 0.15, best_ang + 0.1501, 0.025)
        scores = np.array([_projection_score(fine, float(a)) for a in angles])
        k = int(np.argmax(scores))
        best_ang = float(angles[k])
        if 0 < k < len(angles) - 1:  # parabolic interpolation through the peak
            y0, y1, y2 = scores[k - 1], scores[k], scores[k + 1]
            denom = y0 - 2 * y1 + y2
            if denom < 0:
                best_ang += float(0.5 * (y0 - y2) / denom) * 0.025
        base_fine = _projection_score(fine, 0.0)
        confidence = float(scores[k] / max(base_fine, 1e-6))
    else:
        confidence = float(best_score / max(base, 1e-6))
    return float(np.clip(best_ang, -max_angle, max_angle)), confidence


def rule_residual_angle(gray: np.ndarray, pre_angle: float) -> Optional[float]:
    """Residual skew (degrees, same sign convention as ``pre_angle``) measured on long straight horizontal rules.

    The page is first levelled by ``pre_angle``; each long thin horizontal component is then fitted by least
    squares.  Returns None unless the rules agree with each other (so one stray line can never mislead).
    """
    binary = _binary_roi(gray, 1500)
    if binary is None:
        return None
    lev = _rotate_binary(binary, pre_angle)
    sh, sw = lev.shape
    k = max(25, int(0.05 * sw))
    opened = cv2.morphologyEx(lev, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    angles, weights = [], []
    for i in range(1, n):
        x, y, bw, bh, _a = stats[i]
        if bw < 0.22 * sw or bh > max(8, 0.012 * sh):
            continue
        comp = labels[y : y + bh, x : x + bw] == i
        cols = np.where(comp.any(axis=0))[0]
        if cols.size < 0.8 * bw:
            continue
        rows = np.arange(bh, dtype=np.float64)[:, None]
        centre = (comp * rows).sum(axis=0)[cols] / comp.sum(axis=0)[cols]
        slope = float(np.polyfit(cols.astype(np.float64), centre, 1)[0])
        angles.append(float(np.degrees(np.arctan(slope))))
        weights.append(float(bw))
    if not angles:
        return None
    arr = np.asarray(angles)
    med = float(np.median(arr))
    if len(arr) >= 2 and float(np.median(np.abs(arr - med))) > 0.06:
        return None
    if len(arr) == 1 and weights[0] < 0.35 * sw:
        return None
    # centre-line slope s (y down) of a line tilting clockwise is positive; cv2 rotates counter-clockwise for +angle
    return med


def estimate_skew_precise(gray: np.ndarray, max_angle: float) -> float:
    """Skew in degrees (the rotation to APPLY with cv2 conventions), resolved to ~0.05 degree."""
    if max_angle <= 0.04:
        return 0.0
    angle, confidence = text_skew_angle(gray, max_angle)
    text_ok = confidence >= 1.01
    if not text_ok:
        angle = 0.0
    residual = rule_residual_angle(gray, angle)
    if residual is not None and abs(residual) <= 1.2:
        angle += residual
    elif not text_ok:
        return 0.0
    return round(float(np.clip(angle, -max_angle - 0.5, max_angle + 0.5)), 3)


def fit_curvature_polynomial(
    x: np.ndarray, curve: np.ndarray, weights: np.ndarray, degree: int = 3
) -> Optional[np.poly1d]:
    """Weighted polynomial through the median baseline deviation per vertical slice (None if ill-conditioned)."""
    ok = weights > 0
    if int(ok.sum()) < degree + 3:
        return None
    coeffs = np.polyfit(x[ok], curve[ok], degree, w=np.sqrt(weights[ok]))
    return np.poly1d(coeffs)


def looks_rotated_quarter_turn(gray: np.ndarray, ratio: float = 1.1) -> bool:
    """Cheap geometric hint that a page's text runs vertically (a 90 degree rotated table or plate).

    Upright text lines make the row ink profile oscillate more than the column profile; a sideways page does
    the opposite.  Long ruled lines are removed first (a table grid oscillates both ways and says nothing about
    the text).  Used only to decide whether the slower OSD probe is worth running.
    """
    h, w = gray.shape
    sc = 700.0 / max(h, w)
    small = cv2.resize(gray, (max(8, int(w * sc)), max(8, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1 else gray
    paper = float(np.percentile(small, 90))
    ink = (small < paper - 45).astype(np.uint8)
    if ink.mean() < 0.004:
        return False
    length = max(9, int(0.12 * max(small.shape)))
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    rules |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
    ink = (ink & ~cv2.dilate(rules, np.ones((3, 3), np.uint8))).astype(np.float32)
    if ink.mean() < 0.002:
        return False

    def spread(profile: np.ndarray) -> float:
        m = float(profile.mean())
        return float(profile.std() / m) if m > 1e-6 else 0.0

    return spread(ink.sum(axis=0)) > ratio * spread(ink.sum(axis=1))
