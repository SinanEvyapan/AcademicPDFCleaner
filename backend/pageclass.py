"""Per-page content classification: protect non-prose content from prose-oriented cleanup.

Prose cleanup (despeckle, margin masks, hard thresholding) is only safe for running text.  This module decides,
from the page's own geometry, whether it holds something else that must be kept intact:

* music notation   - groups of five equally spaced long horizontal staff lines
* line-art diagram - large sparse figures (charts, kinship trees, maps) that are not a ruled table grid
* ruled table      - a grid of long horizontal AND vertical rules (flagged, text cleanup still applies)
* faint page       - low-contrast ink, whose thin strokes would shatter under a hard threshold

Halftone photographs and colour plates are classified by the existing photo detector in ``engine``; this module
adds the line-art / notation / table / faint knowledge on top.  All measurements run on a ~130 DPI downsample.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from backend.render import measure_tone_levels


@dataclass
class PageContent:
    graphic: bool = False        # line art, diagram or notation: skip prose cleanup, keep grayscale
    music: bool = False
    table: bool = False
    faint: bool = False
    staff_groups: int = 0
    figure_boxes: int = 0
    reason: str = ""


def _small_ink(norm_gray: np.ndarray, dpi: int) -> np.ndarray:
    """Binary ink image at ~130 DPI; thin lines keep >= 25% coverage so hairlines survive."""
    h, w = norm_gray.shape
    factor = max(1.0, dpi / 130.0)
    sw, sh = max(64, int(round(w / factor))), max(64, int(round(h / factor)))
    small = cv2.resize(norm_gray, (sw, sh), interpolation=cv2.INTER_AREA)
    # darker than paper by 18%: anti-aliased hairlines count
    black, white, _ = measure_tone_levels(norm_gray)
    return (small < white - 0.30 * (white - min(black, 100.0))).astype(np.uint8)


def _line_rows(ink: np.ndarray, min_len: int) -> List[float]:
    """Centre y of every long horizontal line (rows merged within 2 px)."""
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1)))
    rows = np.where(opened.sum(axis=1) >= min_len)[0]
    if rows.size == 0:
        return []
    groups = np.split(rows, np.where(np.diff(rows) > 2)[0] + 1)
    return [float(g.mean()) for g in groups]


def _staff_groups(ys: List[float], h: int) -> int:
    """Count runs of five equally spaced lines whose spacing is typical of a music staff (not a table)."""
    count, i = 0, 0
    max_gap = 0.025 * h
    while i + 4 < len(ys):
        gaps = np.diff(ys[i : i + 5])
        if gaps.min() >= 2.5 and gaps.max() <= max_gap and (gaps.max() - gaps.min()) <= 0.18 * gaps.mean() + 1.0:
            count += 1
            i += 5
        else:
            i += 1
    return count


def classify_page_content(norm_gray: np.ndarray, dpi: int) -> PageContent:
    """Classify one normalised grayscale page (see module docstring)."""
    h, w = norm_gray.shape
    black, _white, has_ink = measure_tone_levels(norm_gray)
    out = PageContent(faint=bool(has_ink and black >= 105.0))
    if not has_ink:
        return out

    ink = _small_ink(norm_gray, dpi)
    sh, sw = ink.shape

    # -- music: five-line staves ------------------------------------------------------------------------
    h_rows = _line_rows(ink, max(20, int(0.22 * sw)))
    out.staff_groups = _staff_groups(h_rows, sh)
    if out.staff_groups >= 1:
        out.music = True

    # -- ruled table grid: long horizontal AND vertical rules ------------------------------------------
    v_open = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, int(0.06 * sh)))))
    v_cols = np.where(v_open.sum(axis=0) >= max(12, int(0.06 * sh)))[0]
    v_lines = 0 if v_cols.size == 0 else len(np.split(v_cols, np.where(np.diff(v_cols) > 2)[0] + 1))
    out.table = bool(len(h_rows) >= 3 and v_lines >= 2 and not out.music)

    # -- line-art figures: big sparse components that are not a table grid ----------------------------
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    bw, bh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    big = (bw >= 0.12 * sw) & (bh >= 0.05 * sh) & (bw * bh > 0)
    big[0] = False
    sparse = big & (area / np.maximum(bw * bh, 1) < 0.30) & ~((bw >= 0.92 * sw) & (bh >= 0.92 * sh))
    out.figure_boxes = int(sparse.sum())
    if out.figure_boxes:
        # A ruled grid is mostly axis-aligned rule pixels; diagrams carry curves, diagonals, dots and shapes
        rules = cv2.bitwise_or(
            cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(0.08 * sw)), 1))),
            v_open,
        )
        non_grid = 0
        for lbl in np.where(sparse)[0]:
            x, y, cw, ch = stats[lbl, :4]
            comp = labels[y : y + ch, x : x + cw] == lbl
            rule_px = int(np.count_nonzero(comp & (rules[y : y + ch, x : x + cw] > 0)))
            if rule_px < 0.85 * int(area[lbl]) or not out.table:
                non_grid += 1
        if non_grid:
            out.graphic = True

    # -- boxed diagrams: two or more separate hollow frames (flow charts, schemes, kinship boxes) ----------
    frame = (
        (bw >= 0.05 * sw) & (bh >= 0.02 * sh) & (bw * bh <= 0.30 * sw * sh)
        & (area < 0.20 * np.maximum(bw * bh, 1)) & (bh <= 14 * np.maximum(bw, 1)) & (bw <= 14 * np.maximum(bh, 1))
    )
    frame[0] = False
    if int(frame.sum()) >= 2:
        out.figure_boxes = max(out.figure_boxes, int(frame.sum()))
        out.graphic = True

    if out.music:
        out.graphic = True
    out.reason = "music" if out.music else ("diagram" if out.graphic else ("table" if out.table else ""))
    return out
