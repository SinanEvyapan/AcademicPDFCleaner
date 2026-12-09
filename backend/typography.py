"""Typography-safety primitives shared by every pass that can erase pixels.

A cleanup pass may only delete what is provably NOT printed typography. This module builds, per page,
a map of the text lines (including running headers, footers, page numbers and hanging-indent note
numbers) and answers: "is this connected component a glyph that sits on a text baseline?".

Everything is document-agnostic: sizes are derived from the page's own median glyph height, never from
fixed millimetres, and all work is vectorised / O(N log N) over the connected components.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class TypographyMap:
    """Per-label description of the page's typography (indices match cv2.connectedComponents labels)."""

    glyph_h: float = 0.0                       # median glyph height (px); 0.0 when the page has no text
    candidate: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    aligned: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    line_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    lines: List[Tuple[float, float, float, int]] = field(default_factory=list)  # (top, bottom, baseline, count)
    baselines: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))  # active lines, sorted

    @property
    def has_text(self) -> bool:
        return self.glyph_h > 0.0


def glyph_height(stats: np.ndarray, h: int, w: int, dpi: int) -> float:
    """Median height of glyph-sized components (0.0 if the page carries no recognisable text)."""
    scale = dpi / 300.0
    bw, bh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    core = (area >= max(8, int(18 * scale * scale))) & (bh >= 11 * scale) & (bh <= h * 0.05) & (bw <= w * 0.1)
    core[0] = False
    if int(core.sum()) < 12:
        return 0.0
    return float(np.median(bh[core]))


def glyph_candidates(stats: np.ndarray, glyph_h: float, h: int, w: int, dpi: int) -> np.ndarray:
    """Components that are glyph-sized AND glyph-shaped.

    Excludes dust (too small), rules / stripe fragments (too tall for their width) and figure blobs.
    """
    scale = dpi / 300.0
    bw, bh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    cand = (
        (area >= max(8, int(18 * scale * scale)))
        & (bh >= 0.45 * glyph_h)
        & (bh <= 2.3 * glyph_h)
        & (bw <= 3.2 * glyph_h)
        & (bh <= 12.0 * np.maximum(bw, 1))   # a 4 px wide, 52 px tall stripe fragment is not a letter
        & (bh <= h * 0.05)
    )
    cand[0] = False
    return cand


def build_typography_map(stats: np.ndarray, cents: np.ndarray, h: int, w: int, dpi: int) -> TypographyMap:
    """Group glyph candidates into text lines and flag those sitting on an active line's baseline."""
    n = stats.shape[0]
    gh = glyph_height(stats, h, w, dpi)
    if gh <= 0.0:
        return TypographyMap(
            candidate=np.zeros(n, dtype=bool), aligned=np.zeros(n, dtype=bool), line_id=np.full(n, -1, dtype=np.int32)
        )

    cand = glyph_candidates(stats, gh, h, w, dpi)
    by, bh = stats[:, cv2.CC_STAT_TOP], stats[:, cv2.CC_STAT_HEIGHT]
    bottoms = (by + bh).astype(np.float64)
    cy = cents[:, 1]

    ids = np.where(cand)[0]
    line_id = np.full(n, -1, dtype=np.int32)
    aligned = np.zeros(n, dtype=bool)
    if ids.size < 3:
        return TypographyMap(glyph_h=gh, candidate=cand, aligned=aligned, line_id=line_id)

    # Rows covered by the central 60% of any candidate form the line bands (neighbouring lines never touch)
    half = 0.3 * bh[ids]
    y0 = np.clip(np.floor(cy[ids] - half).astype(np.int64), 0, h - 1)
    y1 = np.clip(np.ceil(cy[ids] + half).astype(np.int64), 0, h - 1)
    diff = np.zeros(h + 2, dtype=np.int32)
    np.add.at(diff, y0, 1)
    np.add.at(diff, y1 + 1, -1)
    covered = np.cumsum(diff[: h + 1]) > 0
    covered = np.convolve(covered.astype(np.int8), np.ones(3, dtype=np.int8), mode="same") > 0  # bridge 1 px gaps
    edges = np.diff(np.concatenate(([0], covered.astype(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0] - 1
    if starts.size == 0:
        return TypographyMap(glyph_h=gh, candidate=cand, aligned=aligned, line_id=line_id)

    which = np.searchsorted(starts, cy[ids], side="right") - 1
    inside = (which >= 0) & (cy[ids] <= ends[np.clip(which, 0, None)])
    line_id[ids[inside]] = which[inside]

    lines: List[Tuple[float, float, float, int]] = []
    active_baselines: List[float] = []
    in_hf_top, in_hf_bottom = h * 0.14, h * 0.88
    order = np.argsort(line_id[ids[inside]], kind="stable")
    member_ids = ids[inside][order]
    member_line = line_id[member_ids]
    bounds = np.searchsorted(member_line, np.arange(starts.size + 1))
    bx, bw = stats[:, cv2.CC_STAT_LEFT].astype(np.float64), stats[:, cv2.CC_STAT_WIDTH].astype(np.float64)
    all_cx, all_cy = cents[:, 0], cents[:, 1]
    for li in range(starts.size):
        members = member_ids[bounds[li] : bounds[li + 1]]
        if members.size == 0:
            lines.append((float(starts[li]), float(ends[li]), float(ends[li]), 0))
            continue
        # Page numbers / running headers are short: two glyphs make a line in the header & footer bands
        in_band = (starts[li] < in_hf_top) or (ends[li] > in_hf_bottom)
        need = 2 if in_band else 3

        # Split the line into horizontal runs (words of one text block); a run is real text only if its glyphs
        # share a baseline.  A speckle track also fills line bands, but its blobs sit at random heights.
        members = members[np.argsort(bx[members])]
        gaps = bx[members[1:]] - (bx[members[:-1]] + bw[members[:-1]])
        runs = np.split(members, np.where(gaps > 1.6 * gh)[0] + 1)
        text_runs: List[np.ndarray] = []
        run_base: Dict[int, float] = {}
        for ri, run in enumerate(runs):
            if run.size < need:
                continue
            base_r = float(np.median(bottoms[run]))
            dev_r = bottoms[run] - base_r
            ok = (np.abs(dev_r) <= 0.35 * gh) | ((dev_r > 0) & (dev_r <= 1.0 * gh) & (by[run] >= starts[li] - 0.3 * gh))
            if float(ok.mean()) >= 0.75:
                text_runs.append(run)
                run_base[ri] = base_r
        if not text_runs:
            lines.append((float(starts[li]), float(ends[li]), float(np.median(bottoms[members])), int(members.size)))
            continue

        main = max(text_runs, key=lambda r: r.size)
        baseline = float(np.median(bottoms[main]))
        lines.append((float(starts[li]), float(ends[li]), baseline, int(members.size)))
        active_baselines.append(baseline)
        in_text = np.concatenate(text_runs)
        for run in text_runs:
            # Real text is not crowded by other small components in its own row (a few dots and accents at most);
            # a speckle track fills the same row with dozens of specks around a few glyph-sized blobs.
            rx0, rx1 = float(bx[run].min()) - 0.5 * gh, float((bx[run] + bw[run]).max()) + 0.5 * gh
            row = (
                (all_cx >= rx0) & (all_cx <= rx1) & (all_cy >= starts[li]) & (all_cy <= ends[li])
                & (stats[:, cv2.CC_STAT_AREA] >= 4)
            )
            row[0] = False
            row[in_text] = False
            if int(row.sum()) > 2.5 * run.size + 4:
                continue
            base_r = float(np.median(bottoms[run]))
            dev = bottoms[run] - base_r
            flat = np.abs(dev) <= 0.35 * gh
            top_in_band = by[run] >= starts[li] - 0.3 * gh
            descender = (dev > 0) & (dev <= 1.0 * gh) & top_in_band  # g, y, p, c-cedilla, s-cedilla
            aligned[run[flat | descender]] = True

        # Short satellites (a hanging note number, a flush-left page number) are protected when they sit on the
        # line's baseline AND stand alone: dust and speckle tracks are crowded with other small components.
        for run in runs:
            if run.size >= need and any(run is t for t in text_runs):
                continue
            if run.size > 3 or run.size == 0:
                continue
            dev = bottoms[run] - baseline
            on_line = np.abs(dev) <= 0.35 * gh
            if not on_line.all():
                continue
            cx0 = float(bx[run].min()) - 2.0 * gh
            cx1 = float((bx[run] + bw[run]).max()) + 2.0 * gh
            ylo, yhi = float(by[run].min()) - 2.0 * gh, float((by[run] + stats[run, cv2.CC_STAT_HEIGHT]).max()) + 2.0 * gh
            crowd = (all_cx >= cx0) & (all_cx <= cx1) & (all_cy >= ylo) & (all_cy <= yhi) & (stats[:, cv2.CC_STAT_AREA] >= 4)
            crowd[0] = False
            crowd[run] = False
            crowd[in_text] = False
            if int(crowd.sum()) <= 3:
                aligned[run] = True

    return TypographyMap(
        glyph_h=gh,
        candidate=cand,
        aligned=aligned,
        line_id=line_id,
        lines=lines,
        baselines=np.sort(np.asarray(active_baselines, dtype=np.float64)),
    )


def baseline_marks(tmap: TypographyMap, stats: np.ndarray, cents: np.ndarray) -> np.ndarray:
    """Small marks resting on an active text baseline right next to a glyph: periods, commas, decimal points.

    They are real punctuation, never haloes or dust (a halo hangs above the letters, off the baseline).
    """
    n = stats.shape[0]
    out = np.zeros(n, dtype=bool)
    if not tmap.has_text or tmap.baselines.size == 0:
        return out
    gh = tmap.glyph_h
    bottoms = (stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT]).astype(np.float64)
    small = (stats[:, cv2.CC_STAT_HEIGHT] <= 0.5 * gh) & (stats[:, cv2.CC_STAT_AREA] >= 3)
    small[0] = False
    pos = np.clip(np.searchsorted(tmap.baselines, bottoms), 1, tmap.baselines.size - 1) if tmap.baselines.size > 1 else np.zeros(n, dtype=np.int64)
    near = np.minimum(
        np.abs(bottoms - tmap.baselines[pos]),
        np.abs(bottoms - tmap.baselines[np.clip(pos - 1, 0, tmap.baselines.size - 1)]),
    )
    on_base = small & (near <= 0.3 * gh)
    if not on_base.any():
        return out
    # ... and adjacent (within ~1.5 glyph heights, same line) to a glyph candidate
    cand_ids = np.where(tmap.candidate)[0]
    if cand_ids.size == 0:
        return out
    order = cand_ids[np.argsort(cents[cand_ids, 0])]
    cx = cents[order, 0]
    cyc = cents[order, 1]
    for i in np.where(on_base)[0]:
        lo = np.searchsorted(cx, cents[i, 0] - 1.5 * gh)
        hi = np.searchsorted(cx, cents[i, 0] + 1.5 * gh)
        if hi > lo and np.any(np.abs(cyc[lo:hi] - cents[i, 1]) <= 1.2 * gh):
            out[i] = True
    return out


def hanging_column_labels(
    tmap: TypographyMap,
    stats: np.ndarray,
    left_edge: Optional[float],
    right_edge: Optional[float] = None,
    cents: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Glyph candidates left of the text column that stack into a regular vertical column.

    Hanging-indent note numbers (1.-999.), TOC chapter numbers and list markers share one left edge, repeat
    down the page, each rest on a text baseline (one per line) and stand in clear space.  A speckled spine
    track also yields glyph-sized blobs, but they sit at random heights and are crowded by other specks.
    """
    out = np.zeros(stats.shape[0], dtype=bool)
    if not tmap.has_text or left_edge is None or tmap.baselines.size == 0:
        return out
    gh = tmap.glyph_h
    bx = stats[:, cv2.CC_STAT_LEFT].astype(np.float64)
    bw = stats[:, cv2.CC_STAT_WIDTH].astype(np.float64)
    by = stats[:, cv2.CC_STAT_TOP].astype(np.float64)
    bottoms = by + stats[:, cv2.CC_STAT_HEIGHT]
    base = tmap.baselines
    pos = np.clip(np.searchsorted(base, bottoms), 1, max(1, base.size - 1)) if base.size > 1 else np.zeros(bottoms.size, dtype=np.int64)
    near = np.abs(bottoms - base[pos])
    if base.size > 1:
        near = np.minimum(near, np.abs(bottoms - base[pos - 1]))
    on_baseline = near <= 0.35 * gh
    ids = np.where(tmap.candidate & on_baseline & (bx + bw <= left_edge + 0.4 * gh))[0]
    if ids.size < 3:
        return out
    centres = cents if cents is not None else np.stack([bx + bw / 2.0, by + stats[:, cv2.CC_STAT_HEIGHT] / 2.0], axis=1)
    area = stats[:, cv2.CC_STAT_AREA]
    order = ids[np.argsort(bx[ids])]
    start = 0
    xs = bx[order]
    while start < order.size:
        end = int(np.searchsorted(xs, xs[start] + 0.9 * gh, side="right"))
        group = order[start:end]
        if group.size >= 3:
            ys = np.sort(by[group])
            if ys[-1] - ys[0] >= 5.0 * gh and np.all(np.diff(ys) >= 0.5 * gh):
                x_lo, x_hi = float(bx[group].min()) - 2.0 * gh, float((bx[group] + bw[group]).max()) + 2.0 * gh
                y_lo, y_hi = float(by[group].min()) - gh, float(bottoms[group].max()) + gh
                crowd = (
                    (centres[:, 0] >= x_lo) & (centres[:, 0] <= x_hi)
                    & (centres[:, 1] >= y_lo) & (centres[:, 1] <= y_hi) & (area >= 4)
                )
                crowd[0] = False
                crowd[group] = False
                if int(crowd.sum()) <= 2.5 * group.size + 2:
                    out[group] = True
        start = max(end, start + 1)
    if out.any():
        # Multi-digit labels ('10.', '125.'): the column test only saw each label's first glyph, so pull in the
        # further digits that stand on the same baseline right beside an already confirmed one (left of the column).
        pool = ids[~out[ids]]
        for _ in range(3):
            if pool.size == 0:
                break
            seeds = np.where(out)[0]
            right = bx[seeds] + bw[seeds]
            added = []
            for j in pool:
                hit = (np.abs(bottoms[seeds] - bottoms[j]) <= 0.35 * gh) & (bx[j] >= right - 0.3 * gh) & (bx[j] - right <= 0.8 * gh)
                if hit.any():
                    added.append(j)
            if not added:
                break
            out[np.array(added)] = True
            pool = pool[~out[pool]]
    return out


def protect_neighbours(seed: np.ndarray, labels: np.ndarray, stats: np.ndarray, glyph_h: float) -> np.ndarray:
    """Extend protection to marks that belong to a protected glyph: its period, comma or diacritic.

    ('1.' keeps its dot, 'İ' keeps its dot, 'ş' keeps its cedilla.)  Applies only to small marks lying
    within about one glyph height of a protected glyph.
    """
    out = seed.copy()
    if not seed.any() or glyph_h <= 0.0:
        return out
    area = stats[:, cv2.CC_STAT_AREA]
    mask = seed[labels].astype(np.uint8)
    k = max(3, int(round(glyph_h * 1.1)) | 1)
    near = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    touched = np.zeros(seed.shape[0], dtype=bool)
    touched[np.unique(labels[near > 0])] = True
    small = (stats[:, cv2.CC_STAT_HEIGHT] <= 0.8 * glyph_h) & (area >= 3)
    out |= touched & small
    out[0] = False
    return out


def stripe_is_physical(
    comp_stats: Tuple[int, int, int, int, int],
    page_w: int,
    page_h: int,
    dpi: int,
    ink_rows: Optional[np.ndarray] = None,
) -> bool:
    """Strict spine / photocopy-stripe test.

    A vertical dark structure may only be erased when it is
      (a) physically attached to the outer image boundary, or
      (b) a continuous tall band: taller than 35% of the page, high aspect ratio, thick enough not to be
          a ruled line, and filled over (almost) its whole height (non-textual uniformity).
    Character-sized blobs, hanging numbers and ruled table borders never pass.
    """
    x, y, bw, bh, area = comp_stats
    scale = dpi / 300.0
    touches_boundary = x <= 1 or x + bw >= page_w - 1
    tall = bh >= 0.35 * page_h
    if touches_boundary and bh >= 0.12 * page_h and bh >= 4 * bw:
        return True
    if not tall or bh < 8 * max(bw, 1):
        return False
    if bw < max(6, int(round(7 * scale))):
        return False  # thin: a ruled table border, not a shadow band
    if area / max(1.0, float(bw * bh)) < 0.45:
        return False
    if ink_rows is not None and ink_rows.size:
        return float(np.mean(ink_rows)) >= 0.85
    return True


def open_whitespace_distance(glyph_mask: np.ndarray) -> np.ndarray:
    """Distance (px) from every pixel to the nearest glyph pixel."""
    return cv2.distanceTransform((glyph_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
