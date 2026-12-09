"""Synthetic regression suite for the publisher-grade restoration engine.

Every scenario is built from generated pages (no real books, no personal data) and asserts GENERAL behaviour of
the algorithms, never anything tied to one specific document:

  1. Left-margin preservation   flush-left headers/page numbers, hanging notes 1.-25., tight text near a dark spine
  2. Thin strokes + faint table serif e/a/s, superscripts 1-9, low-contrast 90-degree rotated table
  3. Graphics protection        3-staff music + fine-label diagram with dotted connectors
  4. Mixed language + dust      Turkish/French/German diacritics with 2 px header specks
  5. Deskew + geometry          1.2 degree skew, rules, zoom drift, short last page, archive splash page
  + unit checks for the typography map, spine-stripe criteria, distance-gated despeckle, tone curve, compact ink,
    page classifier, dewarp gate, margin presets and locked baselines.

Run:  .venv/bin/python tests/regression_test.py        (about 3-4 minutes)
"""

from __future__ import annotations

import contextlib
import difflib
import os
import re
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.engine import (  # noqa: E402
    _clean_page_gutters,
    _clean_single_image,
    _gentle_despeckle,
    _header_and_body_tops,
    _mask_outer_margin_noise,
    detect_and_dewarp_spine,
    detect_splash_pages,
    margin_pads_px,
    process_pdf,
    _quick_tesseract_probe,
)
from backend.geometry import estimate_skew_precise, looks_rotated_quarter_turn  # noqa: E402
from backend.pageclass import classify_page_content  # noqa: E402
from backend.profiles import CleaningSettings  # noqa: E402
from backend.render import compact_soft_ink, print_tone_curve  # noqa: E402
from backend.typography import TypographyMap, build_typography_map, stripe_is_physical  # noqa: E402
import backend.engine as eng  # noqa: E402

FONT_DIR = "/System/Library/Fonts/Supplemental/"
A4_W, A4_H, DPI = 2480, 3508, 300


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for cand in (FONT_DIR + name, FONT_DIR + "Times New Roman.ttf", FONT_DIR + "Georgia.ttf", FONT_DIR + "Arial.ttf"):
        if os.path.exists(cand):
            return ImageFont.truetype(cand, size)
    raise RuntimeError("no macOS TrueType font found")


def paper(w: int = A4_W, h: int = A4_H, value: int = 246) -> Image.Image:
    return Image.new("L", (w, h), value)


def justified(d: ImageDraw.ImageDraw, x0: int, x1: int, y: int, words: List[str], f, fill: int = 15) -> None:
    widths = [d.textlength(w_, font=f) for w_ in words]
    gap = (x1 - x0 - sum(widths)) / max(1, len(words) - 1)
    x = float(x0)
    for w_, wd in zip(words, widths):
        d.text((x, y), w_, fill=fill, font=f)
        x += wd + gap


LOREM = (
    "the committee examined seasonal records of agricultural labour and noted that several districts reported "
    "steady yields while others recorded sharp declines after the early frost which reached the valley villages"
).split()


def body_lines(d, x0, x1, y0, count, f, pitch, fill=15, start=0):
    for i in range(count):
        n = 11
        words = [LOREM[(start + i * 3 + k) % len(LOREM)] for k in range(n)]
        justified(d, x0, x1, y0 + i * pitch, words, f, fill)


def save_pdf(images: List[Image.Image], out: Path, dpi: int = DPI) -> None:
    doc = pymupdf.open()
    with tempfile.TemporaryDirectory() as td:
        for i, im in enumerate(images):
            fn = Path(td) / f"p{i}.png"
            im.convert("L").save(fn)
            page = doc.new_page(width=im.width * 72.0 / dpi, height=im.height * 72.0 / dpi)
            page.insert_image(page.rect, filename=str(fn))
        doc.save(str(out))
    doc.close()


def base_settings(**over) -> CleaningSettings:
    kw = dict(
        mode="manual_override", dpi=DPI, split_2up=False, preserve_cover=False, keep_page1_color=False,
        fix_orientation=False, remove_edge_stripes=True, gentle_despeckle=True, dewarp_spine_curvature=False,
        suppress_bleed_and_marks=False, recover_faded_ink=False, remove_highlighter=False,
        blank_page_mode="keep_white", ocr_languages=["eng"], auto_toc=False, auto_page_labels=False,
        linearize_pdf=False, export_markdown=False, deskew_max_angle=3.0,
    )
    kw.update(over)
    return CleaningSettings(**kw)


def clean_one(img: Image.Image, work: Path, **over) -> Tuple[Dict, np.ndarray]:
    """Run one page through the cleaning stage and return (meta, cleaned gray array)."""
    s = base_settings(**over)
    rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    meta = _clean_single_image(rgb, 1, 0, False, False, s.model_dump(), str(work))
    arr = np.array(Image.open(meta["clean_path"]).convert("L"), dtype=np.uint8) if meta.get("clean_path") else None
    return meta, arr


def run_pipeline(images: List[Image.Image], tmp: Path, name: str, **over):
    src, out = tmp / f"{name}.pdf", tmp / f"{name}_out.pdf"
    save_pdf(images, src)
    work = tmp / f"{name}_work"
    res = process_pdf(src, out, base_settings(**over), work)
    return out, res


def pdf_text(pdf: Path) -> str:
    doc = pymupdf.open(str(pdf))
    try:
        return "\n".join(p.get_text("text") for p in doc)
    finally:
        doc.close()


def render_gray(pdf: Path, page: int, dpi: int) -> np.ndarray:
    doc = pymupdf.open(str(pdf))
    try:
        pix = doc[page].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
    finally:
        doc.close()


def ink_box(gray: np.ndarray, thr: int = 160) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(gray < thr)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def retained(src: Image.Image, cleaned: np.ndarray, box: Tuple[int, int, int, int], thr: int = 140) -> float:
    """Share of the source's dark pixels inside `box` that are still dark after cleaning."""
    x0, y0, x1, y1 = box
    a = np.array(src.convert("L"))[y0:y1, x0:x1] < thr
    b = cleaned[y0:y1, x0:x1] < thr
    return float((a & b).sum()) / max(1, int(a.sum()))


def word_accuracy(truth: str, got: str) -> float:
    norm = lambda t: re.findall(r"[^\W\d_]+", t.lower())
    a, b = norm(truth), norm(got)
    return difflib.SequenceMatcher(None, a, b).ratio() if a else 1.0


def banner(title: str) -> None:
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------------------
# Scenario 1: left-margin preservation
# ---------------------------------------------------------------------------


def build_left_margin_page(tight_lines: bool = True, notes: int = 25) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Justified column at x=270..2200; everything else hangs OUTSIDE it, hugging a dark spine shadow.

    The column is made of tightly justified lines so the cleaner measures a real column edge (this is what armed
    the original aggressive margin cleanup): flush-left page number + running header, a flush-left first word,
    ragged lines at the hanging edge and endnotes 1.-25. whose numbers hang left of the text, like in a real book.
    """
    img = paper()
    arr = np.array(img)
    ramp = np.linspace(25, 215, 120).astype(np.uint8)  # dark spine shadow attached to the left page edge
    arr[:, :120] = np.minimum(arr[:, :120], ramp[None, :])
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    f, small, num = font("Times New Roman.ttf", 46), font("Times New Roman.ttf", 40), font("Times New Roman.ttf", 40)
    hang_x, col_x0, col_x1 = 150, 270, 2200  # hanging items start only 30 px beyond the shadow
    boxes: Dict[str, Tuple[int, int, int, int]] = {}

    def put(label: str, xy: Tuple[int, int], text: str, fnt) -> None:
        d.text(xy, text, fill=12, font=fnt)
        b = d.textbbox(xy, text, font=fnt)
        boxes[label] = (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2)

    put("pageno", (hang_x, 150), "47", small)  # flush-left page number + running header, outside the column
    put("header", (hang_x + 120, 150), "CHAPTER III  THE VILLAGE ECONOMY", small)
    for i in range(22):
        justified(d, col_x0, col_x1, 330 + i * 70, [LOREM[(i * 3 + k) % len(LOREM)] for k in range(15)], f)
    put("firstletter", (hang_x, 330 + 70 * 22), "Unusual", f)  # flush-left first word of a paragraph
    for k in range(3 if tight_lines else 0):  # tight ragged lines at the hanging edge
        put(f"tight{k}", (hang_x, 1950 + k * 58), "Short ragged line beside the spine", small)
    y = 2130
    for n in range(1, notes + 1):
        put(f"note{n}", (hang_x, y), f"{n}.", num)  # hanging-indent numbers 1.-25. (incl. two-digit ones)
        justified(d, col_x0, col_x1, y, [LOREM[(n * 5 + k) % len(LOREM)] for k in range(20)], num, 12)
        y += 48
    return img, boxes


@contextlib.contextmanager
def typography_guard_disabled():
    """Switch the typography guard off: no glyph is recognised as aligned text, no hanging label is protected.

    This reproduces the original aggressive spine / margin cleanup, which erased anything beyond the column edge.
    """
    saved = (eng.build_typography_map, eng.hanging_column_labels, eng.baseline_marks)

    def blind_map(stats, cents, h, w, dpi):
        n = len(stats)
        return TypographyMap(
            glyph_h=saved[0](stats, cents, h, w, dpi).glyph_h, candidate=np.zeros(n, dtype=bool),
            aligned=np.zeros(n, dtype=bool), line_id=np.full(n, -1, dtype=np.int32),
        )

    eng.build_typography_map = blind_map
    eng.hanging_column_labels = lambda tmap, stats, left, right_edge=None, cents=None: np.zeros(len(stats), dtype=bool)
    eng.baseline_marks = lambda tmap, stats, cents: np.zeros(len(stats), dtype=bool)
    try:
        yield
    finally:
        eng.build_typography_map, eng.hanging_column_labels, eng.baseline_marks = saved


def scenario_left_margin(tmp: Path) -> None:
    banner("1. Left-margin preservation (flush-left header, page number, hanging notes 1.-25., spine edge)")
    img, boxes = build_left_margin_page()
    work = tmp / "s1"
    work.mkdir()
    for quality in ("print_ready", "compact_1bit"):
        meta, cleaned = clean_one(img, work, quality_mode=quality)
        if meta["render_kind"] == "bilevel":
            cleaned = np.where(cleaned < meta["bin_cut"], 0, 255).astype(np.uint8)
        worst = min(retained(img, cleaned, b) for b in boxes.values())
        low = {k: round(retained(img, cleaned, b), 3) for k, b in boxes.items() if retained(img, cleaned, b) < 0.97}
        print(f"  [{quality}] kind={meta['render_kind']}  worst glyph-box retention={worst:.3f}  below 97%: {low}")
        assert worst >= 0.97, f"Left-margin content damaged ({quality}): {low}"
    # The test must have teeth: with the typography guard switched off the same page is visibly damaged.
    with typography_guard_disabled():
        meta, damaged = clean_one(img, work, quality_mode="print_ready")
    lost = {k: round(retained(img, damaged, b), 2) for k, b in boxes.items() if retained(img, damaged, b) < 0.5}
    print(f"  [guard OFF] glyph boxes erased (<50% ink left): {len(lost)} e.g. {list(lost.items())[:6]}")
    assert len(lost) >= 10, "Left-margin fixture does not reproduce the aggressive-cleanup failure (no teeth)"
    # OCR of the delivered PDF in both modes: page number, header and every hanging note number
    for quality in ("print_ready", "compact_1bit"):
        out, _ = run_pipeline([img], tmp, f"s1_{quality}", quality_mode=quality)
        text = pdf_text(out)
        numbers = {int(m) for m in re.findall(r"(?m)^\s*(\d{1,2})[.,]?(?:\s|$)", text)}
        missing = [n for n in range(1, 26) if n not in numbers]
        print(f"  [{quality}] OCR: header={'CHAPTER' in text}, page no 47={'47' in text}, notes missing={missing}")
        assert "CHAPTER" in text and "47" in text, "Flush-left header / page number lost in OCR"
        assert not missing, f"Hanging note numbers lost in OCR ({quality}): {missing}"


# ---------------------------------------------------------------------------
# Scenario 2: thin strokes + faint rotated table
# ---------------------------------------------------------------------------

THIN_TEXT = [
    "These seas ease as seasons pass and seamen see",
    "an easy sea at ease and as safe as sails seem",
    "sparse leaves cease as seven seeds are sown here",
    "she sees essays about asses eaten by sessions",
]


def build_thin_page() -> Tuple[Image.Image, str]:
    img = paper(value=238)
    d = ImageDraw.Draw(img)
    f, sup = font("Georgia.ttf", 38), font("Georgia.ttf", 22)
    y, truth = 300, []
    for rep in range(6):
        for li, line in enumerate(THIN_TEXT):
            words = line.split()
            x = 300
            for wi, word in enumerate(words):
                d.text((x, y), word, fill=105, font=f)
                x += d.textlength(word + " ", font=f)
                if wi == len(words) - 1:
                    d.text((x - 12, y - 10), str(1 + (rep * 4 + li) % 9), fill=105, font=sup)  # superscripts 1-9
            truth.append(line)
            y += 78
        y += 40
    img = Image.fromarray(cv2.GaussianBlur(np.array(img), (0, 0), 0.7))  # anti-aliased thin strokes
    return img, "\n".join(truth)


TABLE_WORDS = ["Region", "Population", "Households", "Total", "Konya", "Ankara", "Izmir", "Bursa", "Adana", "Rate"]


def build_rotated_faint_table() -> Image.Image:
    img = paper(value=240)
    d = ImageDraw.Draw(img)
    f = font("Arial.ttf", 44)
    cols = [300, 760, 1300, 1860, 2200]
    heads = ["Region", "Population", "Households", "Rate", "Total"]
    rows = [["Konya", "Ankara", "Izmir", "Bursa", "Adana", "Mersin", "Sivas", "Kars"][i % 8] for i in range(16)]
    y0, ph = 420, 120
    for r in range(18):
        d.line([(280, y0 + r * ph), (2330, y0 + r * ph)], fill=170, width=3)
    for cx in cols + [2330]:
        d.line([(cx - 20, y0), (cx - 20, y0 + 17 * ph)], fill=170, width=3)
    for ci, htxt in enumerate(heads):
        d.text((cols[ci], y0 + 36), htxt, fill=150, font=f)
    for ri, name in enumerate(rows):
        yy = y0 + (ri + 1) * ph + 36
        d.text((cols[0], yy), name, fill=150, font=f)
        for ci in range(1, 5):
            d.text((cols[ci], yy), f"{(ri + 3) * (ci + 7) * 113 % 99000:,}", fill=150, font=f)
    return img.rotate(90, expand=True, fillcolor=240)  # a landscape scan of a sideways table


def scenario_thin_and_faint(tmp: Path) -> None:
    banner("2. Thin serif strokes (e a s, superscripts 1-9) + faint 90-degree rotated table")
    img, truth = build_thin_page()
    work = tmp / "s2"
    work.mkdir()
    src_bin = np.array(img) < 175
    n_src = cv2.connectedComponents(src_bin.astype(np.uint8), connectivity=8)[0]
    for quality in ("print_ready", "compact_1bit"):
        meta, cleaned = clean_one(img, work, quality_mode=quality)
        cut = meta["bin_cut"] if meta["render_kind"] == "bilevel" else 175  # same cut as the source reference
        assert float(cleaned[src_bin].mean()) <= float(np.array(img)[src_bin].mean()) + 1.0, "Strokes got lighter"
        n_out = cv2.connectedComponents((cleaned < cut).astype(np.uint8), connectivity=8)[0]
        print(f"  [{quality}] components source={n_src} cleaned={n_out}  (stroke breakage would inflate this)")
        assert n_out <= 1.03 * n_src, f"Thin strokes broke apart in {quality}: {n_src} -> {n_out}"
        assert n_out >= 0.90 * n_src, f"Glyphs merged / vanished in {quality}: {n_src} -> {n_out}"
        out, _ = run_pipeline([img], tmp, f"s2a_{quality}", quality_mode=quality)
        acc = word_accuracy(truth, pdf_text(out))
        print(f"  [{quality}] OCR word accuracy on thin serif page: {acc:.3f}")
        assert acc >= 0.90, f"OCR accuracy too low on thin strokes ({quality}): {acc:.3f}"

    table = build_rotated_faint_table()
    assert looks_rotated_quarter_turn(np.array(table)), "Sideways table not recognised by the geometric hint"
    for quality in ("print_ready", "compact_1bit"):
        out, res = run_pipeline([table], tmp, f"s2b_{quality}", quality_mode=quality)
        doc = pymupdf.open(str(out))
        portrait = doc[0].rect.height >= doc[0].rect.width
        doc.close()
        text = pdf_text(out)
        found = [w for w in TABLE_WORDS if w.lower() in text.lower()]
        print(f"  [{quality}] rotated faint table: portrait={portrait} kinds={res.page_kinds} words {len(found)}/{len(TABLE_WORDS)}")
        assert portrait, "Rotated table was not turned upright"
        assert res.page_kinds.get("bilevel", 0) == 0, "A faint table must never be hard-thresholded to 1-bit"
        assert len(found) >= 9, f"Faint rotated table OCR too weak ({quality}): {found}"


# ---------------------------------------------------------------------------
# Scenario 3: graphics protection
# ---------------------------------------------------------------------------

STAFF_Y = [1900, 2500, 3140]
STAFF_X0, STAFF_X1, STAFF_GAP = 280, 2200, 17


def build_music_page() -> Image.Image:
    img = paper()
    d = ImageDraw.Draw(img)
    d.text((280, 420), "Andante cantabile", fill=15, font=font("Georgia Italic.ttf", 64))
    body_lines(d, 280, 2200, 600, 14, font("Times New Roman.ttf", 46), 62)
    rng = np.random.default_rng(3)
    for sy in STAFF_Y:
        for k in range(5):
            d.line([(STAFF_X0, sy + k * STAFF_GAP), (STAFF_X1, sy + k * STAFF_GAP)], fill=20, width=2)
        for bx in range(STAFF_X0, STAFF_X1 + 1, 320):
            d.line([(bx, sy), (bx, sy + 4 * STAFF_GAP)], fill=20, width=3)
        for nx in range(STAFF_X0 + 80, STAFF_X1 - 40, 120):
            ny = sy + int(rng.integers(-2, 7)) * (STAFF_GAP // 2)
            d.ellipse([nx - 14, ny - 10, nx + 14, ny + 10], fill=20)
            d.line([(nx + 13, ny), (nx + 13, ny - 85)], fill=20, width=3)
    return img


DIAGRAM_LABELS = ["Input", "Encoder", "Decoder", "Output", "Context", "Memory"]


def build_diagram_page() -> Image.Image:
    img = paper()
    d = ImageDraw.Draw(img)
    f = font("Arial.ttf", 26)  # fine labels
    boxes = {}
    for i, lab in enumerate(DIAGRAM_LABELS):
        cx, cy = 450 + (i % 3) * 700, 900 + (i // 3) * 800
        d.rectangle([cx - 150, cy - 60, cx + 150, cy + 60], outline=30, width=3)
        d.text((cx - d.textlength(lab, font=f) / 2, cy - 14), lab, fill=20, font=f)
        boxes[lab] = (cx, cy)
    def dotted(p, q):
        n = int(np.hypot(q[0] - p[0], q[1] - p[1]) // 12)
        for t in range(n):
            x, y = p[0] + (q[0] - p[0]) * t / n, p[1] + (q[1] - p[1]) * t / n
            d.rectangle([x - 1, y - 1, x + 2, y + 2], fill=30)
    dotted((600, 900), (1000, 900))
    dotted((1700, 900), (1850, 960))
    dotted((450, 960), (450, 1640))
    dotted((1150, 960), (1150, 1640))
    dotted((600, 1700), (1000, 1700))
    return img


def scenario_graphics(tmp: Path) -> None:
    banner("3. Graphics protection: 3-staff notation + fine-label diagram with dotted connectors")
    music, diagram = build_music_page(), build_diagram_page()
    work = tmp / "s3"
    work.mkdir()
    for name, img in (("music", music), ("diagram", diagram)):
        meta, cleaned = clean_one(img, work, quality_mode="compact_1bit")
        content = classify_page_content(np.array(img), DPI)
        print(f"  {name}: graphic={content.graphic} music={content.music} staff_groups={content.staff_groups} "
              f"kind={meta['render_kind']} bbox={meta['content_bbox']}")
        assert content.graphic and meta["render_kind"] == "graphic_gray", f"{name} page not protected as graphic"
    meta_m, _ = clean_one(music, work, quality_mode="compact_1bit")
    assert classify_page_content(np.array(music), DPI).staff_groups == 3, "Three staves were not detected"
    staff_bottom = STAFF_Y[-1] + 4 * STAFF_GAP
    assert meta_m["content_bbox"][3] >= staff_bottom, f"Bottom staff cropped: bbox {meta_m['content_bbox']} < {staff_bottom}"

    for quality in ("print_ready", "compact_1bit"):
        out, res = run_pipeline([music, diagram], tmp, f"s3_{quality}", quality_mode=quality)
        assert res.page_kinds.get("bilevel", 0) == 0 and res.page_kinds.get("graphic_gray", 0) == 2, res.page_kinds
        g = render_gray(out, 0, DPI)
        dark = (g < 140)
        rows = np.where(dark.sum(axis=1) >= 0.45 * (STAFF_X1 - STAFF_X0))[0]
        n_lines = 0 if rows.size == 0 else len(np.split(rows, np.where(np.diff(rows) > 3)[0] + 1))
        print(f"  [{quality}] staff lines found in output page: {n_lines} (expected 15)")
        assert n_lines >= 15, f"Staff lines lost/cropped in {quality}: {n_lines}"
        labels_found = [w for w in DIAGRAM_LABELS if w.lower() in pdf_text(out).lower()]
        print(f"  [{quality}] diagram labels read: {len(labels_found)}/{len(DIAGRAM_LABELS)}")
        assert len(labels_found) >= 5, f"Fine diagram labels unreadable in {quality}: {labels_found}"
        gd = render_gray(out, 1, DPI)
        n_dots = cv2.connectedComponents((gd < 160).astype(np.uint8), connectivity=8)[0]
        src_dots = cv2.connectedComponents((np.array(diagram) < 160).astype(np.uint8), connectivity=8)[0]
        print(f"  [{quality}] diagram components src={src_dots} out={n_dots} (dotted connectors kept)")
        assert n_dots >= 0.9 * src_dots, "Dotted connectors were erased as specks"


# ---------------------------------------------------------------------------
# Scenario 4: mixed language + header dust
# ---------------------------------------------------------------------------

MIXED_WORDS = ["Iğdır", "Köyü", "Şükriye", "dönüm", "başlık", "Collège", "Universität"]


def build_mixed_page(rng) -> Tuple[Image.Image, List[Tuple[int, int, int, int]], List[Tuple[int, int]]]:
    img = paper()
    d = ImageDraw.Draw(img)
    f, hf = font("Times New Roman.ttf", 50), font("Times New Roman.ttf", 44)
    d.text((300, 260), "Collège de France and Universität Wien", fill=12, font=hf)
    d.text((1700, 260), "Iğdır 1974", fill=12, font=hf)
    lines = [
        "Iğdır, Köyü, Şükriye, dönüm, başlık",
        "The village of Köyü measured every dönüm of land near Iğdır in 1974.",
        "Şükriye wrote a başlık for the Collège report published by the Universität.",
        "Small letters â î û é è ä ß appear in Straße, être, Müller and Gâvur.",
    ]
    boxes = []
    y = 480
    for rep in range(7):
        for ln in lines:
            d.text((300, y), ln, fill=12, font=f)
            b = d.textbbox((300, y), ln, font=f)
            boxes.append((b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3))
            y += 84
        y += 36
    ink = np.array(img) < 200
    dist = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    specks = []
    zones = [(40, 180, 100, 2400)] * 14 + [(3200, 3450, 100, 2400)] * 6 + [(500, 3000, 2300, 2450)] * 6
    for y0, y1, x0, x1 in zones:
        for _ in range(60):
            x, yy = int(rng.integers(x0, x1)), int(rng.integers(y0, y1))
            if dist[yy, x] > 110 and dist[yy + 2, x + 2] > 110:
                img.paste(10, (x, yy, x + 2, yy + 2))  # 2 px dust speck
                specks.append((x, yy))
                break
    return img, boxes, specks


def scenario_mixed_language(tmp: Path) -> None:
    banner("4. Mixed language + header dust: diacritics kept, 2 px specks removed, Latin-only OCR")
    rng = np.random.default_rng(11)
    img, boxes, specks = build_mixed_page(rng)
    work = tmp / "s4"
    work.mkdir()
    meta, cleaned = clean_one(img, work, quality_mode="print_ready")
    removed = sum(1 for x, y in specks if cleaned[y : y + 2, x : x + 2].min() > 200)
    keep = min(retained(img, cleaned, b) for b in boxes)
    print(f"  specks placed={len(specks)} removed={removed}   worst text-line retention={keep:.3f}")
    assert len(specks) >= 18 and removed == len(specks), f"Dust specks survived: {removed}/{len(specks)}"
    assert keep >= 0.97, f"Text pixels (diacritics) lost: retention {keep:.3f}"
    for quality in ("print_ready", "compact_1bit"):
        out, _ = run_pipeline([img], tmp, f"s4_{quality}", quality_mode=quality, ocr_languages=["eng", "tur", "fra", "deu"])
        text = unicodedata.normalize("NFC", pdf_text(out))
        missing = [w for w in MIXED_WORDS if w not in text]
        bad = sorted({c for c in text if c.isalpha() and not unicodedata.name(c, "").startswith("LATIN")})
        print(f"  [{quality}] OCR missing words={missing}  non-Latin letters={bad}")
        assert not missing, f"Diacritic words damaged in {quality}: {missing}"
        assert not bad, f"Non-Latin characters in OCR ({quality}): {bad}"


# ---------------------------------------------------------------------------
# Scenario 5: deskew + geometry
# ---------------------------------------------------------------------------


def build_book_page(zoom: float, skew: float, lines: int, col: Tuple[int, int], header: str, number: str) -> Image.Image:
    base = paper(A4_W, A4_H)
    d = ImageDraw.Draw(base)
    f, hf = font("Times New Roman.ttf", int(48 * zoom)), font("Times New Roman.ttf", int(40 * zoom))
    cx0, cx1 = int(col[0]), int(col[1])
    d.text((cx0, 300), header, fill=12, font=hf)
    d.text((cx1 - 90, 300), number, fill=12, font=hf)
    d.line([(cx0, 372), (cx1, 372)], fill=12, width=3)  # horizontal rule under the running header
    body_lines(d, cx0, cx1, 470, lines, f, int(70 * zoom))
    d.line([(cx0, 470 + lines * int(70 * zoom) + 40), (cx1, 470 + lines * int(70 * zoom) + 40)], fill=12, width=2)
    return base.rotate(skew, resample=Image.Resampling.BICUBIC, fillcolor=246)


def scenario_geometry(tmp: Path) -> None:
    banner("5. Precision deskew + geometry: 1.2 deg skew, rules, zoom drift, short last page, archive splash")
    zooms = [0.94, 1.0, 1.06, 0.97]
    pages = [build_book_page(z, 1.2, 36, (250 + 90 * (1 - z) * 6, 250 + 1980 * z), "THE RURAL ECONOMY", str(10 + i * 2)) for i, z in enumerate(zooms)]
    short = build_book_page(1.0, 1.2, 9, (400, 1900), "THE RURAL ECONOMY", "18")  # chapter end: narrow, short
    splash = paper()
    ds = ImageDraw.Draw(splash)
    sf = font("Arial.ttf", 54)
    for i, ln in enumerate([
        "Digitized by the Internet Archive", "in 2012 with funding from", "University of Toronto",
        "http://www.archive.org/details/ruraleconomy00unkn",
    ]):
        ds.text((420, 1200 + i * 110), ln, fill=20, font=sf)
    title = paper()
    dt = ImageDraw.Draw(title)
    dt.text((700, 1300), "THE RURAL ECONOMY", fill=12, font=font("Times New Roman.ttf", 96))
    dt.text((900, 1500), "A Regional Study", fill=12, font=font("Times New Roman.ttf", 56))
    title = title.rotate(1.2, resample=Image.Resampling.BICUBIC, fillcolor=246)
    copyright_page = paper()
    dc = ImageDraw.Draw(copyright_page)
    cf = font("Times New Roman.ttf", 44)
    for i, ln in enumerate([
        "Copyright (c) 1974 by Example University Press. All rights reserved.",
        "ISBN 0-000-00000-0. Library of Congress Catalog Card Number 74-000000.",
        "A digitised edition of this book is held by the Internet Archive and other libraries.",
        "Printed in the United States of America. First edition.",
    ]):
        dc.text((420, 1500 + i * 80), ln, fill=12, font=cf)
    # Real books: the digitiser's sheet often follows cover, bookplate and half-title (pages 3-6)
    sources = [title, copyright_page, splash] + pages + [short, splash]
    # the skew really is there before cleaning: the measurement must see it (guards against a vacuous test)
    seen = estimate_skew_precise(np.array(pages[1]), 3.0)
    assert 1.0 <= abs(seen) <= 1.4, f"Test pages are not skewed as intended (measured {seen:.3f})"
    src_pdf = tmp / "s5.pdf"
    save_pdf(sources, src_pdf)
    doc = pymupdf.open(str(src_pdf))
    found = detect_splash_pages(doc, _quick_tesseract_probe)
    doc.close()
    print(f"  splash detection: pages={found['pages']} providers={found['providers']}")
    assert found["pages"] == [3, 9], f"Splash pages (mid front matter + last) wrong / copyright page flagged: {found}"

    out, res = run_pipeline(sources, tmp, "s5", quality_mode="print_ready", margin_style="book", remove_database_cover=True)
    doc = pymupdf.open(str(out))
    sizes = {(round(p.rect.width, 1), round(p.rect.height, 1)) for p in doc}
    n_out = len(doc)
    doc.close()
    print(f"  output pages={n_out} (7 expected) canvas sizes={sizes}")
    assert n_out == 7, "Splash pages were not dropped (or the copyright page was)"
    assert len(sizes) == 1, f"Canvas not uniform: {sizes}"
    w_pt, h_pt = next(iter(sizes))
    assert h_pt > w_pt, "Book canvas must be portrait"

    mm = 25.4 / DPI
    body_tops, widths = [], []
    for i in range(2, 6):
        g = render_gray(out, i, DPI)
        skew = estimate_skew_precise(g, 3.0)
        assert abs(skew) < 0.1, f"Residual skew {skew:.3f} deg on page {i + 1}"
        box = ink_box(g)
        left, top = box[0] * mm, box[1] * mm
        right, bottom = (g.shape[1] - box[2]) * mm, (g.shape[0] - box[3]) * mm
        valid = (g < 160).astype(np.uint8)
        body_tops.append(box[1])
        widths.append(box[2] - box[0])
        print(f"  page {i + 1} (body): skew={skew:+.3f} deg  margins L{left:.1f} T{top:.1f} R{right:.1f} B{bottom:.1f} mm  top-ink y={box[1]} text width={box[2] - box[0]}")
        assert left >= 14.0 and right >= 14.0 and top >= 14.0 and bottom >= 16.0, "Print-ready margins too tight"
    assert max(body_tops) - min(body_tops) <= 4, f"Running header baseline not locked: {body_tops}"
    assert (max(widths) - min(widths)) / np.median(widths) <= 0.03, f"Median column scaling failed: {widths}"

    gs = render_gray(out, 6, DPI)
    sb = ink_box(gs)
    short_w = sb[2] - sb[0]
    print(f"  short last page text width={short_w}px (source column 1500px -> must not be stretched to ~{int(np.median(widths))})")
    assert 0.95 * 1500 <= short_w <= 1.04 * 1500, f"Short page was stretched: {short_w}px"


# ---------------------------------------------------------------------------
# Scenario 6: multi-author edited volume (navigation)
# ---------------------------------------------------------------------------

VOLUME_CHAPTERS = [
    ("Land and Labour", "Ayse Yilmaz"),
    ("Markets and Mobility", "Burak Demir"),
    ("Household Strategies", "Carla Moretti"),
]


def build_edited_volume() -> List[Image.Image]:
    """Front matter in roman numerals, three authored chapters, running headers and blank versos."""
    w, h = 1654, 2339  # A4 at 200 DPI
    f, big = font("Times New Roman.ttf", 32), font("Times New Roman.ttf", 62)
    head, folio_f = font("Times New Roman.ttf", 28), font("Times New Roman.ttf", 28)
    pages: List[Image.Image] = []

    def page() -> Tuple[Image.Image, ImageDraw.ImageDraw]:
        im = paper(w, h)
        return im, ImageDraw.Draw(im)

    def folio(d, text, left):
        d.text((200 if left else w - 280, 150), text, fill=12, font=folio_f)

    im, d = page()  # title page
    d.text((300, 800), "THE RURAL WORLD", fill=12, font=big)
    d.text((300, 950), "Essays on Agrarian Change", fill=12, font=font("Times New Roman.ttf", 40))
    pages.append(im)
    pages.append(page()[0])  # blank verso
    im, d = page()  # contents (printed TOC with leaders)
    folio(d, "iii", False)
    d.text((300, 300), "Contents", fill=12, font=big)
    entries = [("Preface", "v"), ("1  Land and Labour", "1"), ("2  Markets and Mobility", "6"), ("3  Household Strategies", "11")]
    for i, (t, n) in enumerate(entries):
        y = 520 + i * 90
        d.text((300, y), t, fill=12, font=f)
        d.text((w - 330, y), n, fill=12, font=f)
        x0 = 300 + int(d.textlength(t, font=f)) + 16
        d.text((x0, y), "." * int((w - 360 - x0) // d.textlength(".", font=f)), fill=12, font=f)  # typed dot leader
    pages.append(im)
    pages.append(page()[0])  # blank verso
    im, d = page()  # preface
    folio(d, "v", False)
    d.text((300, 300), "Preface", fill=12, font=big)
    body_lines(d, 250, 1400, 480, 30, f, 52)
    pages.append(im)
    pages.append(page()[0])  # blank verso

    folio_no = 1
    for ci, (title, author) in enumerate(VOLUME_CHAPTERS):
        im, d = page()  # chapter opener
        d.text((250, 420), f"{ci + 1}", fill=12, font=big)
        d.text((250, 520), title, fill=12, font=big)
        d.text((250, 640), author, fill=12, font=font("Times New Roman.ttf", 40))
        body_lines(d, 250, 1400, 800, 25, f, 52)
        folio(d, str(folio_no), False)
        pages.append(im)
        folio_no += 1
        for k in range(3):  # body: verso carries the author, recto the chapter title
            im, d = page()
            verso = folio_no % 2 == 0
            d.text((250, 150), author if verso else title, fill=12, font=head)
            folio(d, str(folio_no), verso)
            body_lines(d, 250, 1400, 300, 38, f, 52, start=folio_no)
            pages.append(im)
            folio_no += 1
        if ci < len(VOLUME_CHAPTERS) - 1:
            pages.append(page()[0])  # blank verso before the next chapter
            folio_no += 1
    return pages


def scenario_edited_volume(tmp: Path) -> None:
    banner("6. Edited multi-author volume: bookmarks, roman/arabic page labels, no running-header leakage")
    pages = build_edited_volume()
    src = tmp / "s6.pdf"
    save_pdf(pages, src, dpi=200)
    out = tmp / "s6_out.pdf"
    res = process_pdf(
        src, out,
        base_settings(dpi=200, auto_toc=True, auto_page_labels=True, blank_page_mode="keep_white", export_markdown=True),
        tmp / "s6_work",
    )
    doc = pymupdf.open(str(out))
    toc = doc.get_toc()
    labels = [doc[i].get_label() for i in range(len(doc))]
    doc.close()
    titles = [t[1] for t in toc]
    print(f"  pages={res.output_pages} blanks kept  bookmarks={len(toc)}  toc_source={res.toc_source}")
    print(f"  bookmark titles: {titles}")
    print(f"  page labels: {labels[:10]} ... {labels[-4:]}")
    for ch_title, author in VOLUME_CHAPTERS:
        assert any(ch_title.lower() in t.lower() for t in titles), f"Chapter bookmark missing: {ch_title}"
    leaked = [t for t in titles if any(a.lower() in t.lower() for _, a in VOLUME_CHAPTERS) and not any(c.lower() in t.lower() for c, _ in VOLUME_CHAPTERS)]
    assert not leaked, f"Running headers (author names) leaked into bookmarks: {leaked}"
    assert all(".." not in t and len(t) < 60 for t in titles), f"Leader-dot residue in bookmark titles: {titles}"
    assert len(titles) == len(set(t.lower() for t in titles)), f"Duplicate bookmarks (running header repeated?): {titles}"
    assert res.page_label_ranges >= 2, f"Expected roman front matter + arabic body ranges, got {res.page_label_rules}"
    styles = {r["style"] for r in res.page_label_rules}
    assert "r" in styles and "D" in styles, f"Roman + decimal label rules expected, got {res.page_label_rules}"
    md = Path(res.markdown_path).read_text(encoding="utf-8") if res.markdown_path else ""
    assert md, "Markdown export missing"
    for _, author in VOLUME_CHAPTERS:
        assert md.lower().count(author.lower()) <= 2, f"Running header '{author}' repeated through the Markdown export"


# ---------------------------------------------------------------------------
# Unit checks
# ---------------------------------------------------------------------------


def unit_checks(tmp: Path) -> None:
    banner("Unit checks: tone curve, compact ink, classifier, stripes, despeckle gate, dewarp gate, margins")
    # Tone curve: paper -> 255, cores -> 0, soft edges kept (anti-aliased, not 1-bit)
    base = np.full((600, 600), 232, np.uint8)
    cv2.putText(base, "Hg", (60, 360), cv2.FONT_HERSHEY_TRIPLEX, 7, 40, 8, cv2.LINE_AA)
    tone = print_tone_curve(base)
    assert tone[5, 5] == 255 and int(tone.min()) == 0, (tone[5, 5], tone.min())
    assert len(np.unique(tone)) > 40, "Tone curve collapsed into hard black/white"

    # Compact ink: faint thin serif stays connected where plain thresholding breaks it
    thin, _ = build_thin_page()
    arr = np.array(thin)
    soft = compact_soft_ink(arr, DPI)
    n_soft = cv2.connectedComponents((soft < 140).astype(np.uint8), connectivity=8)[0]
    n_ref = cv2.connectedComponents((arr < 175).astype(np.uint8), connectivity=8)[0]
    n_plain = cv2.connectedComponents((arr < 120).astype(np.uint8), connectivity=8)[0]
    print(f"  compact ink components: soft={n_soft} reference={n_ref} naive-threshold={n_plain}")
    assert n_soft <= 1.05 * n_ref

    # Classifier on non-graphic pages
    text_page = paper()
    body_lines(ImageDraw.Draw(text_page), 300, 2200, 400, 40, font("Times New Roman.ttf", 48), 70)
    assert not classify_page_content(np.array(text_page), DPI).graphic, "Plain prose misclassified as graphic"
    assert classify_page_content(np.array(build_thin_page()[0]), DPI).faint, "Faint page not flagged"

    # Spine-stripe criteria: isolated character-sized blobs are never stripes; a physical edge band is
    assert not stripe_is_physical((900, 1500, 14, 22, 160), A4_W, A4_H, DPI), "Glyph-sized blob called a stripe"
    assert stripe_is_physical((0, 100, 90, 3000, 250000), A4_W, A4_H, DPI), "Edge-attached dark band missed"
    assert not stripe_is_physical((500, 600, 6, 700, 3000), A4_W, A4_H, DPI), "Short floating bar called a stripe"

    # Distance-gated despeckle: dust in open space goes, marks hugging glyphs stay
    page = np.array(paper())
    img = Image.fromarray(page)
    d = ImageDraw.Draw(img)
    body_lines(d, 300, 2200, 500, 12, font("Times New Roman.ttf", 50), 90)
    d.text((300, 1800), "Köyü Şükriye ğ ı İ â î û é è ä ß", fill=10, font=font("Times New Roman.ttf", 50))
    page = np.array(img)
    page[150:152, 400:402] = 10  # far-away speck
    page[2600:2602, 1500:1502] = 10
    cleaned = _gentle_despeckle(page, dpi=DPI, threshold=182)
    assert cleaned[150:152, 400:402].min() > 200 and cleaned[2600:2602, 1500:1502].min() > 200, "Open-space specks kept"
    diac = (page[1780:1900, 290:1500] < 140) & ~(cleaned[1780:1900, 290:1500] < 140)
    assert int(diac.sum()) == 0, f"Diacritic pixels removed by despeckle: {int(diac.sum())}"

    # Dewarp gate: flat page untouched (same array), bowed baselines straightened
    flat = np.array(text_page)
    out, _, curved = detect_and_dewarp_spine(flat, None, dpi=DPI, apply_dewarp=True)
    assert out is flat and not curved, "Flat page was modified by the dewarp stage"
    ys, xs = np.mgrid[0:A4_H, 0:A4_W].astype(np.float32)
    bow = (28.0 * np.cos((xs / A4_W - 0.5) * np.pi)).astype(np.float32)  # 28 px baseline bow
    warped = cv2.remap(flat, xs, ys + bow, cv2.INTER_CUBIC, borderValue=246)
    _, _, curved = detect_and_dewarp_spine(warped, None, dpi=DPI, apply_dewarp=False)
    assert curved, "Bowed baselines not detected"

    # Margin presets
    book = margin_pads_px(CleaningSettings(margin_style="book"), 300)
    compact = margin_pads_px(CleaningSettings(margin_style="compact"), 300)
    custom = margin_pads_px(CleaningSettings(margin_style="custom", padding_mm=10), 300)
    mm = lambda px: px / 300 * 25.4
    assert [round(mm(v), 1) for v in book] == [15.0, 15.0, 15.0, 17.5], book
    assert all(round(mm(v), 1) == 6.0 for v in compact) and all(round(mm(v), 1) == 10.0 for v in custom)

    # Header / body detection used to lock the running-header baseline
    mask = np.zeros((1200, 800), np.uint8)
    mask[100:130, 100:700] = 1  # header
    for k in range(10):
        mask[260 + k * 60 : 290 + k * 60, 100:700] = 1
    header_base, body_top = _header_and_body_tops(mask, 1.0)
    assert header_base is not None and 126 <= header_base <= 131 and body_top == 260, (header_base, body_top)
    mask2 = mask.copy()
    mask2[100:130] = 0
    assert _header_and_body_tops(mask2, 1.0)[0] is None, "Headerless page reported a header"
    print("  all unit checks passed")


# ---------------------------------------------------------------------------
# Scenario 7: full-bleed photographic cover
# ---------------------------------------------------------------------------

def build_photo_cover() -> Image.Image:
    """Dark, textured full-bleed cover photograph (storm sky) with a bright title and a black foot band."""
    rng = np.random.default_rng(5)
    ys, xs = np.mgrid[0:A4_H, 0:A4_W].astype(np.float32)
    sky = 95 + 55 * np.sin(xs / 380.0) * np.cos(ys / 520.0) + 30 * (1.0 - ys / A4_H)
    sky += cv2.GaussianBlur(rng.normal(0, 14, (A4_H, A4_W)).astype(np.float32), (0, 0), 6)
    sky[int(A4_H * 0.90):, :] = 18  # black ground band running to the page edge
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.text((900, 420), "STORM OVER THE VALLEY", fill=235, font=font("Georgia.ttf", 150))   # title crosses the right side
    d.text((1450, 3560), "JANE Q. AUTHOR", fill=240, font=font("Georgia.ttf", 110))    # credit inside the foot band
    return img


def scenario_photo_cover(tmp: Path) -> None:
    banner("7. Full-bleed photographic cover: nothing is peeled off as 'scanner border' / 'stripe'")
    cover = build_photo_cover()
    work = tmp / "s7"
    work.mkdir()
    src = np.array(cover, dtype=np.uint8)
    for quality in ("print_ready", "compact_1bit"):
        meta, cleaned = clean_one(cover, work, quality_mode=quality)
        x0, y0, x1, y1 = meta["content_bbox"]
        cover_frac = ((x1 - x0) / A4_W, (y1 - y0) / A4_H)
        right = (slice(int(A4_H * 0.25), int(A4_H * 0.85)), slice(int(A4_W * 0.93), None))  # sky only (no title)
        foot = (slice(int(A4_H * 0.92), None), slice(0, int(A4_W * 0.55)))                     # ground band, no credit
        white_right = float((cleaned[right] >= 240).mean())
        white_foot = float((cleaned[foot] >= 240).mean())
        print(f"  [{quality}] kind={meta['render_kind']}  content box={cover_frac[0]:.3f} x {cover_frac[1]:.3f}  "
              f"white in right sky strip={white_right:.3f}, foot band={white_foot:.3f}")
        assert meta["render_kind"] in ("photo_gray", "color"), f"Cover not treated as a photograph: {meta['render_kind']}"
        assert cover_frac[0] >= 0.97 and cover_frac[1] >= 0.97, f"Cover content box cropped: {cover_frac}"
        assert white_right < 0.02 and white_foot < 0.02, "Dark cover edges were wiped to white"
    out, res = run_pipeline([cover], tmp, "s7_cover", quality_mode="print_ready", preserve_cover=False)
    page = render_gray(out, 0, 100)
    h, w = page.shape
    inner = page[int(h * 0.04):int(h * 0.96), int(w * 0.04):int(w * 0.96)]
    dark_cols = float((inner < 200).any(axis=0).mean())
    dark_rows = float((inner < 200).any(axis=1).mean())
    print(f"  delivered cover: dark content spans {dark_cols:.2f} of the width and {dark_rows:.2f} of the height")
    assert dark_cols >= 0.9 and dark_rows >= 0.85, "Delivered cover lost its right / bottom part"


# ---------------------------------------------------------------------------
# Scenario 8: 2-up spread with a sideways table on one half + a caption set at the paper edge
# ---------------------------------------------------------------------------

CAPTION = "Table 3.3 Class position of stayers and movers by country"


def build_sideways_table_half() -> Image.Image:
    """Portrait scan of a landscape table: caption 1.8 % from the paper edge, text running bottom-to-top."""
    t = paper(A4_H, A4_W, value=246)                     # upright landscape table page (3508 x 2480)
    d = ImageDraw.Draw(t)
    d.text((260, 44), CAPTION, fill=12, font=font("Times New Roman.ttf", 48))   # glyph tops sit inside the 2 % edge zone
    d.line([(260, 160), (3250, 160)], fill=30, width=3)
    f = font("Arial.ttf", 46)
    heads = ["Region", "Population", "Households", "Total", "Rate"]
    xs = [300, 900, 1650, 2400, 2950]
    for h_, x in zip(heads, xs):
        d.text((x, 200), h_, fill=15, font=f)
    d.line([(260, 290), (3250, 290)], fill=30, width=2)
    cities = ["Konya", "Ankara", "Izmir", "Bursa", "Adana", "Mersin", "Sivas", "Kars", "Van", "Rize"]
    for r, name in enumerate(cities):
        y = 330 + r * 110
        d.text((xs[0], y), name, fill=15, font=f)
        for c in range(1, 5):
            d.text((xs[c], y), f"{(r + 3) * (c + 7) * 113 % 99000:,}", fill=15, font=f)
    d.line([(260, 330 + len(cities) * 110 + 20), (3250, 330 + len(cities) * 110 + 20)], fill=30, width=2)
    return t.rotate(90, expand=True, fillcolor=246)      # top of the table -> left paper edge, reads bottom-to-top


def scenario_spread_table(tmp: Path) -> None:
    banner("8. 2-up spread, sideways table on one half: turned upright, readable, edge caption not clipped")
    left = build_book_page(1.0, 0.0, 30, (250, 2230), "THE RURAL ECONOMY", "62")
    right = build_sideways_table_half()
    spread = Image.new("L", (A4_W * 2, A4_H), 246)
    spread.paste(left.convert("L"), (0, 0))
    spread.paste(right.convert("L"), (A4_W, 0))
    for quality in ("print_ready", "compact_1bit"):
        out, res = run_pipeline([spread], tmp, f"s8_{quality}", quality_mode=quality, split_2up=True)
        text = pdf_text(out)
        table_words = [w_ for w_ in TABLE_WORDS if w_ in text] + [w_ for w_ in ("Rize", "Sivas", "Kars") if w_ in text]
        caption_words = [w_ for w_ in CAPTION.split() if w_ in text]
        print(f"  [{quality}] pages={res.output_pages}  table words {len(table_words)}  caption words {len(caption_words)}/{len(CAPTION.split())}")
        assert res.output_pages == 2, f"2-up spread not split into two pages: {res.output_pages}"
        assert len(table_words) >= 11, f"Sideways table half was not turned upright / is unreadable ({quality}): {table_words}"
        assert len(caption_words) >= len(CAPTION.split()) - 1, f"Edge caption clipped ({quality}): {caption_words}"


def main() -> None:
    t0 = time.monotonic()
    only = set(sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix="apc_reg_") as td:
        tmp = Path(td)
        steps = [
            ("unit", unit_checks), ("s1", scenario_left_margin), ("s2", scenario_thin_and_faint),
            ("s3", scenario_graphics), ("s4", scenario_mixed_language), ("s5", scenario_geometry),
            ("s6", scenario_edited_volume), ("s7", scenario_photo_cover), ("s8", scenario_spread_table),
        ]
        for key, fn in steps:
            if only and key not in only:
                continue
            t = time.monotonic()
            fn(tmp)
            print(f"  ({key} passed in {time.monotonic() - t:.1f} s)")
    print(f"\nAll regression scenarios passed in {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
