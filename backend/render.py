"""Page rendering engines: Print-Ready (smooth 8-bit grayscale) and Compact Archival (stroke-safe 1-bit).

Both engines start from an illumination-normalised grayscale page (paper ~ white, ink dark) and are
document-agnostic: every level is measured from the page's own histogram, every size from its DPI.

* ``print_tone_curve`` - black-point / white-point stretch plus a gentle S-curve.  Stroke cores reach 0,
  paper becomes pure 255, and the anti-aliased edge pixels in between are kept, so serif crossbars, italics,
  superscripts and headings look like native typesetting when zoomed or printed.
* ``compact_soft_ink`` - supersampled Sauvola thresholding with thin-stroke recovery, returned as a soft
  (area-averaged) ink image that the page composer thresholds once at the final geometry.  Thin horizontal
  crossbars (``e`` vs ``c``) survive, faint pages are contrast-lifted first, and the result is losslessly
  JBIG2-encodable.
"""

from __future__ import annotations

import io
import struct
from typing import Optional, Tuple

import cv2
import numpy as np


def _histogram(gray: np.ndarray) -> np.ndarray:
    return cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)


def _otsu_level(hist: np.ndarray) -> int:
    total = hist.sum()
    if total <= 0:
        return 128
    levels = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * levels)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean0 = np.where(w0 > 0, m0 / w0, 0.0)
        mean1 = np.where(w1 > 0, (mt - m0) / w1, 0.0)
    between = w0 * w1 * (mean0 - mean1) ** 2
    return int(np.argmax(between))


def measure_tone_levels(gray: np.ndarray) -> Tuple[float, float, bool]:
    """Return (black_point, white_point, has_ink) measured from the page itself.

    white_point: just below the paper peak, so paper noise maps to pure white.
    black_point: where the darker 30% of ink pixels begin, so stroke cores reach pure black while the
                 lighter anti-aliased edge pixels keep their gradation.
    """
    hist = _histogram(gray)
    total = float(hist.sum())
    if total <= 0:
        return 40.0, 235.0, False
    paper_peak = int(np.argmax(hist[150:]) + 150)
    white_point = float(max(190, paper_peak - 10))
    otsu = min(_otsu_level(hist), int(white_point) - 25)
    ink_hist = hist[: max(otsu, 1)]
    ink_total = float(ink_hist.sum())
    if ink_total < total * 0.0008:  # almost no ink: pick a conservative curve
        return 60.0, white_point, False
    black_point = float(np.searchsorted(np.cumsum(ink_hist), ink_total * 0.30))
    return float(np.clip(black_point, 25.0, 120.0)), white_point, True


def print_tone_curve(norm_gray: np.ndarray, s_curve: float = 0.55) -> np.ndarray:
    """Smooth 8-bit tone curve: cores -> 0, paper -> 255, edge anti-aliasing preserved.

    ``s_curve`` blends a smoothstep into the linear ramp (0 = linear, 1 = full S).  Use a lower value for
    line art, where a strong S-curve would thicken hairlines.
    """
    black, white, has_ink = measure_tone_levels(norm_gray)
    lut = np.arange(256, dtype=np.float32)
    x = np.clip((lut - black) / max(white - black, 1.0), 0.0, 1.0)
    smooth = x * x * (3.0 - 2.0 * x)
    y = (1.0 - s_curve) * x + s_curve * smooth
    table = np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)
    table[lut >= white] = 255
    table[lut <= black] = 0
    return cv2.LUT(norm_gray, table)


def faint_page_gain(norm_gray: np.ndarray) -> float:
    """Contrast pre-lift factor for low-contrast scans (1.0 = page already has full-strength ink)."""
    black, white, has_ink = measure_tone_levels(norm_gray)
    if not has_ink:
        return 1.0
    depth = 255.0 - black               # how dark the ink cores really get
    return float(np.clip(150.0 / max(depth, 1.0), 1.0, 3.2))


def _supersample_factor(dpi: int, megapixels: float) -> float:
    """Aim for ~450-600 DPI-equivalent before thresholding without exhausting memory."""
    if dpi >= 450:
        return 1.0
    factor = min(1.5, 500.0 / max(dpi, 1))
    while factor > 1.0 and megapixels * factor * factor > 21.0:
        factor -= 0.1
    return max(1.0, round(factor, 2))


def _shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """img translated so that out[y, x] = img[y + dy, x + dx] (edge replicated)."""
    h, w = img.shape
    padded = cv2.copyMakeBorder(img, abs(dy), abs(dy), abs(dx), abs(dx), cv2.BORDER_REPLICATE)
    y0, x0 = abs(dy) + dy, abs(dx) + dx
    return padded[y0 : y0 + h, x0 : x0 + w]


def compact_soft_ink(norm_gray: np.ndarray, dpi: int, sauvola_k: float = 0.22) -> np.ndarray:
    """Stroke-preserving 1-bit decision, returned as a soft image (0 = ink, 255 = paper) at the input size.

    Pipeline: faint-page contrast pre-lift -> supersample -> Sauvola local threshold -> always-ink cores and
    never-ink paper -> thin-stroke valley recovery (touching an ink core) -> area-average back down.
    """
    h, w = norm_gray.shape
    gain = faint_page_gain(norm_gray)
    gray = norm_gray
    if gain > 1.05:
        gray = np.clip(255.0 - (255.0 - norm_gray.astype(np.float32)) * gain, 0, 255).astype(np.uint8)
    black, white, _ = measure_tone_levels(gray)

    factor = _supersample_factor(dpi, h * w / 1e6)
    if factor > 1.0:
        work = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    else:
        work = gray
    eff_dpi = dpi * factor

    window = max(15, int(round(0.085 * eff_dpi)) | 1)
    wf = work.astype(np.float32)
    mean = cv2.boxFilter(wf, -1, (window, window), normalize=True, borderType=cv2.BORDER_REPLICATE)
    wf *= wf
    sq_mean = cv2.boxFilter(wf, -1, (window, window), normalize=True, borderType=cv2.BORDER_REPLICATE)
    del wf
    std = np.sqrt(np.maximum(sq_mean - mean * mean, 0.0))
    del sq_mean
    threshold = mean * (1.0 + sauvola_k * (std / 128.0 - 1.0))
    del mean, std

    ink = work < threshold
    del threshold
    ink &= work < (white - 0.12 * (white - black))            # paper-level pixels are never ink
    core_cut = black + 0.40 * (white - black)
    core = work <= core_cut                                   # large solid glyph interiors are always ink
    ink |= core

    # Thin strokes (serif crossbars, hairlines, superscript strokes) are local intensity valleys that Sauvola
    # can lose: re-add them when they touch an ink core, so isolated dust never gets re-inked.
    span = 2 if eff_dpi < 450 else 3
    depth = 0.26 * (white - black)
    dark_enough = work < (white - 0.22 * (white - black))
    valley_v = (_shift(work, -span, 0).astype(np.int16) - work >= depth) & (_shift(work, span, 0).astype(np.int16) - work >= depth)
    valley_h = (_shift(work, 0, -span).astype(np.int16) - work >= depth) & (_shift(work, 0, span).astype(np.int16) - work >= depth)
    near_ink = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ink |= (valley_v | valley_h) & dark_enough & near_ink
    del valley_v, valley_h, near_ink, dark_enough, core

    ink_u8 = (~ink).astype(np.uint8) * 255                    # 0 = ink
    if factor > 1.0:
        ink_u8 = cv2.resize(ink_u8, (w, h), interpolation=cv2.INTER_AREA)
    return ink_u8


# ---------------------------------------------------------------------------
# Print-Ready storage: 4-bit indexed grayscale (lossless Flate, no JPEG artefacts)
# ---------------------------------------------------------------------------

INDEXED_LEVEL_STEPS = (16, 12, 8, 6, 5)    # finest first; even 5 levels anti-alias every edge at 300+ dpi
INDEXED_BUDGET_BYTES = 340 * 1024          # target per page; the finest level count that fits wins


def _indexed_png_bytes(canvas: np.ndarray, levels: int, dpi: int, compress_level: int) -> bytes:
    from PIL import Image

    idx = np.rint(canvas.astype(np.float32) * ((levels - 1) / 255.0)).astype(np.uint8)
    img = Image.fromarray(idx, mode="L").convert("P")
    palette = [int(round(i * 255.0 / (levels - 1))) if i < levels else 0 for i in range(256) for _ in range(3)]
    img.putpalette(palette)
    buf = io.BytesIO()
    img.save(buf, format="PNG", bits=4, dpi=(dpi, dpi), compress_level=compress_level)
    return buf.getvalue()


def save_indexed_gray_png(
    canvas: np.ndarray,
    path: str,
    dpi: int,
    budget_bytes: int = INDEXED_BUDGET_BYTES,
    steps: Tuple[int, ...] = INDEXED_LEVEL_STEPS,
) -> int:
    """Write ``canvas`` (uint8 gray) as a 4-bit indexed PNG and return the number of gray levels used.

    The finest of 16/12/8/6/5 levels whose encoded size fits ``budget_bytes`` is kept (a clean page lands on 16;
    a page with dense, noisy edge detail steps down).  ``steps=(16,)`` pins the finest setting (figures, music).  Paper stays exactly 255 and ink exactly 0 at every
    setting, so only the anti-aliasing ramp between them gets coarser (max step error 12 % at 5 levels).
    """
    data = b""
    used = steps[-1]
    for levels in steps:
        data = _indexed_png_bytes(canvas, levels, dpi, compress_level=9)
        used = levels
        if len(data) <= budget_bytes:
            break
    with open(path, "wb") as fh:
        fh.write(data)
    return used


def read_indexed_png(path: str) -> Optional[Tuple[int, int, int, bytes, bytes]]:
    """Parse a 4-bit indexed PNG: (width, height, bit_depth, gray_palette, concatenated IDAT) or None."""
    with open(path, "rb") as fh:
        blob = fh.read()
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos, ihdr, palette, idat = 8, None, None, []
    while pos + 8 <= len(blob):
        (length,) = struct.unpack(">I", blob[pos:pos + 4])
        kind, body = blob[pos + 4:pos + 8], blob[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            palette = body
        elif kind == b"IDAT":
            idat.append(body)
    if ihdr is None or palette is None or ihdr[3] != 3 or ihdr[2] not in (1, 2, 4):
        return None
    gray = bytes(palette[i * 3] for i in range(len(palette) // 3))
    return ihdr[0], ihdr[1], ihdr[2], gray, b"".join(idat)


def add_indexed_image_xref(doc, path: str) -> Optional[int]:
    """Embed an indexed PNG as a native 4-bit Indexed/DeviceGray Flate image object (PNG predictor 15).

    PyMuPDF's own PNG import would expand it to 8-bit; this keeps the packed samples untouched.
    Returns the new xref, or None when the PNG is not a small indexed one (caller falls back).
    """
    info = read_indexed_png(path)
    if info is None:
        return None
    w, h, depth, gray, data = info
    xref = doc.get_new_xref()
    doc.update_object(xref, "<< >>")
    doc.update_stream(xref, data, compress=False, new=True)
    entries = {
        "Type": "/XObject", "Subtype": "/Image", "Width": str(w), "Height": str(h),
        "BitsPerComponent": str(depth),
        "ColorSpace": f"[/Indexed /DeviceGray {len(gray) - 1} <{gray.hex()}>]",
        "Filter": "/FlateDecode",
        "DecodeParms": f"<< /Predictor 15 /Colors 1 /BitsPerComponent {depth} /Columns {w} >>",
    }
    for key, value in entries.items():
        doc.xref_set_key(xref, key, value)
    return xref
