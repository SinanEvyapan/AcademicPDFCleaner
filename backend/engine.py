"""Core parallel PDF diagnosis, conditional restoration, OCR, and academic navigation engine."""

from __future__ import annotations

import multiprocessing
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image

from backend.navigation import (
    apply_navigation_and_linearize,
    build_automatic_toc,
    compute_ocr_health_report,
    detect_automatic_page_labels,
    export_clean_markdown,
    format_toc_as_bookmarks_text,
    parse_bookmarks_text,
    remap_existing_toc,
)
from backend.profiles import CleaningSettings, PageLabelRule
from backend.geometry import estimate_skew_precise, fit_curvature_polynomial, looks_rotated_quarter_turn
from backend.pageclass import classify_page_content
from backend.render import add_indexed_image_xref, compact_soft_ink, print_tone_curve, save_indexed_gray_png
from backend.typography import (
    baseline_marks,
    build_typography_map,
    glyph_height,
    hanging_column_labels,
    open_whitespace_distance,
    protect_neighbours,
    stripe_is_physical,
)

HOMEBREW_PATHS = ["/opt/homebrew/bin", "/usr/local/bin"]


def build_tool_env() -> Dict[str, str]:
    """Return process environment with Homebrew paths guaranteed on PATH."""
    env = os.environ.copy()
    existing = env.get("PATH", "")
    parts = [p for p in existing.split(":") if p]
    for hp in reversed(HOMEBREW_PATHS):
        if hp not in parts:
            parts.insert(0, hp)
    env["PATH"] = ":".join(parts)
    return env


def find_binary(name: str) -> Optional[str]:
    """Locate a CLI tool on PATH including Homebrew directories."""
    env = build_tool_env()
    return shutil.which(name, path=env["PATH"])


def check_environment() -> Dict[str, Any]:
    """Inspect availability of external CLI dependencies and Tesseract languages."""
    env = build_tool_env()
    tools = {}
    for tool in ("ocrmypdf", "tesseract", "jbig2", "qpdf"):
        tools[tool] = shutil.which(tool, path=env["PATH"])

    langs: List[str] = []
    if tools["tesseract"]:
        try:
            proc = subprocess.run(
                [tools["tesseract"], "--list-langs"],
                capture_output=True,
                text=True,
                env=env,
                timeout=10,
                check=False,
            )
            lines = (proc.stdout + "\n" + proc.stderr).splitlines()
            for line in lines:
                s = line.strip()
                if s and not s.lower().startswith("list of available") and " " not in s:
                    langs.append(s)
        except Exception:
            pass

    required_langs = ["eng", "tur", "fra", "deu"]
    return {
        "tools": tools,
        "all_tools_ready": all(bool(v) for v in tools.values()),
        "tesseract_langs": sorted(set(langs)),
        "required_langs_ready": all(l in langs for l in required_langs),
        "cpu_count": os.cpu_count() or 4,
    }


# ---------------------------------------------------------------------------
# 1. PDF Restriction Unlock (qpdf --decrypt)
# ---------------------------------------------------------------------------


def unlock_pdf_if_needed(input_pdf: Path, dest_dir: Path) -> Tuple[Path, bool]:
    """Detect owner-restricted/copy-protected PDFs and decrypt cleanly via qpdf --decrypt."""
    needs_unlock = False
    try:
        doc = pymupdf.open(str(input_pdf))
        try:
            if doc.is_encrypted:
                needs_unlock = True
            else:
                # Check if copy/extract/modify permissions bitmask has restrictions
                perms = int(getattr(doc, "permissions", -1))
                if perms != -1 and (perms & int(getattr(pymupdf, "PDF_PERM_COPY", 16))) == 0:
                    needs_unlock = True
        finally:
            doc.close()
    except Exception:
        needs_unlock = True

    env = build_tool_env()
    qpdf_bin = shutil.which("qpdf", path=env["PATH"])
    if not needs_unlock and qpdf_bin:
        chk = subprocess.run(
            [qpdf_bin, "--is-encrypted", str(input_pdf)],
            capture_output=True,
            env=env,
            check=False,
        )
        # qpdf --is-encrypted returns exit code 0 when encrypted!
        if chk.returncode == 0:
            needs_unlock = True

    if not needs_unlock or not qpdf_bin:
        return input_pdf, False

    dest_dir.mkdir(parents=True, exist_ok=True)
    unlocked_path = dest_dir / f"{input_pdf.stem}_unlocked.pdf"
    proc = subprocess.run(
        [qpdf_bin, "--decrypt", str(input_pdf), str(unlocked_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode in (0, 3) and unlocked_path.exists() and unlocked_path.stat().st_size > 0:
        return unlocked_path, True
    return input_pdf, False


def inspect_pdf(pdf_path: Path) -> Dict[str, Any]:
    """Inspect a PDF for page count, dimensions, file size, and text-layer status."""
    size_bytes = pdf_path.stat().st_size
    doc = pymupdf.open(str(pdf_path))
    try:
        page_count = len(doc)
        sample_indices = (
            sorted(
                set(
                    list(range(min(5, page_count)))
                    + [page_count // 2]
                    + [max(0, page_count - 1)]
                )
            )
            if page_count > 0
            else []
        )

        text_pages = 0
        total_chars = 0
        landscape_count = 0
        for idx in sample_indices:
            p = doc[idx]
            rect = p.rect
            if rect.width > rect.height * 1.1:
                landscape_count += 1
            txt = p.get_text("text").strip()
            if len(txt) >= 25:
                text_pages += 1
                total_chars += len(txt)

        if not sample_indices:
            text_status = "empty"
        elif text_pages == 0:
            text_status = "none"
        elif text_pages < len(sample_indices):
            text_status = "partial"
        else:
            text_status = "present"

        return {
            "page_count": page_count,
            "size_bytes": size_bytes,
            "text_layer_status": text_status,
            "sampled_text_chars": total_chars,
            "likely_2up": landscape_count > (len(sample_indices) // 2) if sample_indices else False,
        }
    finally:
        doc.close()


def render_thumbnail_png(pdf_path: Path, page_num_1based: int, max_width: int = 260) -> bytes:
    """Render a flattened composite thumbnail PNG for a 1-based page number."""
    doc = pymupdf.open(str(pdf_path))
    try:
        idx = max(0, min(len(doc) - 1, page_num_1based - 1))
        page = doc[idx]
        scale = max_width / max(1.0, float(page.rect.width))
        scale = min(2.0, max(0.2, scale))
        mat = pymupdf.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# 2 & 3. Database Cover Page & Born-Digital Guard Detectors
# ---------------------------------------------------------------------------


def _classify_splash_text(text: str) -> Optional[str]:
    """Name the digitisation provider whose boilerplate `text` is, or None for real content."""
    low = text.lower()
    if not low.strip():
        return None
    # A page with an Abstract and a lot of real prose is article content, never a splash page
    word_count = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĞğİıŞş]{2,}", low))
    if re.search(r"\b(?:abstract|özet|résumé|zusammenfassung)\b", low) and word_count > 260:
        return None

    def has(*needles: str) -> bool:
        return any(n in low for n in needles)

    # Title and copyright pages are the book's own content, even when they mention a digitiser.  Only an
    # unmistakable boilerplate phrase overrides the publisher-page markers.
    strong = has(
        "digitized by the internet archive", "digital copy of a book that was preserved for generations",
        "this content downloaded", "your use of the jstor archive", "terms and conditions of use",
        "reproduced with permission of the copyright owner", "access provided by", "generated on 20", "digitized by google",
    )
    publisher_page = has(
        "all rights reserved", "isbn", "library of congress", "first published", "printed in", "first edition",
        "cataloguing", "cataloging", "© ", "(c) 19", "(c) 20", "tüm hakları", "baskı", "yayınevi",
    )
    if publisher_page and not strong:
        return None

    if "jstor" in low and has(
        "downloaded from", "terms and conditions", "your use of the jstor", "jstor.org",
        "collaborating with jstor", "all use subject to",
    ):
        return "JSTOR"
    if "proquest" in low and has(
        "downloaded", "reproduced with permission", "further reproduction", "copyright", "umi", "proquest.com",
    ):
        return "ProQuest"
    if has(
        "digital copy of a book that was preserved for generations", "google book search",
        "books.google.com", "digitized by google", "we also ask that you",
    ) and has("google"):
        return "Google Books"
    if has("internet archive", "archive.org") and has(
        "digitized by", "google", "internet archive", "funding", "public domain", "book contributor",
        "/details/", "borrow", "contributor", "uploaded by",
    ):
        return "Archive.org"
    if "project muse" in low and has("access provided by", "muse.jhu.edu"):
        return "Project MUSE"
    if "hathitrust" in low and has("hathitrust.org", "generated on", "digitized by"):
        return "HathiTrust"
    return None


def detect_splash_pages(
    doc: pymupdf.Document, quick_ocr_fn: Optional[Callable[[np.ndarray], str]] = None
) -> Dict[str, Any]:
    """Find digitisation splash pages (JSTOR, ProQuest, Google Books, Internet Archive, HathiTrust, MUSE).

    Checked: the front-matter pages 1-6 (the sheet often follows a cover, bookplate or half-title) and the
    last two pages.  Text-layer pages are read directly; image-only pages are OCR-probed at 120 DPI in
    parallel, but beyond page 1 only when they are sparse (a splash sheet is mostly white, prose is not).
    Title and copyright pages are never flagged (see _classify_splash_text).  `detected/provider/page` keep
    describing page 1 for older callers; `pages` lists every splash page (1-based).
    """
    n = len(doc)
    empty = {"detected": False, "provider": None, "page": None, "pages": [], "providers": {}}
    if n < 2:
        return empty

    front = list(range(1, min(n, 6) + 1)) if n >= 4 else [1]
    back = [pg for pg in (n - 1, n) if pg > 6 or (n >= 4 and pg > max(front))]
    candidates = sorted(set(front + back))
    texts: Dict[int, str] = {}
    ocr_jobs: Dict[int, np.ndarray] = {}
    for pg in candidates:
        page = doc[pg - 1]
        txt = page.get_text("text").strip()
        if len(txt) < 30 and quick_ocr_fn is not None:
            pix = page.get_pixmap(dpi=120, colorspace=pymupdf.csGRAY, alpha=False)
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
            dark = float(np.mean(gray < 140))
            if pg == 1 or 0.0004 <= dark <= 0.05:  # a splash sheet is sparse; prose / plates / blanks are not
                ocr_jobs[pg] = gray
        texts[pg] = txt
    if ocr_jobs and quick_ocr_fn is not None:
        with ThreadPoolExecutor(max_workers=min(len(ocr_jobs), 4)) as pool:
            for pg, out in zip(ocr_jobs, pool.map(quick_ocr_fn, ocr_jobs.values())):
                texts[pg] = out

    providers: Dict[int, str] = {}
    for pg in candidates:
        prov = _classify_splash_text(texts.get(pg, ""))
        if prov:
            providers[pg] = prov
    pages = sorted(providers)
    if len(pages) >= n:  # never drop the whole document
        pages = pages[:-1]
        providers.pop(max(providers), None)
    return {
        "detected": 1 in providers,
        "provider": providers.get(1),
        "page": 1 if 1 in providers else None,
        "pages": pages,
        "providers": {str(k): v for k, v in providers.items()},
    }


def detect_database_cover(doc: pymupdf.Document, quick_ocr_fn: Optional[Callable[[np.ndarray], str]] = None) -> Dict[str, Any]:
    """Splash-page detection (see detect_splash_pages); `detected` still refers to page 1 only."""
    return detect_splash_pages(doc, quick_ocr_fn)


def detect_born_digital(doc: pymupdf.Document, skip_page1: bool = False) -> bool:
    """Detect whether a PDF already consists of crisp native vector text without full-page scan rasters."""
    n_pages = len(doc)
    if n_pages == 0:
        return False

    start_idx = 1 if (skip_page1 and n_pages >= 2) else 0
    avail_indices = list(range(start_idx, n_pages))
    if not avail_indices:
        avail_indices = [0]

    if len(avail_indices) <= 6:
        sample_indices = avail_indices
    else:
        step = max(1, len(avail_indices) // 6)
        sample_indices = avail_indices[::step][:6]

    text_rich_pages = 0
    for idx in sample_indices:
        page = doc[idx]
        rect = page.rect
        page_area = max(1.0, float(rect.width * rect.height))

        # Check for full-page (or half-page large scan) raster images
        has_large_scan_raster = False
        try:
            for img_info in page.get_image_info():
                bbox = img_info.get("bbox")
                if bbox:
                    ix0, iy0, ix1, iy1 = bbox
                    img_area = max(0.0, (ix1 - ix0) * (iy1 - iy0))
                    if (img_area / page_area) >= 0.48:
                        has_large_scan_raster = True
                        break
        except Exception:
            if len(page.get_images()) > 0:
                has_large_scan_raster = True

        if has_large_scan_raster:
            return False

        txt = page.get_text("text").strip()
        if len(txt) < 35:
            continue

        # Check text encoding cleanliness (no garbled ToUnicode replacement chars)
        bad_chars = sum(1 for c in txt if c == "\ufffd" or (ord(c) < 32 and c not in "\n\r\t"))
        if (bad_chars / max(1, len(txt))) > 0.01:
            return False

        alnum = sum(1 for c in txt if c.isalnum())
        if (alnum / max(1, sum(1 for c in txt if not c.isspace()))) < 0.58:
            return False

        text_rich_pages += 1

    return text_rich_pages >= max(1, int(len(sample_indices) * 0.65))


# ---------------------------------------------------------------------------
# Image Processing Primitives (Top-level, macOS spawn-safe)
# ---------------------------------------------------------------------------


def _pixmap_to_rgb(pix: pymupdf.Pixmap) -> np.ndarray:
    """Convert a PyMuPDF RGB Pixmap into a contiguous uint8 HxWx3 numpy array."""
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        return arr[:, :, :3].copy()
    if pix.n == 1:
        return np.repeat(arr, 3, axis=2)
    return arr.copy()


# ---------------------------------------------------------------------------
# 4. Auto Orientation Fix (90° / 180° / 270° via Tesseract OSD + TSV Fallback)
# ---------------------------------------------------------------------------


def rotate_orthogonal_cw(img: np.ndarray, cw_degrees: int) -> np.ndarray:
    """Rotate image by 0, 90, 180, or 270 degrees clockwise."""
    deg = cw_degrees % 360
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def build_probe_env() -> Dict[str, str]:
    """Env for short Tesseract probes: one thread each, because several of them run side by side."""
    env = build_tool_env()
    env["OMP_THREAD_LIMIT"] = "1"
    return env


def _tsv_word_score(gray_crop: np.ndarray, tess_bin: str, env: Dict[str, str], lang_str: str) -> float:
    """Score valid recognized alphabetic words via fast Tesseract TSV probe."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = tf.name
    try:
        Image.fromarray(gray_crop, mode="L").save(tmp_png, format="PNG", compress_level=1)
        proc = subprocess.run(
            [tess_bin, tmp_png, "stdout", "-l", lang_str, "--psm", "6", "tsv"],
            capture_output=True,
            text=True,
            env=env,
            timeout=8,
            check=False,
        )
        score = 0.0
        for line in (proc.stdout or "").splitlines()[1:]:
            cols = line.split("\t")
            if len(cols) >= 12:
                try:
                    conf = float(cols[10])
                except ValueError:
                    continue
                word = cols[11].strip()
                alpha = sum(1 for c in word if c.isalpha())
                if conf >= 48.0 and alpha >= 3:
                    score += conf * min(3, alpha - 1)
                elif conf >= 70.0 and sum(1 for c in word if c.isdigit()) >= 3:
                    score += conf * 1.5  # figures read cleanly only when upright (tables are mostly numbers)
        return score
    except Exception:
        return 0.0
    finally:
        try:
            os.remove(tmp_png)
        except OSError:
            pass


def detect_page_orientation_cw(gray: np.ndarray) -> int:
    """Return clockwise rotation (0, 90, 180, 270) needed to orient text upright."""
    env = build_probe_env()
    tess_bin = shutil.which("tesseract", path=env["PATH"])
    if not tess_bin:
        return 0

    h, w = gray.shape
    max_dim = max(h, w)
    if max_dim > 1300:
        sc = 1300.0 / max_dim
        probe = cv2.resize(gray, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA)
    else:
        probe = gray

    # Normalize illumination lightly so dark grey photocopies don't confuse OSD
    norm_probe = _normalize_background(probe, strength="standard")

    # Step A: Fast Tesseract --psm 0 OSD check
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = tf.name
    osd_rot: Optional[int] = None
    osd_conf = 0.0
    try:
        Image.fromarray(norm_probe, mode="L").save(tmp_png, format="PNG", compress_level=1)
        proc = subprocess.run(
            [tess_bin, tmp_png, "stdout", "--psm", "0"],
            capture_output=True,
            text=True,
            env=env,
            timeout=8,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m_rot = re.search(r"Rotate:\s*(0|90|180|270)", out)
        m_conf = re.search(r"Orientation confidence:\s*([0-9.]+)", out)
        if m_rot:
            osd_rot = int(m_rot.group(1))
        if m_conf:
            osd_conf = float(m_conf.group(1))
    except Exception:
        pass
    finally:
        try:
            os.remove(tmp_png)
        except OSError:
            pass

    if osd_rot is not None and osd_conf >= 2.2:
        return osd_rot

    # Step B: Fallback for sparse/noisy pages where --psm 0 says "Too few characters"
    ph, pw = norm_probe.shape
    cy0, cy1 = int(ph * 0.12), int(ph * 0.88)
    cx0, cx1 = int(pw * 0.12), int(pw * 0.88)
    core = norm_probe[cy0:cy1, cx0:cx1]
    if core.size == 0 or float(np.mean(core < 190)) < 0.003:
        return 0

    ink = (core < 185).astype(np.uint8)
    # Compare horizontal vs vertical line banding variance
    var_h = float(np.var(ink.mean(axis=1)))
    var_v = float(np.var(ink.mean(axis=0)))

    avail = set(check_environment().get("tesseract_langs", []))
    # One Latin model separates upright from rotated text as clearly as four, at a third of the cost
    probe_langs = next((l for l in ("tur", "eng") if l in avail), "eng")

    # Crop central text region (max 750x750) for sub-0.3s TSV word confidence test
    ch, cw = core.shape
    sub = core[: min(ch, 750), : min(cw, 750)]

    if var_v > var_h * 2.2 or looks_rotated_quarter_turn(norm_probe):
        # Text lines run vertically (sideways page, rotated table) -> compare 90 vs 270 CW.  Read from the
        # full-resolution page: a faint table's 16 px glyphs at probe size are too small to recognise.
        fh, fw = gray.shape
        fcore = gray[int(fh * 0.10) : int(fh * 0.90), int(fw * 0.10) : int(fw * 0.90)]
        crops = []
        for fy, fx in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0)):  # three windows: a table's words are not at one corner
            y0 = int(max(0, (fcore.shape[0] - 1000) * fy))
            x0 = int(max(0, (fcore.shape[1] - 1000) * fx))
            crops.append(_normalize_background(fcore[y0 : y0 + 1000, x0 : x0 + 1000], strength="standard"))
        s90 = sum(_tsv_word_score(rotate_orthogonal_cw(c, 90), tess_bin, env, probe_langs) for c in crops)
        s270 = sum(_tsv_word_score(rotate_orthogonal_cw(c, 270), tess_bin, env, probe_langs) for c in crops)
        if max(s90, s270) >= 90.0 and max(s90, s270) >= 1.4 * min(s90, s270):
            return 90 if s90 >= s270 else 270
        return osd_rot or 0

    # Text lines run horizontally -> compare 0 vs 180 CW
    s0 = _tsv_word_score(sub, tess_bin, env, probe_langs)
    s180 = _tsv_word_score(rotate_orthogonal_cw(core[max(0, ch - 750) :, : min(cw, 750)], 180), tess_bin, env, probe_langs)
    # Also test full-core 180 if bottom half was a photo/blank
    if s180 < 140.0 and s0 < 140.0:
        s180_top = _tsv_word_score(rotate_orthogonal_cw(sub, 180), tess_bin, env, probe_langs)
        s180 = max(s180, s180_top)

    if s180 > max(150.0, s0 * 1.6 + 80.0):
        return 180
    return 0


# ---------------------------------------------------------------------------
# 5. Adaptive 2-Up Double-Page Gutter Detection
# ---------------------------------------------------------------------------


def _detect_gutter_x(gray: np.ndarray) -> int:
    """Dynamically find the vertical split gutter within 42%-58% of page width."""
    h, w = gray.shape
    x_start = int(w * 0.42)
    x_end = int(w * 0.58)
    y_start = int(h * 0.08)
    y_end = int(h * 0.92)

    roi = gray[y_start:y_end, x_start:x_end]
    if roi.size == 0:
        return w // 2

    sigma = max(5.0, w / 220.0)
    local_bg = cv2.GaussianBlur(roi.astype(np.float32), (0, 0), sigmaX=sigma)
    ink = np.maximum(0.0, local_bg - roi.astype(np.float32))
    ink[ink < 18.0] = 0.0

    proj = ink.mean(axis=0)
    k = max(5, int(w * 0.01) | 1)
    kernel = cv2.getGaussianKernel(k, k / 3.0).ravel()
    smooth_proj = np.convolve(proj, kernel, mode="same")

    xs = np.arange(x_start, x_end, dtype=np.float32)
    center_penalty = ((xs - (w * 0.5)) / max(1.0, (w * 0.08))) ** 2
    scale_factor = max(0.5, float(smooth_proj.max()) * 0.04)
    score = smooth_proj + scale_factor * center_penalty

    best_idx = int(np.argmin(score))
    return x_start + best_idx


# ---------------------------------------------------------------------------
# 6. Conditional Highlighter Removal (HSV / Lab + Max-Channel Separation)
# ---------------------------------------------------------------------------


def _build_highlighter_mask(rgb: np.ndarray, dpi: int) -> np.ndarray:
    """Detect translucent highlighter bands (yellow, green, pink, cyan/blue) over dark text.

    Strictly requires dark ink strokes INSIDE each saturated translucent band so standalone
    color covers, color figures, and solid illustrations are never altered.
    """
    h, w = rgb.shape[:2]
    scale = dpi / 300.0

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    chroma = np.hypot(
        lab[:, :, 1].astype(np.float32) - 128.0,
        lab[:, :, 2].astype(np.float32) - 128.0,
    )

    # Translucent fluorescent/pastel dye on paper: bright in at least one RGB channel + saturated
    max_ch = rgb.max(axis=2)
    tinted = ((hsv[:, :, 1] >= 44) & (max_ch >= 115) & (chroma >= 15.0)).astype(np.uint8)
    if float(tinted.mean()) < 0.0015:
        return np.zeros((h, w), dtype=np.uint8)

    # Bridge across dark text characters sitting inside a highlighter stroke
    bridge_w = max(9, int(round(22 * scale)) | 1)
    bridge_h = max(5, int(round(10 * scale)) | 1)
    bridged = cv2.morphologyEx(
        tinted,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_w, bridge_h)),
    )

    # Identify dark text ink pixels (low minimum or maximum channel relative to bright dye)
    min_ch = rgb.min(axis=2)
    dark_text = (max_ch < 135) | ((max_ch < 175) & (min_ch < 85) & (hsv[:, :, 1] < 140))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    min_band_area = max(120, int(round(350 * (scale ** 2))))
    max_photo_height = int(h * 0.28)

    valid_mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_l):
        x, y, bw, bh, area = stats[lbl]
        if area < min_band_area:
            continue
        # Highlighter strokes are horizontal bands/boxes over lines, not giant page-tall photographs
        if bh > max_photo_height and (bw * bh) > (h * w * 0.22):
            continue
        comp_roi = labels[y : y + bh, x : x + bw] == lbl
        text_roi = dark_text[y : y + bh, x : x + bw]
        text_overlap = int(np.count_nonzero(comp_roi & text_roi))
        # Must enclose real dark text characters inside the highlighted strip
        if text_overlap >= max(15, int(area * 0.012)):
            valid_mask[y : y + bh, x : x + bw][comp_roi] = 255

    if np.any(valid_mask):
        dil = max(5, int(round(8 * scale)) | 1)
        valid_mask = cv2.dilate(valid_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil)))
    return valid_mask


def detect_highlighter_presence(rgb: np.ndarray, dpi: int) -> bool:
    """Return True if translucent colored highlighter strokes over dark text are detected."""
    mask = _build_highlighter_mask(rgb, dpi=dpi)
    return float(np.mean(mask > 0)) >= 0.002


def neutralize_highlighter_tint(rgb: np.ndarray, gray: np.ndarray, dpi: int) -> Tuple[np.ndarray, np.ndarray]:
    """Neutralize colored highlighter dye before binarization while preserving crisp black text."""
    mask = _build_highlighter_mask(rgb, dpi=dpi)
    if not np.any(mask):
        return gray, rgb

    # Subtractive highlighter dye transmits >=1 RGB channel strongly while black ink absorbs all 3!
    max_ch = rgb.max(axis=2).astype(np.float32)

    # Estimate surrounding unhighlighted paper brightness so max_ch blends seamlessly
    unmasked = gray[mask == 0]
    paper_ref = float(np.percentile(unmasked, 88)) if unmasked.size else 242.0
    hi_ref = float(np.percentile(max_ch[mask > 0], 88))
    gain = paper_ref / max(120.0, hi_ref)
    neutral_luma = np.clip(max_ch * gain, 0.0, 255.0)

    feather = max(5, int(round(9 * (dpi / 300.0))) | 1)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (feather, feather), 0)

    clean_gray = np.clip(gray.astype(np.float32) * (1.0 - alpha) + neutral_luma * alpha, 0, 255).astype(np.uint8)
    alpha3 = alpha[:, :, None]
    neutral_rgb = np.repeat(clean_gray[:, :, None], 3, axis=2)
    clean_rgb = np.clip(rgb.astype(np.float32) * (1.0 - alpha3) + neutral_rgb.astype(np.float32) * alpha3, 0, 255).astype(
        np.uint8
    )
    return clean_gray, clean_rgb


# ---------------------------------------------------------------------------
# 7. Conditional Faded Ink / Low-Toner Recovery
# ---------------------------------------------------------------------------


def detect_faded_ink(norm_gray: np.ndarray) -> bool:
    """Detect low-contrast/faded photocopies where primary ink strokes are weak grey."""
    h, w = norm_gray.shape
    roi = norm_gray[int(h * 0.08) : int(h * 0.92), int(w * 0.08) : int(w * 0.92)]
    if roi.size == 0:
        return False

    # Candidate ink strokes noticeably darker than normalized white paper (~250)
    candidates = roi[roi < 224]
    frac = candidates.size / max(1.0, float(roi.size))
    if frac < 0.0025 or frac > 0.35:
        return False

    # On healthy crisp scans, 25th percentile of ink strokes is deep dark (< 85).
    # On faded low-toner copies, even core strokes sit up at > 105..165.
    p20 = float(np.percentile(candidates, 20))
    p50 = float(np.percentile(candidates, 50))
    return p20 >= 102.0 or (p20 >= 88.0 and p50 >= 158.0)


def recover_faded_ink_gray(norm_gray: np.ndarray, photo_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply gentle local CLAHE + targeted stroke recovery without amplifying white paper grain."""
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(16, 16))
    enhanced = clahe.apply(norm_gray)

    # Darken mid-grey faded strokes (< 218) while keeping bright paper (>= 232) pure white
    f = enhanced.astype(np.float32) / 255.0
    curved = np.power(np.clip(f, 0.0, 1.0), 1.38) * 255.0
    # Keep paper clean above 226
    paper_ramp = np.clip((norm_gray.astype(np.float32) - 216.0) / 18.0, 0.0, 1.0)
    recovered = curved * (1.0 - paper_ramp) + norm_gray.astype(np.float32) * paper_ramp

    if photo_mask is not None and np.any(photo_mask):
        pm = (photo_mask > 0).astype(np.float32)
        recovered = recovered * (1.0 - pm) + norm_gray.astype(np.float32) * pm

    return np.clip(recovered, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 8. Conditional Spine Curvature / Baseline Dewarping
# ---------------------------------------------------------------------------


def detect_and_dewarp_spine(
    norm_gray: np.ndarray,
    rgb: Optional[np.ndarray],
    dpi: int,
    apply_dewarp: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
    """Detect curved horizontal text baselines (book-spine droop) and straighten them with a smooth polynomial.

    Measured on a ~150 DPI copy.  Returns the page UNCHANGED (same array) unless the baseline bow exceeds a safe
    threshold, so flat pages are never touched.
    """
    h, w = norm_gray.shape
    f = max(1.0, dpi / 150.0)
    sw, sh = int(round(w / f)), int(round(h / f))
    small = cv2.resize(norm_gray, (sw, sh), interpolation=cv2.INTER_AREA) if f > 1.0 else norm_gray
    ink = (small < 185).astype(np.uint8)
    scale = 0.5

    # Connect characters horizontally into text lines
    kw = max(33, int(round(72 * scale)) | 1)  # bridges loosely justified word gaps (~6 mm at 150 DPI)
    kh = max(3, int(round(3 * scale)) | 1)
    lines_bin = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(lines_bin, connectivity=8)
    min_line_w = int(sw * 0.30)
    max_line_h = max(8, int(sh * 0.045))

    n_slices = 16
    x_edges = np.linspace(int(sw * 0.08), int(sw * 0.92), n_slices + 1, dtype=int)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])

    line_profiles: List[np.ndarray] = []
    for lbl in range(1, num_l):
        bx, by, bw, bh, area = stats[lbl]
        if bw < min_line_w or bh > max_line_h or by < int(sh * 0.06) or (by + bh) > int(sh * 0.94):
            continue

        ys_slice = np.full(n_slices, np.nan, dtype=np.float32)
        valid_s = 0
        for s_idx in range(n_slices):
            sx0, sx1 = x_edges[s_idx], x_edges[s_idx + 1]
            if sx1 <= bx or sx0 >= bx + bw:
                continue
            sub = (labels[by : by + bh, sx0:sx1] == lbl) & (ink[by : by + bh, sx0:sx1] > 0)
            ys_rel, _ = np.where(sub)
            if ys_rel.size >= 4:
                ys_slice[s_idx] = float(by + np.median(ys_rel))
                valid_s += 1

        if valid_s >= 8:
            # Remove linear tilt so pure residual curvature is isolated
            valid_mask = ~np.isnan(ys_slice)
            vx = x_centers[valid_mask]
            vy = ys_slice[valid_mask]
            slope, intercept = np.polyfit(vx, vy, 1)
            residual = ys_slice - (slope * x_centers + intercept)
            line_profiles.append(residual)

    if len(line_profiles) < 5:
        return norm_gray, rgb, False

    stacked = np.vstack(line_profiles)
    valid_counts = np.sum(~np.isnan(stacked), axis=0).astype(np.float64)
    curve = np.zeros(n_slices, dtype=np.float64)
    for s_idx in range(n_slices):
        if valid_counts[s_idx] >= 3:
            curve[s_idx] = float(np.nanmedian(stacked[:, s_idx]))
        else:
            valid_counts[s_idx] = 0.0

    poly = fit_curvature_polynomial(x_centers.astype(np.float64), curve, valid_counts, degree=3)
    if poly is None:
        return norm_gray, rgb, False
    xs_eval = np.linspace(x_centers[0], x_centers[-1], 64)
    shape = poly(xs_eval)
    shape = shape - float(np.median(shape))
    ptp_small = float(shape.max() - shape.min())
    rms_misfit = float(np.sqrt(np.average((poly(x_centers) - curve) ** 2, weights=np.maximum(valid_counts, 1e-6))))

    # Safe threshold: a real bow is both large (>= 0.42% of the page height) and smooth (poly explains it)
    min_curve_px = max(6.5, 0.0042 * h)
    has_curvature = (ptp_small * f >= min_curve_px) and (rms_misfit <= 0.35 * ptp_small)
    if not has_curvature or not apply_dewarp:
        return norm_gray, rgb, has_curvature

    # Vertical shift dy(x) (full-resolution px), constant outside the measured span
    full_x = np.arange(w, dtype=np.float32)
    dy_small = poly(np.clip(full_x / f, x_centers[0], x_centers[-1])) - float(np.median(poly(xs_eval)))
    dy_x = (dy_small * f).astype(np.float32)

    grid_x = np.broadcast_to(full_x[None, :], (h, w)).astype(np.float32)
    base_y = np.arange(h, dtype=np.float32)[:, None]
    # To pull drooped pixels at y + dy(x) back to straight y, sample from y + dy(x)
    grid_y = (base_y + dy_x[None, :]).astype(np.float32)

    dewarped_gray = cv2.remap(
        norm_gray,
        grid_x,
        grid_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    dewarped_rgb = None
    if rgb is not None:
        dewarped_rgb = cv2.remap(
            rgb,
            grid_x,
            grid_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
    return dewarped_gray, dewarped_rgb, True


# ---------------------------------------------------------------------------
# 9. Scanner Finger, Clip & Dark Border Removal
# ---------------------------------------------------------------------------


def _has_paper_reference(gray: np.ndarray) -> bool:
    """True when the page shows white-ish paper (85th percentile of its inner area >= 165).

    A full-bleed photographic cover / plate has none: there is no paper to flatten or to tell a scanner border from.
    """
    h, w = gray.shape
    interior = gray[int(h * 0.15) : int(h * 0.85), int(w * 0.18) : int(w * 0.82)]
    return not interior.size or float(np.percentile(interior, 85)) >= 165.0


def _neutralize_edge_stripes_and_borders(
    gray: np.ndarray,
    rgb: Optional[np.ndarray],
    dpi: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Detect and neutralize dark photocopy stripes, black scanner borders, binder clips & fingers."""
    h, w = gray.shape
    out_gray = gray.copy()
    out_rgb = rgb.copy() if rgb is not None else None
    mask = np.zeros((h, w), dtype=np.uint8)

    scale = dpi / 300.0
    max_x_scan = max(12, int(w * 0.16))
    max_y_scan = max(10, int(h * 0.10))

    interior = gray[int(h * 0.15) : int(h * 0.85), int(w * 0.18) : int(w * 0.82)]
    paper_level = float(np.percentile(interior, 85)) if interior.size else 235.0
    if not _has_paper_reference(gray):
        # No paper-white reference at all: a full-bleed photograph (cover, plate) or a uniformly dark scan.  Its own
        # dark areas would read as 'scanner border' / 'stripe' and be erased, so nothing is peeled off.
        return out_gray, out_rgb
    dark_thresh = min(148.0, paper_level * 0.70)

    mid_y0, mid_y1 = int(h * 0.10), int(h * 0.90)
    mid_x0, mid_x1 = int(w * 0.10), int(w * 0.90)

    # 1. Continuous outer black scanner borders on all 4 sides
    left_cut = 0
    for x in range(max_x_scan):
        col = gray[mid_y0:mid_y1, x]
        if float(np.median(col)) < dark_thresh or float(np.mean(col < dark_thresh)) > 0.55:
            left_cut = x + 1
        elif left_cut > 0 and x <= left_cut + int(4 * scale):
            continue
        else:
            break
    if left_cut > 0:
        mask[:, : min(w, left_cut + int(3 * scale))] = 255

    right_cut = 0
    for dx in range(max_x_scan):
        x = w - 1 - dx
        col = gray[mid_y0:mid_y1, x]
        if float(np.median(col)) < dark_thresh or float(np.mean(col < dark_thresh)) > 0.55:
            right_cut = dx + 1
        elif right_cut > 0 and dx <= right_cut + int(4 * scale):
            continue
        else:
            break
    if right_cut > 0:
        mask[:, max(0, w - right_cut - int(3 * scale)) :] = 255

    top_cut = 0
    for y in range(max_y_scan):
        row = gray[y, mid_x0:mid_x1]
        if float(np.median(row)) < dark_thresh or float(np.mean(row < dark_thresh)) > 0.55:
            top_cut = y + 1
        elif top_cut > 0 and y <= top_cut + int(3 * scale):
            continue
        else:
            break
    if top_cut > 0:
        mask[: min(h, top_cut + int(3 * scale)), :] = 255

    bot_cut = 0
    for dy in range(max_y_scan):
        y = h - 1 - dy
        row = gray[y, mid_x0:mid_x1]
        if float(np.median(row)) < dark_thresh or float(np.mean(row < dark_thresh)) > 0.55:
            bot_cut = dy + 1
        elif bot_cut > 0 and dy <= bot_cut + int(3 * scale):
            continue
        else:
            break
    if bot_cut > 0:
        mask[max(0, h - bot_cut - int(3 * scale)) :, :] = 255

    # 2. Thick detached vertical photocopy/spine stripes inside outer 15% left/right bands
    dark_bin = (gray < dark_thresh).astype(np.uint8)
    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(3 * scale)), max(15, int(25 * scale))))
    vert_stripes = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, vert_k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(vert_stripes, connectivity=8)
    edge_band = int(w * 0.15)

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        in_left = (x + bw) <= edge_band
        in_right = x >= (w - edge_band)
        if not (in_left or in_right) or bh < 0.12 * h:
            continue
        # Strict criteria: boundary-attached, or a continuous tall (>35% page) thick uniform band.
        # Character-sized blobs, hanging numbers and ruled table borders can never qualify.
        ink_rows = (labels[y : y + bh, x : x + bw] == lbl).any(axis=1)
        if stripe_is_physical((int(x), int(y), int(bw), int(bh), int(area)), w, h, dpi, ink_rows):
            if True:
                comp_mask = (labels == lbl).astype(np.uint8) * 255
                dil_k = cv2.getStructuringElement(
                    cv2.MORPH_RECT, (max(5, int(7 * scale)), max(5, int(7 * scale)))
                )
                mask = cv2.bitwise_or(mask, cv2.dilate(comp_mask, dil_k))

    # 3. Thick horizontal edge bars inside top/bottom 8%
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(25 * scale)), max(3, int(3 * scale))))
    horiz_stripes = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, horiz_k)
    num_h, labels_h, stats_h, _ = cv2.connectedComponentsWithStats(horiz_stripes, connectivity=8)
    top_band = int(h * 0.08)
    min_hbar_w = int(w * 0.35)
    for lbl in range(1, num_h):
        x, y, bw, bh, _ = stats_h[lbl]
        in_band = (y + bh) <= top_band or y >= (h - top_band)
        # A printed header/footer rule is typography: erase only bars fused with the image edge or shadow-thick
        fused_with_edge = y <= int(h * 0.025) or (y + bh) >= int(h * 0.975)
        thick_shadow = bh >= max(12, int(25 * scale))
        if in_band and bw >= min_hbar_w and bh >= max(5, int(6 * scale)) and (fused_with_edge or thick_shadow):
            comp_mask = (labels_h == lbl).astype(np.uint8) * 255
            dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(5 * scale)), max(5, int(7 * scale))))
            mask = cv2.bitwise_or(mask, cv2.dilate(comp_mask, dil_k))

    # 4. Solid edge-touching scanner fingers & binder clips (thick solid blobs protruding from outer 2% edge)
    solid_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, int(11 * scale) | 1), max(7, int(11 * scale) | 1)))
    solid_blobs = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, solid_k)
    num_b, labels_b, stats_b, _ = cv2.connectedComponentsWithStats(solid_blobs, connectivity=8)
    min_clip_area = max(250, int(round(800 * (scale ** 2))))
    edge_touch_px = max(4, int(w * 0.015))
    for lbl in range(1, num_b):
        x, y, bw, bh, area = stats_b[lbl]
        if area < min_clip_area:
            continue
        touches_outer = (
            x <= edge_touch_px
            or y <= edge_touch_px
            or (x + bw) >= (w - edge_touch_px)
            or (y + bh) >= (h - edge_touch_px)
        )
        stays_in_margin = (
            (x + bw) <= int(w * 0.16)
            or x >= int(w * 0.84)
            or (y + bh) <= int(h * 0.11)
            or y >= int(h * 0.89)
        )
        fill_density = area / max(1.0, float(bw * bh))
        if touches_outer and stays_in_margin and fill_density >= 0.40:
            comp_mask = (labels_b == lbl).astype(np.uint8) * 255
            dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, int(9 * scale) | 1), max(7, int(9 * scale) | 1)))
            mask = cv2.bitwise_or(mask, cv2.dilate(comp_mask, dil_k))

    if np.any(mask):
        feather_k = max(5, int(7 * scale) | 1)
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (feather_k, feather_k), 0)
        fill_val = min(255.0, max(240.0, paper_level))
        out_gray = np.clip(out_gray.astype(np.float32) * (1.0 - alpha) + fill_val * alpha, 0, 255).astype(np.uint8)
        if out_rgb is not None:
            alpha3 = alpha[:, :, None]
            out_rgb = np.clip(out_rgb.astype(np.float32) * (1.0 - alpha3) + 255.0 * alpha3, 0, 255).astype(np.uint8)

    return out_gray, out_rgb


# ---------------------------------------------------------------------------
# 10. Illumination Normalization & Bleed-Through / Watermark / Stamp / Underline Suppression
# ---------------------------------------------------------------------------


def _normalize_background(gray: np.ndarray, strength: str = "standard") -> np.ndarray:
    """Normalize uneven illumination, dark grey paper, and spine shadows."""
    h, w = gray.shape
    if h < 32 or w < 32:
        return gray.copy()

    ds_w = min(240, w)
    ds_h = max(24, int(round(h * (ds_w / w))))
    small = cv2.resize(gray, (ds_w, ds_h), interpolation=cv2.INTER_AREA)

    if strength == "strong":
        grid_x, grid_y = 16, 22
        blend = 1.0
    elif strength == "mild":
        grid_x, grid_y = 8, 12
        blend = 0.65
    else:
        grid_x, grid_y = 12, 16
        blend = 1.0

    tile_vals = np.zeros((grid_y, grid_x), dtype=np.float32)
    ys = np.linspace(0, ds_h, grid_y + 1, dtype=int)
    xs = np.linspace(0, ds_w, grid_x + 1, dtype=int)
    for gy in range(grid_y):
        for gx in range(grid_x):
            patch = small[ys[gy] : ys[gy + 1], xs[gx] : xs[gx + 1]]
            tile_vals[gy, gx] = float(np.percentile(patch, 92)) if patch.size else 245.0

    med_paper = float(np.median(tile_vals))
    photo_tile_mask = tile_vals < max(95.0, med_paper - 45.0)
    if np.any(photo_tile_mask) and not np.all(photo_tile_mask):
        tile_vals[photo_tile_mask] = float(np.median(tile_vals[~photo_tile_mask]))

    tile_smooth = cv2.GaussianBlur(tile_vals, (3, 3), 0.9)
    illum = np.clip(cv2.resize(tile_smooth, (w, h), interpolation=cv2.INTER_CUBIC), 60.0, 255.0)
    normalized = np.clip((gray.astype(np.float32) / illum) * 255.0, 0.0, 255.0)

    if strength == "strong":
        s4_w, s4_h = max(64, w // 4), max(64, h // 4)
        s4 = cv2.resize(normalized.astype(np.uint8), (s4_w, s4_h), interpolation=cv2.INTER_AREA)
        k = max(15, (min(s4_w, s4_h) // 16) | 1)
        bg2 = cv2.morphologyEx(s4, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        bg2 = cv2.GaussianBlur(bg2.astype(np.float32), (0, 0), sigmaX=k / 2.0)
        bg2_full = np.clip(cv2.resize(bg2, (w, h), interpolation=cv2.INTER_CUBIC), 150.0, 255.0)
        normalized = np.clip((normalized / bg2_full) * 255.0, 0.0, 255.0)

    if blend < 1.0:
        normalized = normalized * blend + gray.astype(np.float32) * (1.0 - blend)

    return np.clip(normalized, 0, 255).astype(np.uint8)


def _is_edge_shading_block(stat: np.ndarray, w: int, h: int) -> bool:
    """True for mid-grey blocks that are gutter/spine shadows or scanner edge shading, not photographs.

    Book-spine shadows on photocopies form tall narrow bands hugging the left/right margin (e.g. a
    75 x 1526 px band at x~6% on every left-hand page), or flat bands hugging the top/bottom edge.
    Real photos/halftones sit inside the text area and are never that elongated against an edge.
    """
    bx, by, bw, bh = (int(v) for v in stat[:4])
    side = int(w * 0.18)
    tb = int(h * 0.12)
    in_side = (bx + bw <= side) or (bx >= w - side)
    in_tb = (by + bh <= tb) or (by >= h - tb)
    tall_narrow = bw <= w * 0.14 and bh >= bw * 3.0
    flat_wide = bh <= h * 0.10 and bw >= bh * 3.0
    return (tall_narrow and in_side) or (flat_wide and in_tb)


def _color_chroma_mask(rgb_small: np.ndarray) -> np.ndarray:
    """Pixels whose colour genuinely differs from the (possibly yellowed) paper tint.

    Aged/yellowed paper carries a smooth, warm (yellow-orange), low-chroma cast. The local paper tint is
    estimated from bright pixels (normalized convolution on Lab a/b) and only accepted as 'paper' when
    it is warm and modest; otherwise neutral grey is used, so blue/red/green covers and saturated
    pastel covers still register as colour.
    """
    lab = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0
    # Paper = pixels close to the LOCAL background brightness (ink excluded), so browned edges count too
    k = max(9, int(round(max(L.shape) / 60.0)) | 1)
    local_bg = cv2.dilate(L, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    paper = (L >= local_bg - 14.0).astype(np.float32)
    sigma = max(4.0, max(L.shape) / 25.0)
    wsum = cv2.GaussianBlur(paper, (0, 0), sigma) + 1e-3
    a_bg = cv2.GaussianBlur(a * paper, (0, 0), sigma) / wsum
    b_bg = cv2.GaussianBlur(b * paper, (0, 0), sigma) / wsum
    tint_chroma = np.sqrt(a_bg * a_bg + b_bg * b_bg)
    # Page-level paper cast: a uniformly coloured cover card is NOT aged paper
    paper_px = paper > 0
    global_chroma = float(np.median(np.sqrt(a[paper_px] ** 2 + b[paper_px] ** 2))) if paper_px.any() else 0.0
    # Warm aged-paper cast: yellow/orange hue (b > 0, a small relative to b). Browned edges may reach
    # chroma ~48 locally, provided the page as a whole is only modestly tinted.
    warm = (b_bg > 2.0) & (a_bg <= b_bg * 0.6 + 3.0) & (tint_chroma <= 48.0) & (global_chroma <= 32.0)
    a_ref = np.where(warm, a_bg, 0.0)
    b_ref = np.where(warm, b_bg, 0.0)
    dist = np.sqrt((a - a_ref) ** 2 + (b - b_ref) ** 2)
    # Against a warm paper tint require a clear colour difference; against neutral, pastels still count
    min_dist = np.where(warm, 20.0, 14.0)
    return ((dist >= min_dist) & (L > 35.0) & (L < 250.0)).astype(np.uint8)


def _photo_content_bbox(norm_gray: np.ndarray, dpi: int) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box of everything that is not paper on a photographic page (full-bleed covers, plates).

    The ink-based content box works on the background-normalised page, which flattens a broad dark or mid-gray
    photograph into 'background' - a full-bleed cover then measured only part of itself and was cropped.  Here
    every non-paper pixel counts (speckle removed by an opening, the outer 0.4 % frame ignored).
    """
    h, w = norm_gray.shape
    non_paper = (norm_gray < 232).astype(np.uint8)
    k = max(3, int(round(7 * dpi / 300.0)) | 1)
    non_paper = cv2.morphologyEx(non_paper, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    frame = max(2, int(round(min(h, w) * 0.004)))
    non_paper[:frame, :] = 0
    non_paper[-frame:, :] = 0
    non_paper[:, :frame] = 0
    non_paper[:, -frame:] = 0
    ys, xs = np.where(non_paper > 0)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _compute_photo_region_mask(norm_gray: np.ndarray, dpi: int) -> np.ndarray:
    """Build binary mask (255 = contiguous photo/halftone block) so text filters skip photos."""
    h, w = norm_gray.shape
    scale = dpi / 300.0
    ds = max(1.0, 2.0 * scale)
    sw, sh = max(64, int(w / ds)), max(64, int(h / ds))
    g_small = cv2.resize(norm_gray, (sw, sh), interpolation=cv2.INTER_AREA)

    mid = ((g_small >= 45) & (g_small <= 212)).astype(np.uint8)
    mid_blocks = cv2.morphologyEx(mid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mid_blocks = cv2.morphologyEx(mid_blocks, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))

    out_small = np.zeros_like(mid_blocks)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mid_blocks, connectivity=8)
    min_block = max(250, int(g_small.size * 0.008))
    for lbl in range(1, num_l):
        if stats[lbl, cv2.CC_STAT_AREA] < min_block:
            continue
        if _is_edge_shading_block(stats[lbl], sw, sh):
            continue
        out_small[labels == lbl] = 255

    if not np.any(out_small):
        return np.zeros((h, w), dtype=np.uint8)
    out_small = cv2.dilate(out_small, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    return cv2.resize(out_small, (w, h), interpolation=cv2.INTER_NEAREST)


def detect_bleed_or_watermarks(norm_gray: np.ndarray, dpi: int) -> bool:
    """Detect faint back-side bleed-through, light archive watermarks, or faint ghosting."""
    h, w = norm_gray.shape
    photo_mask = _compute_photo_region_mask(norm_gray, dpi=dpi)
    my, mx = int(h * 0.07), int(w * 0.07)
    roi = norm_gray[my : h - my, mx : w - mx]
    p_roi = photo_mask[my : h - my, mx : w - mx]
    text_zone = roi[p_roi == 0]
    if text_zone.size == 0:
        return False

    dark_ink_frac = float(np.mean(text_zone < 145))
    faint_ghost_frac = float(np.mean((text_zone >= 178) & (text_zone <= 232)))
    return dark_ink_frac >= 0.002 and faint_ghost_frac >= 0.022


def suppress_bleed_watermarks_underlines(
    norm_gray: np.ndarray,
    rgb: Optional[np.ndarray],
    dpi: int,
) -> np.ndarray:
    """Suppress faint bleed-through, light watermarks, colored ink stamps & faint pencil underlines.

    Preserves dark primary print strokes (< 162), thin diagram lines, and all diacritics.
    """
    photo_mask = _compute_photo_region_mask(norm_gray, dpi=dpi)
    out = norm_gray.astype(np.float32)

    # 1. Neutralize faint translucent colored rubber stamps (red/blue library stamps where black text is darker)
    if rgb is not None:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        max_ch = rgb.max(axis=2).astype(np.float32)
        min_ch = rgb.min(axis=2).astype(np.float32)
        # Colored stamp ink without heavy black density
        colored_stamp = (hsv[:, :, 1] >= 55) & (max_ch >= 145) & (min_ch >= 55) & (photo_mask == 0)
        if np.any(colored_stamp):
            out[colored_stamp] = np.maximum(out[colored_stamp], np.minimum(255.0, max_ch[colored_stamp] * 1.12))

    # 2. Suppress faint grey bleed-through & light watermarks (178..255 -> clean white ramp)
    # Primary print strokes and diacritics sit well below 165; smooth knee at 176..218 avoids harsh edges
    knee_lo = 174.0
    knee_hi = 220.0
    t = np.clip((out - knee_lo) / (knee_hi - knee_lo), 0.0, 1.0)
    # Smoothstep lift toward 255
    smooth_t = t * t * (3.0 - 2.0 * t)
    lifted = out * (1.0 - smooth_t) + 255.0 * smooth_t

    # 3. Suppress very faint thin grey pencil underlines (>= 158 brightness, <= 2px thick horizontal)
    scale = dpi / 300.0
    faint_pencil = ((norm_gray >= 158) & (norm_gray < 205) & (photo_mask == 0)).astype(np.uint8)
    if np.any(faint_pencil):
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(17, int(round(35 * scale))), 1))
        thin_h = cv2.morphologyEx(faint_pencil, cv2.MORPH_OPEN, hk)
        # Ensure we never touch thicker dark table borders (check 5px vertical neighborhood for dark < 135 ink)
        dark_core = cv2.dilate((norm_gray < 138).astype(np.uint8), np.ones((3, 3), np.uint8))
        pencil_only = (thin_h > 0) & (dark_core == 0)
        lifted[pencil_only] = 255.0

    if np.any(photo_mask):
        pm = (photo_mask > 0).astype(np.float32)
        lifted = lifted * (1.0 - pm) + out * pm

    return np.clip(lifted, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 11 & 12. Skew, Diacritic-Safe Despeckle, Photo Classification & Binarization
# ---------------------------------------------------------------------------


def _estimate_skew_angle(gray: np.ndarray, max_angle: float) -> float:
    """Skew in degrees (rotation to apply), ~0.05 degree resolution: text projection + rule verification."""
    return estimate_skew_precise(gray, max_angle)


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate grayscale or RGB image cleanly with white border fill."""
    if abs(angle_deg) < 0.03:
        return img
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    border_val = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def _dot_run_labels(
    stats: np.ndarray,
    centroids: np.ndarray,
    candidate_labels: np.ndarray,
    scale: float,
) -> set[int]:
    """Find small dot components forming collinear horizontal runs of 3+ (ellipses '...', TOC leaders).

    Protects '...', '...... (1984b)' and '.......... 12' leader dots that sit far from any glyph.
    """
    if candidate_labels.size < 3:
        return set()
    max_dot_dim = max(4, int(round(11 * scale)))
    bw = stats[candidate_labels, cv2.CC_STAT_WIDTH]
    bh = stats[candidate_labels, cv2.CC_STAT_HEIGHT]
    dot_like = (bw <= max_dot_dim) & (bh <= max_dot_dim) & (bw <= bh * 2.6 + 1) & (bh <= bw * 2.6 + 1)
    dots = candidate_labels[dot_like]
    if dots.size < 3:
        return set()

    cys = centroids[dots, 1]
    cxs = centroids[dots, 0]
    order = np.argsort(cys, kind="stable")
    y_tol = max(1.5, 3.0 * scale)
    max_gap = max(6.0, 42.0 * scale)
    min_gap = max(1.5, 2.0 * scale)

    protected: set[int] = set()
    # Sweep dots in y order into baseline rows, then scan each row left-to-right for regular runs
    row: List[int] = []
    row_y = None

    def _flush(row_idx: List[int]) -> None:
        if len(row_idx) < 3:
            return
        row_sorted = sorted(row_idx, key=lambda k: cxs[k])
        run = [row_sorted[0]]
        for k in row_sorted[1:]:
            gap = cxs[k] - cxs[run[-1]]
            if min_gap <= gap <= max_gap:
                run.append(k)
            else:
                if len(run) >= 3:
                    protected.update(int(dots[r]) for r in run)
                run = [k]
        if len(run) >= 3:
            protected.update(int(dots[r]) for r in run)

    row_sum = 0.0
    for k in order:
        if row_y is None or abs(cys[k] - row_y) <= y_tol:
            row.append(int(k))
            row_sum += float(cys[k])
        else:
            _flush(row)
            row = [int(k)]
            row_sum = float(cys[k])
        row_y = row_sum / len(row)
    _flush(row)
    return protected


def _footnote_marker_labels(stats: np.ndarray, candidate_labels: np.ndarray, scale: float) -> set[int]:
    """Identify small star-shaped footnote markers ('*', '**') that compact dust specks never resemble."""
    if candidate_labels.size == 0:
        return set()
    bw = stats[candidate_labels, cv2.CC_STAT_WIDTH].astype(np.float64)
    bh = stats[candidate_labels, cv2.CC_STAT_HEIGHT].astype(np.float64)
    area = stats[candidate_labels, cv2.CC_STAT_AREA].astype(np.float64)
    min_dim = max(4.0, 5.0 * scale)
    max_dim = max(8.0, 26.0 * scale)
    fill = area / np.maximum(1.0, bw * bh)
    star = (
        (bw >= min_dim) & (bh >= min_dim) & (bw <= max_dim) & (bh <= max_dim)
        & (bw <= bh * 1.7) & (bh <= bw * 1.7)
        & (fill >= 0.22) & (fill <= 0.62)
    )
    return set(int(l) for l in candidate_labels[star])


BILEVEL_SOURCE_THRESHOLD = 140


def is_bilevel_scan_page(page: pymupdf.Page) -> bool:
    """True when the page is one full-page 1-bit scan image (no grey levels to restore)."""
    try:
        infos = page.get_image_info()
    except Exception:
        return False
    area = max(1.0, float(page.rect.width * page.rect.height))
    for info in infos:
        x0, y0, x1, y1 = info.get("bbox", (0, 0, 0, 0))
        if info.get("bpc") == 1 and (x1 - x0) * (y1 - y0) >= 0.85 * area:
            return True
    return False


def _smooth_bilevel_source(gray: np.ndarray, dpi: int) -> np.ndarray:
    """Anti-alias an upsampled 1-bit scan so a mid-point threshold rebuilds smooth, unbroken strokes."""
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=max(0.8, 1.4 * dpi / 400.0))


def _stem_dot_labels(stats: np.ndarray, labels: np.ndarray, candidates: np.ndarray, scale: float) -> set[int]:
    """Small dots sitting just above a vertical stem (the dot of 'İ' / 'i'): never specks.

    Each candidate only inspects a small window below itself, so the cost is linear in candidates.
    """
    keep: set[int] = set()
    h, w = labels.shape
    reach = max(2, int(round(7 * scale)))
    pad = max(1, int(round(3 * scale)))
    min_stem_h = max(8, int(round(14 * scale)))
    max_dot = max(4, int(round(12 * scale)))
    for lbl in candidates:
        x, y, bw, bh, _ = stats[lbl]
        if bw > max_dot or bh > max_dot:
            continue
        window = labels[y + bh : min(h, y + bh + reach), max(0, x - pad) : min(w, x + bw + pad)]
        if window.size == 0:
            continue
        for other in np.unique(window):
            if other == 0 or other == lbl:
                continue
            ox, _oy, ow, oh, _ = stats[other]
            centered = abs((ox + ow / 2.0) - (x + bw / 2.0)) <= max(ow, bw)
            if oh >= min_stem_h and oh >= ow * 1.6 and centered:
                keep.add(int(lbl))
                break
    return keep


def _column_edge(values: np.ndarray, tol: float, min_support: int, side: str) -> Optional[float]:
    """Outermost x position shared by at least `min_support` text lines (the justified column edge)."""
    ordered = np.sort(values)
    if side == "right":
        ordered = ordered[::-1]
    sign = 1.0 if side == "left" else -1.0
    keys = ordered * sign  # ascending in both cases
    for i, key in enumerate(keys):
        j = int(np.searchsorted(keys, key + tol, side="right"))
        if j - i >= min_support:
            return float(ordered[i])
    return None


def _clean_page_gutters(gray: np.ndarray, dpi: int, threshold: int) -> np.ndarray:
    """Erase gutter tracks, staple ticks, margin pen marks and specks outside THIS page's text column.

    The column edges are measured per page from justified text lines (with residual skew fitted out).
    Anything lying wholly outside them is removed, except rows of real text (4+ letters; 2+ in the
    header/footer bands) and footnote numbers / '*' markers beneath the footnote separator rule.
    Pages without a clear justified column (covers, tables, ragged text) are left untouched.
    """
    h, w = gray.shape
    scale = dpi / 300.0
    ink = (gray < min(215, threshold + 12)).astype(np.uint8)
    n_lbl, labels, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_lbl < 50:
        return gray
    bx, by = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    bw, bh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]

    sized = (area >= max(8, int(18 * scale * scale))) & (bh <= h * 0.05) & (bw <= w * 0.1)
    sized[0] = False
    if int(sized.sum()) < 40:
        return gray
    # x-height from glyph-sized marks only, so heavy speckle cannot drag the estimate down
    core = sized & (bh >= 11 * scale)
    if int(core.sum()) < 40:
        return gray
    xh = float(np.median(bh[core]))
    letter = sized & (bh >= xh * 0.6) & (bh <= xh * 2.2) & (bw <= xh * 3.0) & (bw >= xh * 0.12)

    # Text lines from letter-sized glyphs only
    letter_mask = letter[labels].astype(np.uint8)
    kx = max(3, int(round(xh * 1.8)) | 1)
    rows = cv2.dilate(letter_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    n_rows, _, row_stats, row_cents = cv2.connectedComponentsWithStats(rows, connectivity=8)
    wide = [i for i in range(1, n_rows) if row_stats[i, cv2.CC_STAT_WIDTH] >= w * 0.30]
    if len(wide) < 8:
        return gray
    half = kx // 2
    ys = np.array([row_cents[i][1] for i in wide])
    x0s = np.array([row_stats[i, cv2.CC_STAT_LEFT] + half for i in wide], dtype=np.float64)
    x1s = np.array(
        [row_stats[i, cv2.CC_STAT_LEFT] + row_stats[i, cv2.CC_STAT_WIDTH] - half for i in wide], dtype=np.float64
    )

    # Residual skew: slope of the left edges around their median
    slope = 0.0
    inliers = np.abs(x0s - np.median(x0s)) <= xh * 1.5
    if int(inliers.sum()) >= 6 and np.ptp(ys[inliers]) > h * 0.2:
        fit = float(np.polyfit(ys[inliers], x0s[inliers], 1)[0])
        if abs(fit) <= 0.03:
            slope = fit
    flat0 = x0s - slope * ys
    flat1 = x1s - slope * ys
    left = _column_edge(flat0, xh * 0.7, max(4, int(len(wide) * 0.2)), "left")
    right = _column_edge(flat1, xh * 0.7, max(4, int(len(wide) * 0.25)), "right")
    if left is None and right is None:
        return gray

    lbl_flat = cents[:, 1] * slope
    x_start = bx - lbl_flat
    x_end = bx + bw - lbl_flat
    centre = cents[:, 0] - lbl_flat
    tol = max(2.0, xh * 0.15)
    tall = bh > xh * 2.5
    outside = np.zeros(n_lbl, dtype=bool)
    if left is not None:
        outside |= (x_end <= left - tol) | (tall & (centre < left - tol))
    if right is not None:
        outside |= (x_start >= right + tol) | (tall & (centre > right + tol))
    outside &= bw < w * 0.25
    outside[0] = False
    if not outside.any():
        return gray

    # Typography guard: a glyph standing on an active text baseline inside the page "hull" (the column plus its
    # hanging-indent gutter on the left and a hyphen/italic overhang on the right) is printed text, never
    # noise: hanging note numbers 1.-999., TOC chapter numbers, list markers, flush-left first letters.
    # Only strokes OUTSIDE the hull (pen ticks / chevrons right of a justified edge, specks) stay removable.
    tmap = build_typography_map(stats, cents, h, w, dpi)
    if tmap.has_text:
        gh = tmap.glyph_h
        seeds = tmap.aligned.copy()
        if left is not None:
            seeds |= hanging_column_labels(tmap, stats, left, cents=cents)
        prot = protect_neighbours(seeds, labels, stats, gh)  # a hanging '2.' keeps its period too
        hull_ok = np.ones(n_lbl, dtype=bool)
        if left is not None:
            hull_ok &= x_start >= left - max(12.0 * gh, 0.10 * w)
        if right is not None:
            hull_ok &= x_start <= right + 0.6 * gh
        outside &= ~(prot & hull_ok)
        if not outside.any():
            return gray

    # Keep genuine rows of text that fall outside the column (page numbers, short captions)
    out_letters = outside & letter
    if out_letters.any():
        # Sanity check: words in the page body outside the "column" mean it is not a single text column
        # (cover with an author column, table, sidebar). Leave such pages completely untouched.
        body_band = (cents[:, 1] > h * 0.14) & (cents[:, 1] < h * 0.88)
        probe = (out_letters & body_band)[labels].astype(np.uint8)
        probe = cv2.dilate(probe, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(xh * 0.9) | 1), 1)))
        n_p, p_labels = cv2.connectedComponents(probe, connectivity=8)
        p_ids = np.where(out_letters & body_band)[0]
        if p_ids.size:
            px = np.clip(cents[p_ids, 0].astype(int), 0, w - 1)
            py = np.clip(cents[p_ids, 1].astype(int), 0, h - 1)
            in_words = int((np.bincount(p_labels[py, px], minlength=n_p)[p_labels[py, px]] >= 3).sum())
            if in_words > max(8, 0.01 * int(letter.sum())):
                return gray

        mask = out_letters[labels].astype(np.uint8)
        grouped = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(xh * 0.9) | 1), 1)))
        n_g, g_labels, g_stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        ids = np.where(out_letters)[0]
        gx = np.clip(cents[ids, 0].astype(int), 0, w - 1)
        gy = np.clip(cents[ids, 1].astype(int), 0, h - 1)
        group_of = g_labels[gy, gx]
        counts = np.bincount(group_of, minlength=n_g)
        g_top = g_stats[:, cv2.CC_STAT_TOP]
        g_h = g_stats[:, cv2.CC_STAT_HEIGHT]
        g_w = g_stats[:, cv2.CC_STAT_WIDTH]
        in_band = (g_top + g_h <= h * 0.14) | (g_top >= h * 0.90)
        need = np.where(in_band, 2, 4)
        is_text = (counts >= need) & (g_h <= xh * 2.4) & (g_w >= g_h)
        is_text[0] = False
        outside[ids[is_text[group_of]]] = False

    # Footnote numbers / '*' markers hanging at the left edge below the separator rule
    if left is not None:
        rules = np.where(
            (bw >= w * 0.07) & (bh <= max(4, int(10 * scale))) & (by >= h * 0.4) & (by <= h * 0.96)
            & (x_start <= left + w * 0.08) & (x_start >= left - w * 0.05)
        )[0]
        rules = rules[rules > 0]
        if rules.size:
            rule_y = int(by[rules].min())
            marker = (
                outside & (by > rule_y) & (x_start >= left - xh * 3.5)
                & (bh >= xh * 0.3) & (bw >= xh * 0.15) & (bh <= xh * 2.0) & (bw <= xh * 1.5)
            )
            reach = int(xh * 2.5)
            for lbl in np.where(marker)[0]:
                x, y, cw_, ch_ = bx[lbl], by[lbl], bw[lbl], bh[lbl]
                window = labels[y : y + int(max(ch_, xh)), x + cw_ : x + cw_ + reach]
                if window.size and np.any(letter[window] | (marker[window] & (window != lbl))):
                    outside[lbl] = False

    if not outside.any():
        return gray
    erase = outside[labels].astype(np.uint8)
    # Also clear the soft grey fringe around erased marks without touching kept ink
    erase = cv2.dilate(erase, np.ones((3, 3), np.uint8)) > 0
    erase &= ~((ink > 0) & ~outside[labels])
    out = gray.copy()
    out[erase] = 255
    return out


def _has_text_rows(ink: np.ndarray, dpi: int) -> bool:
    """True when a page holds at least one real row of letters or a sizeable figure.

    Spine shadows (speckled vertical bands, wherever they fall) and thin fold / crease lines never
    qualify: shadows form no horizontal rows and creases are only a few pixels high.
    """
    h, w = ink.shape
    scale = dpi / 300.0
    n_lbl, labels, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_lbl <= 1:
        return False
    bw, bh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    figure = (bw >= w * 0.15) & (bh >= h * 0.05)
    figure[0] = False
    if figure.any():
        return True
    glyph = (
        (bh >= 11 * scale) & (bh <= h * 0.08) & (bw >= 4 * scale) & (bw <= w * 0.2)
        & (area >= 45 * scale * scale) & (bh <= bw * 7)
    )
    glyph[0] = False
    ids = np.where(glyph)[0]
    if ids.size < 4:
        return False
    xh = float(np.median(bh[ids]))
    mask = glyph[labels].astype(np.uint8)
    rows = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(xh * 1.2) | 1), 1)))
    n_rows, r_labels, r_stats, _ = cv2.connectedComponentsWithStats(rows, connectivity=8)
    gx = np.clip(cents[ids, 0].astype(int), 0, w - 1)
    gy = np.clip(cents[ids, 1].astype(int), 0, h - 1)
    counts = np.bincount(r_labels[gy, gx], minlength=n_rows)
    good = (counts >= 4) & (r_stats[:, cv2.CC_STAT_WIDTH] >= r_stats[:, cv2.CC_STAT_HEIGHT] * 2.5)
    good[0] = False
    return bool(good.any())


def _gentle_despeckle(gray: np.ndarray, dpi: int, threshold: int) -> np.ndarray:
    """Remove isolated photocopy dust specks WITHOUT erasing diacritics, decimal points,
    horizontal dot runs ('...', TOC leader dots) or footnote markers ('*', '**')."""
    scale = dpi / 300.0
    ink = (gray < min(210, threshold + 15)).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if num_labels <= 1:
        return gray

    small_labels = np.where(
        (stats[:, cv2.CC_STAT_WIDTH] <= max(4, int(round(11 * scale))))
        & (stats[:, cv2.CC_STAT_HEIGHT] <= max(4, int(round(11 * scale))))
    )[0]
    small_labels = small_labels[small_labels > 0]
    keep_labels = _dot_run_labels(stats, centroids, small_labels, scale)

    max_speck_area = max(3, int(round(11 * (scale ** 2))))
    max_speck_dim = max(3, int(round(6 * scale)))
    min_glyph_area = max(6, int(round(15 * (scale ** 2))))

    # Vectorized component classification (per-label full-image masks are quadratic on shaded pages)
    c_w, c_h, c_area = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_AREA]
    is_glyph_lbl = (c_area >= min_glyph_area) | (c_w > max_speck_dim) | (c_h > max_speck_dim)
    is_glyph_lbl[0] = False
    is_speck_lbl = ~is_glyph_lbl & (c_area <= max_speck_area)
    is_speck_lbl[0] = False
    candidate_specks = [int(i) for i in np.where(is_speck_lbl)[0]]
    if not candidate_specks:
        return gray
    glyph_mask = (is_glyph_lbl[labels].astype(np.uint8)) * 255
    keep_labels |= _stem_dot_labels(stats, labels, np.where(is_speck_lbl)[0], scale)

    # Distance gate: dust is removed ONLY in open whitespace, further than 1.5 glyph heights from any real
    # glyph.  Diacritics, dots, commas, decimal points and cedillas always sit well inside that radius, so
    # they can never be mistaken for dust, whatever the language or typeface.
    gh = glyph_height(stats, gray.shape[0], gray.shape[1], dpi) or (20.0 * scale)
    dist = open_whitespace_distance(glyph_mask)
    ink_px = ink > 0
    near_px = ink_px & (dist <= 1.5 * gh)
    near_count = np.bincount(labels[near_px], minlength=num_labels)
    removable = is_speck_lbl & (near_count == 0)
    removable[0] = False
    for lbl in keep_labels:
        removable[lbl] = False
    if not removable.any():
        return gray
    out = gray.copy()
    out[removable[labels]] = 255
    return out


def _detect_photo_or_color(
    cleaned_gray: np.ndarray,
    rgb: Optional[np.ndarray],
    dpi: int,
) -> str:
    """Detect whether a page contains photographs, halftones, or color figures ('text'|'photo_gray'|'photo_color')."""
    h, w = cleaned_gray.shape
    my, mx = int(h * 0.05), int(w * 0.05)
    g_roi = cleaned_gray[my : h - my, mx : w - mx]
    if g_roi.size == 0:
        return "text"

    if rgb is not None:
        c_roi = rgb[my : h - my, mx : w - mx]
        small_c = cv2.resize(c_roi, (max(64, c_roi.shape[1] // 2), max(64, c_roi.shape[0] // 2)))
        hsv = cv2.cvtColor(small_c, cv2.COLOR_RGB2HSV)
        sat_mask = ((hsv[:, :, 1] > 42) & (hsv[:, :, 2] > 35) & (hsv[:, :, 2] < 245)).astype(np.uint8)
        # Saturation alone misfires on yellowed/aged paper: also require chroma distinct from paper tint
        sat_mask &= _color_chroma_mask(small_c)
        sat_clean = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        if float(sat_clean.mean()) >= 0.015:
            return "photo_color"

    photo_mask = _compute_photo_region_mask(cleaned_gray, dpi=dpi)
    if float(np.mean(photo_mask[my : h - my, mx : w - mx] > 0)) >= 0.014:
        return "photo_gray"

    return "text"


def _gentle_unsharp(cleaned_gray: np.ndarray, dpi: int) -> np.ndarray:
    """Very mild unsharp mask tuned for vintage offset print (no ringing haloes around glyphs)."""
    sigma = max(0.8, 1.0 * (dpi / 300.0))
    blurred = cv2.GaussianBlur(cleaned_gray, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(cleaned_gray, 1.15, blurred, -0.15, 0)


def _drop_faint_halo_components(bilevel: np.ndarray, sharp: np.ndarray, threshold: int, scale: float) -> np.ndarray:
    """Erase (in place) tiny isolated ink components that are only barely dark, so ink haloes never become false
    diacritics ('uygulamasıyla' -> 'üygulamasıyla').  Returns the boolean mask of erased pixels."""
    erased = np.zeros(bilevel.shape, dtype=bool)
    ink = (bilevel == 0).astype(np.uint8)
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_lbl > 1:
        small_area = max(6, int(round(30 * scale * scale)))
        sums = np.bincount(labels.ravel(), weights=sharp.ravel().astype(np.float64), minlength=n_lbl)
        areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
        means = sums / np.maximum(areas, 1.0)
        faint_small = (areas <= small_area) & (means > (threshold - 30))
        faint_small[0] = False
        if np.any(faint_small):
            # Never drop collinear dot runs ('...', leader dots) or '*' footnote markers as haloes
            small_lbls = np.where(areas <= max(small_area, int(round(60 * scale * scale))))[0]
            small_lbls = small_lbls[small_lbls > 0]
            for keep in (
                _dot_run_labels(stats, centroids, small_lbls, scale)
                | _footnote_marker_labels(stats, small_lbls, scale)
                | _stem_dot_labels(stats, labels, small_lbls, scale)
            ):
                faint_small[keep] = False
            # Periods / commas / decimal points rest on a text baseline beside a glyph: real punctuation
            tmap = build_typography_map(stats, centroids, bilevel.shape[0], bilevel.shape[1], int(round(scale * 300)))
            faint_small &= ~baseline_marks(tmap, stats, centroids)
        if np.any(faint_small):
            erased = faint_small[labels]
            bilevel[erased] = 255

    return erased


def _binarize_clean(sharp: np.ndarray, threshold: int, dpi: int) -> np.ndarray:
    """Gentle 1-bit binarization for 1980s-1990s offset scans.

    - Thin vertical strokes (l, i) are kept continuous: faint stroke pixels are re-added only when
      they touch an existing dark core (so 'semtlerinde' never fractures into 'semtierinde').
    - Faint halo blobs that are barely below threshold and NOT attached to a glyph are removed,
      so ink haloes never become false diacritics ('uygulamasıyla' -> 'üygulamasıyla').
    """
    scale = dpi / 300.0
    bilevel = np.where(sharp < threshold, 0, 255).astype(np.uint8)

    # Stroke continuity: add faint thin-line pixels only when connected to a dark core
    local_k = max(9, int(round(15 * scale)) | 1)
    local_bg = cv2.GaussianBlur(sharp, (local_k, local_k), 0)
    fine_drop = (local_bg.astype(np.int16) - sharp.astype(np.int16)) >= max(46, int((255 - threshold) * 0.85))
    faint = fine_drop & (sharp < min(222, threshold + 18)) & (bilevel == 255)
    if np.any(faint):
        core = (sharp < max(60, threshold - 60)).astype(np.uint8)
        near_core = cv2.dilate(core, np.ones((3, 3), np.uint8)) > 0
        bilevel[faint & near_core] = 0

    _drop_faint_halo_components(bilevel, sharp, threshold, scale)

    return bilevel


def _apply_unsharp_and_binarize(
    cleaned_gray: np.ndarray,
    threshold: int,
    dpi: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gentle unsharp mask + clean 1-bit binarization (returns sharpened gray and bilevel)."""
    sharp = _gentle_unsharp(cleaned_gray, dpi)
    return sharp, _binarize_clean(sharp, threshold, dpi)


def _mask_outer_margin_noise(
    gray: np.ndarray,
    dpi: int,
    threshold: int,
    edge_guard: bool = False,
    margin_note_safe: bool = False,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """Wipe isolated specks & scanner border artifacts lying OUTSIDE the real content bounding box.

    Runs after deskew/dewarp. Content = glyph-sized components that are not glued to the scan frame
    and not long thin edge stripes, grouped into word/line clusters; a cluster counts as content when it
    holds 2+ glyphs (or one glyph of text height, e.g. a lone page number). Running headers, page numbers,
    footnotes, dot leaders and the header/body gap all lie inside the box and are untouched.

    Returns (cleaned_gray, (x0, y0, x1, y1) kept box or None when nothing reliable was found).
    """
    h, w = gray.shape
    scale = dpi / 300.0
    ink = (gray < min(215, threshold + 12)).astype(np.uint8)
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_lbl <= 1:
        return gray, None

    xs = stats[:, cv2.CC_STAT_LEFT]
    ys = stats[:, cv2.CC_STAT_TOP]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    areas = stats[:, cv2.CC_STAT_AREA]

    # Typography on a text baseline (hanging note numbers, flush-left first letters, page numbers) is never
    # noise, wherever it lies, even outside the content box or touching the scan frame.
    tmap = build_typography_map(stats, centroids, h, w, dpi)
    protected = protect_neighbours(tmap.aligned, labels, stats, tmap.glyph_h)

    frame = max(2, int(round(min(h, w) * (0.004 if edge_guard else 0.010))))
    touches_frame = (xs <= frame) | (ys <= frame) | (xs + bws >= w - frame) | (ys + bhs >= h - frame)

    # Long thin stripes/rules in the outer bands (photocopy edge lines, gutter shadows, scanner borders)
    band_x, band_y = int(w * 0.14), int(h * 0.05)
    long_thin_v = (bhs >= h * 0.12) & (bws <= np.maximum(3, bhs // 25))
    long_thin_h = (bws >= w * 0.12) & (bhs <= np.maximum(3, bws // 25))
    in_side_band = (xs + bws <= band_x) | (xs >= w - band_x)
    in_tb_band = (ys + bhs <= band_y) | (ys >= h - band_y)
    edge_stripe = (long_thin_v & in_side_band) | (long_thin_h & in_tb_band)

    min_glyph_area = max(8, int(round(18 * scale * scale)))
    is_glyph = (areas >= min_glyph_area) & ~touches_frame & ~edge_stripe
    is_glyph[0] = False
    glyph_ids = np.where(is_glyph)[0]
    if glyph_ids.size == 0:
        return gray, None

    text_like = glyph_ids[(bhs[glyph_ids] <= h * 0.08) & (bws[glyph_ids] <= w * 0.25)]
    mg = float(np.median(bhs[text_like])) if text_like.size else 25.0 * scale
    mg = max(6.0 * scale, mg)

    # Group glyphs into word/line clusters
    glyph_mask = np.zeros((h, w), dtype=np.uint8)
    glyph_mask[is_glyph[labels]] = 1
    kx = max(3, int(round(mg * 2.2)) | 1)
    ky = max(3, int(round(mg * 1.4)) | 1)
    clusters = cv2.dilate(glyph_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    n_cl, cl_labels, cl_stats, _ = cv2.connectedComponentsWithStats(clusters, connectivity=8)
    if n_cl <= 1:
        return gray, None

    # Broken gutter-shadow / edge stripes form tall, very narrow clusters hugging the side margins;
    # they are never text and must not widen the content box.
    cl_x = cl_stats[:, cv2.CC_STAT_LEFT]
    cl_w, cl_h = cl_stats[:, cv2.CC_STAT_WIDTH], cl_stats[:, cv2.CC_STAT_HEIGHT]
    side_x = int(w * 0.14)
    narrow_col = (cl_w <= kx + mg * 1.3) & (cl_h >= mg * 3.0)
    in_side = (cl_x + cl_w <= side_x) | (cl_x >= w - side_x)
    # Gutter shading bands: a cluster living entirely in a side band that is far taller than wide.
    # (Disabled under margin_note_safe, where narrow marginal gloss columns are real content.)
    tall_side = (cl_h >= cl_w * 2.0) & (cl_h >= mg * 3.0)
    stripe_cluster = (narrow_col | (tall_side & (not margin_note_safe))) & in_side

    cx = np.clip(centroids[glyph_ids, 0].astype(int), 0, w - 1)
    cy = np.clip(centroids[glyph_ids, 1].astype(int), 0, h - 1)
    # Centroids of rings ('o') may fall in a hole; the dilated cluster always covers them
    gid_cluster = cl_labels[cy, cx]
    counts = np.bincount(gid_cluster, minlength=n_cl)
    # A content cluster must hold at least one glyph of real text height (a lone page number counts);
    # clusters made only of photocopy shading / dust speckle never extend the content box.
    g_h = bhs[glyph_ids].astype(np.float64)
    g_w = bws[glyph_ids].astype(np.float64)
    # Broken stripe segments look like 'l'/'I' individually; a real text cluster always also contains a
    # rounder glyph ('o', 'a', 'n', digits), so require at least one non-sliver text-height glyph.
    fat = g_w >= g_h * 0.28
    # x-height letters are ~0.7x the median glyph height; gutter-shading blobs stay below ~0.6x
    text_glyph = ((g_h >= mg * 0.62) & (areas[glyph_ids] >= min_glyph_area * 2) & fat) | (
        areas[glyph_ids] >= (mg * mg * 4)
    )
    n_text = np.bincount(gid_cluster, weights=text_glyph.astype(np.float64), minlength=n_cl)
    cl_y = cl_stats[:, cv2.CC_STAT_TOP]
    in_hf_band = (cl_y + cl_h <= h * 0.12) | (cl_y >= h * 0.88)
    # Side-band clusters need 2+ real letters (a lone page number is accepted in header/footer bands)
    need = np.where(in_side & ~in_hf_band, 2, 1)
    good_cluster = (n_text >= need) & ~stripe_cluster
    good_cluster[0] = False

    keep = good_cluster[gid_cluster]
    kept_ids = glyph_ids[keep]
    if kept_ids.size == 0:
        return gray, None

    x0 = int(xs[kept_ids].min())
    y0 = int(ys[kept_ids].min())
    x1 = int((xs[kept_ids] + bws[kept_ids]).max())
    y1 = int((ys[kept_ids] + bhs[kept_ids]).max())

    guard_mm = 3.0 if edge_guard else 1.5
    guard = max(int(round(guard_mm / 25.4 * dpi)), int(round(mg * 0.6)))
    gx0, gy0 = max(0, x0 - guard), max(0, y0 - guard)
    gx1, gy1 = min(w, x1 + guard), min(h, y1 + guard)

    out = np.full_like(gray, 255)
    out[gy0:gy1, gx0:gx1] = gray[gy0:gy1, gx0:gx1]
    if protected.any():
        keep_px = cv2.dilate(protected[labels].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        out[keep_px] = gray[keep_px]
    # Inside the box, still drop frame-glued edge stripes (they never carry text)
    frame_junk = (touches_frame & (areas >= min_glyph_area) & ~protected) if not edge_guard else np.zeros_like(touches_frame)
    stripe_ids = np.where(edge_stripe | frame_junk)[0]
    stripe_ids = stripe_ids[stripe_ids > 0]
    if stripe_ids.size:
        drop = np.zeros(n_lbl, dtype=bool)
        drop[stripe_ids] = True
        sub = drop[labels[gy0:gy1, gx0:gx1]]
        out[gy0:gy1, gx0:gx1][sub] = 255
    return out, (gx0, gy0, gx1, gy1)


def _text_line_runs(valid_mask: np.ndarray, scale: float) -> List[Tuple[int, int]]:
    """Vertical extents (y0, y1) of the text lines in a binary page, via the row ink profile."""
    row_ink = valid_mask.sum(axis=1).astype(np.float64)
    nz = row_ink[row_ink > 0]
    if nz.size == 0:
        return []
    on = row_ink >= max(2.0, 0.06 * float(np.median(nz)))
    edges = np.diff(np.concatenate(([0], on.astype(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    runs: List[Tuple[int, int]] = []
    for y0, y1 in zip(starts, ends):
        if runs and y0 - runs[-1][1] <= max(1, int(round(2 * scale))):
            runs[-1] = (runs[-1][0], int(y1))
        else:
            runs.append((int(y0), int(y1)))
    return runs


def _header_and_body_tops(valid_mask: np.ndarray, scale: float) -> Tuple[Optional[int], int]:
    """(header_baseline_row | None, body_top_row) in valid_mask coordinates.

    A running header is a single short line separated from the body by a clearly larger gap than the normal
    line-to-line gap.  Its baseline is the last row carrying at least half of the line's peak ink.
    """
    runs = _text_line_runs(valid_mask, scale)
    if not runs:
        return None, 0
    if len(runs) < 4:
        return None, runs[0][0]
    heights = np.array([b - a for a, b in runs], dtype=np.float64)
    gaps = np.array([runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)], dtype=np.float64)
    med_h = float(np.median(heights))
    med_gap = float(np.median(gaps[1:])) if gaps.size > 1 else 0.0
    is_header = (
        gaps[0] >= max(1.8 * med_gap, 0.9 * med_h)
        and heights[0] <= 1.8 * med_h
        and runs[0][0] <= 0.2 * valid_mask.shape[0]
    )
    if not is_header:
        return None, runs[0][0]
    y0, y1 = runs[0]
    profile = valid_mask[y0:y1].sum(axis=1).astype(np.float64)
    base_rows = np.where(profile >= 0.5 * profile.max())[0]
    return int(y0 + base_rows[-1] + 1), runs[1][0]


def _detect_blank_and_measure_bbox(
    cleaned_gray: np.ndarray,
    threshold: int,
    dpi: int,
    margin_note_safe: bool,
    edge_guard: bool = False,
    graphic: bool = False,
) -> Dict[str, Any]:
    """Detect whether a cleaned page is blank and measure content & text-column bounding boxes.

    edge_guard (Page 1 / cover): measure all the way to 0.4% of the edge so wide cover lines
    such as 'W.Stölting-Richert' are inside the content box and can never be clipped.
    graphic (line art / notation / figures): the content box is the union of ALL faint-or-dark foreground
    up to 0.4% of the edge, and such a page is never blank.
    """
    h, w = cleaned_gray.shape
    scale = dpi / 300.0
    strict_thresh = 215 if graphic else min(threshold, 185)
    ink = (cleaned_gray < strict_thresh).astype(np.uint8)

    border_frac = 0.004 if (edge_guard or graphic) else 0.02
    by = max(2, int(h * border_frac))
    bx = max(2, int(w * border_frac))
    inner = ink[by : h - by, bx : w - bx]

    if inner.size == 0:
        return {
            "is_blank": True,
            "content_bbox": [0, 0, w, h],
            "text_col_width": 0,
            "content_height": 0,
            "is_full_prose": False,
            "page_w": w,
            "page_h": h,
        }

    min_real_area = max(4, int(round(12 * (scale ** 2))))
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(inner, connectivity=8)

    areas_l = stats[:, cv2.CC_STAT_AREA]
    valid_lbl = areas_l >= min_real_area
    valid_lbl[0] = False
    valid_mask = valid_lbl[labels].astype(np.uint8)
    meaningful_components = int(valid_lbl.sum())
    total_real_area = int(areas_l[valid_lbl].sum())

    ink_density = total_real_area / float(inner.size)
    empty = meaningful_components == 0 if graphic else (
        meaningful_components < 6 or ink_density < 0.00045 or not _has_text_rows(inner, dpi)
    )
    if empty:
        return {
            "is_blank": True,
            "content_bbox": [0, 0, w, h],
            "text_col_width": 0,
            "content_height": 0,
            "is_full_prose": False,
            "page_w": w,
            "page_h": h,
        }

    ys, xs = np.where(valid_mask > 0)
    x0 = int(xs.min()) + bx
    x1 = int(xs.max()) + bx + 1
    y0 = int(ys.min()) + by
    y1 = int(ys.max()) + by + 1

    # Glyphs set inside the outer border zone (a caption 1.8 % from the paper edge) were left out of the box above and
    # would be cropped mid-letter.  Glyph-sized marks that touch the zone and sit within reach of the content join it.
    n_all, _, st_all, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    gx, gy = st_all[:, cv2.CC_STAT_LEFT], st_all[:, cv2.CC_STAT_TOP]
    gw, gh_ = st_all[:, cv2.CC_STAT_WIDTH], st_all[:, cv2.CC_STAT_HEIGHT]
    g_area = st_all[:, cv2.CC_STAT_AREA]
    glyph_like = (g_area >= max(min_real_area, int(30 * scale * scale))) & (gh_ >= 8 * scale) & (gh_ <= h * 0.04) & (gw <= w * 0.4)
    glyph_like[0] = False
    in_zone = (gx < bx) | (gy < by) | (gx + gw > w - bx) | (gy + gh_ > h - by)
    edge_pool = np.where(glyph_like & in_zone)[0]
    reach = int(0.035 * max(h, w))
    for _ in range(3):
        if edge_pool.size == 0:
            break
        near = (
            (gx[edge_pool] >= x0 - reach) & (gx[edge_pool] + gw[edge_pool] <= x1 + reach)
            & (gy[edge_pool] >= y0 - reach) & (gy[edge_pool] + gh_[edge_pool] <= y1 + reach)
        )
        if not near.any():
            break
        take = edge_pool[near]
        x0, y0 = int(min(x0, gx[take].min())), int(min(y0, gy[take].min()))
        x1, y1 = int(max(x1, (gx[take] + gw[take]).max())), int(max(y1, (gy[take] + gh_[take]).max()))
        edge_pool = edge_pool[~near]

    if margin_note_safe:
        col_x0, col_x1 = x0, x1
    else:
        col_counts = valid_mask.sum(axis=0)
        line_h_min = max(3, int(round(8 * scale)))
        active_cols = np.where(col_counts >= line_h_min)[0]
        if active_cols.size >= 10:
            col_x0 = int(np.percentile(active_cols, 1.0)) + bx
            col_x1 = int(np.percentile(active_cols, 99.0)) + bx + 1
        else:
            col_x0, col_x1 = x0, x1

    text_col_width = max(1, col_x1 - col_x0)
    content_height = max(1, y1 - y0)

    row_has_ink = (valid_mask.sum(axis=1) >= max(3, int(round(10 * scale)))).astype(np.float32)
    vertical_fill = float(row_has_ink.mean())
    is_full_prose = (
        (content_height >= h * 0.52)
        and (text_col_width >= w * 0.42)
        and (vertical_fill >= 0.18)
    )

    header_base, body_top = _header_and_body_tops(valid_mask, scale)
    return {
        "is_blank": False,
        "content_bbox": [x0, y0, x1, y1],
        "text_col_width": text_col_width,
        "content_height": content_height,
        "is_full_prose": is_full_prose and not graphic,
        "page_w": w,
        "page_h": h,
        "header_base": None if header_base is None else int(header_base + by),
        "body_top": int(body_top + by),
    }


# ---------------------------------------------------------------------------
# Pass-1 & Pass-2 Parallel Page Workers
# ---------------------------------------------------------------------------


def _clean_single_image(
    rgb: np.ndarray,
    source_page_1based: int,
    sub_index: int,
    is_cover: bool,
    force_photo: bool,
    settings_dict: Dict[str, Any],
    work_dir: str,
) -> Dict[str, Any]:
    """Clean a single page image (or split half) applying only enabled conditional filters.

    Prose pages get the full text cleanup; pages the classifier marks as graphic (line art, notation,
    figures) skip every prose-oriented pass and are rendered as gentle grayscale.
    """
    dpi = int(settings_dict["dpi"])
    threshold = int(settings_dict["threshold"])
    quality = str(settings_dict.get("quality_mode", "print_ready"))
    keep_page1_color = bool(settings_dict["keep_page1_color"])

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    work_rgb: Optional[np.ndarray] = rgb

    # 0. Conditional Auto Orientation Fix (90° / 180° / 270°)
    applied_rot_cw = 0
    if settings_dict.get("fix_orientation", False) and not is_cover:
        applied_rot_cw = detect_page_orientation_cw(gray)
        if applied_rot_cw != 0:
            gray = rotate_orthogonal_cw(gray, applied_rot_cw)
            work_rgb = rotate_orthogonal_cw(work_rgb, applied_rot_cw) if work_rgb is not None else None

    # 1. Conditional Edge-stripe, black border, clip & scanner finger removal
    if settings_dict.get("remove_edge_stripes", False):
        gray, work_rgb = _neutralize_edge_stripes_and_borders(gray, work_rgb, dpi=dpi)

    # 2. Conditional Highlighter Removal (before grayscale binarization; never on color covers)
    if settings_dict.get("remove_highlighter", False) and work_rgb is not None and not (is_cover and keep_page1_color):
        gray, work_rgb = neutralize_highlighter_tint(work_rgb, gray, dpi=dpi)

    # 3. Illumination background normalization. A 1-bit source has no illumination or faint tones to
    #    restore: it is only anti-aliased and re-thresholded (CLAHE / bleed filters would damage strokes).
    bilevel_source = bool(settings_dict.get("_bilevel_source", False))
    if bilevel_source:
        threshold = BILEVEL_SOURCE_THRESHOLD
        norm_gray = _smooth_bilevel_source(gray, dpi)
    elif not _has_paper_reference(gray):
        norm_gray = gray.copy()  # full-bleed photograph: keep its own tonal range, nothing to flat-field
    else:
        norm_gray = _normalize_background(gray, strength=settings_dict["background_norm_strength"])

    # 4. Precise fine deskew (text projection + rule verification, ~0.05 degree), before dewarping
    no_paper = not _has_paper_reference(gray)
    angle = 0.0 if no_paper else _estimate_skew_angle(norm_gray, max_angle=float(settings_dict["deskew_max_angle"]))
    if abs(angle) >= 0.04:  # (a photograph has no text lines to level: rotating it would only add white wedges)
        norm_gray = _rotate_image(norm_gray, angle)
        if work_rgb is not None:
            work_rgb = _rotate_image(work_rgb, angle)

    # 5. Conditional Spine Curvature / Baseline Dewarping (leaves flat pages untouched)
    if settings_dict.get("dewarp_spine_curvature", False) and not is_cover:
        norm_gray, work_rgb, _ = detect_and_dewarp_spine(norm_gray, work_rgb, dpi=dpi, apply_dewarp=True)

    # 6. Classify the page: photo / colour / line-art / notation / table / faint
    detected_kind = _detect_photo_or_color(norm_gray, work_rgb, dpi=dpi)
    if no_paper and detected_kind == "text" and float(gray.std()) > 12.0:
        detected_kind = "photo_gray"  # full-bleed photograph / plate: never text, never blank
    photo_mask = _compute_photo_region_mask(norm_gray, dpi=dpi) if detected_kind != "text" else None
    content = classify_page_content(norm_gray, dpi) if (detected_kind == "text" and not force_photo) else None
    graphic = bool(content and content.graphic)

    # 7. Conditional Bleed-Through, Watermark, Stamp & Pencil-Underline Suppression
    if (
        settings_dict.get("suppress_bleed_and_marks", False)
        and not bilevel_source
        and not graphic
        and not (is_cover and keep_page1_color)
    ):
        norm_gray = suppress_bleed_watermarks_underlines(norm_gray, work_rgb, dpi=dpi)

    # 8. Conditional Faded Ink / Low-Toner Recovery
    if (
        settings_dict.get("recover_faded_ink", False)
        and not bilevel_source
        and not graphic
        and not (is_cover and keep_page1_color)
    ):
        norm_gray = recover_faded_ink_gray(norm_gray, photo_mask=photo_mask)

    # 9. Conditional Diacritic-Safe Distance-Gated Despeckle (open whitespace only)
    if settings_dict.get("gentle_despeckle", False) and detected_kind == "text" and not force_photo and not graphic:
        norm_gray = _gentle_despeckle(norm_gray, dpi=dpi, threshold=threshold)

    # Page 1 / cover edge guard: wide cover lines ('W.Stölting-Richert') must never be clipped
    first_active = int(settings_dict.get("_first_active_page", 1) or 1)
    edge_guard = bool(is_cover or (source_page_1based == first_active and sub_index == 0))

    # 9b. Outer-margin noise mask (after deskew/dewarp): wipe specks, clips & border stripes outside content
    full_bleed_photo = detected_kind == "photo_gray" and edge_guard  # a photographic cover keeps every pixel
    if not force_photo and detected_kind != "photo_color" and not graphic and not full_bleed_photo \
            and not (is_cover and keep_page1_color):
        unmasked = norm_gray if detected_kind == "photo_gray" else None
        norm_gray, kept_box = _mask_outer_margin_noise(
            norm_gray,
            dpi=dpi,
            threshold=threshold,
            edge_guard=edge_guard,
            margin_note_safe=bool(settings_dict.get("margin_note_safe", False)),
        )
        if unmasked is not None and photo_mask is not None and photo_mask.any():
            keep_photo = cv2.dilate(photo_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))) > 0
            norm_gray = np.where(keep_photo, unmasked, norm_gray)  # plates are never wiped by the margin mask
        if kept_box is not None and work_rgb is not None:
            gx0, gy0, gx1, gy1 = kept_box
            masked_rgb = np.full_like(work_rgb, 255)
            masked_rgb[gy0:gy1, gx0:gx1] = work_rgb[gy0:gy1, gx0:gx1]
            work_rgb = masked_rgb

    # 9c. Per-page gutter cleanup outside this page's own text column (tracks, ticks, pen marks)
    if (
        detected_kind == "text"
        and not force_photo
        and not is_cover
        and not graphic
        and not settings_dict.get("margin_note_safe", False)
    ):
        norm_gray = _clean_page_gutters(norm_gray, dpi=dpi, threshold=threshold)

    # 10. Measure geometry & blank status (graphics: full-content union box, nothing is ever cropped into)
    geom = _detect_blank_and_measure_bbox(
        norm_gray,
        threshold=threshold,
        dpi=dpi,
        margin_note_safe=bool(settings_dict["margin_note_safe"]),
        edge_guard=edge_guard,
        graphic=graphic,
    )
    if geom["is_blank"] and no_paper and detected_kind != "text":
        h_full, w_full = norm_gray.shape
        geom.update(is_blank=False, content_bbox=[0, 0, w_full, h_full], text_col_width=w_full,
                    content_height=h_full, is_full_prose=False)
    geom["edge_guard"] = edge_guard
    geom["graphic"] = graphic
    geom["music"] = bool(content and content.music)
    geom["table"] = bool(content and content.table)
    geom["faint"] = bool(content and content.faint)

    if geom["is_blank"]:
        return {
            "source_page": source_page_1based,
            "sub_index": sub_index,
            "is_cover": is_cover,
            "force_photo": force_photo,
            "render_kind": "blank",
            "skew_angle": angle,
            "rotated_cw": applied_rot_cw,
            "clean_path": "",
            **geom,
        }

    # 11. Decide final tone encoding.  Print-Ready = smooth 8-bit grayscale everywhere.  Compact 1-bit keeps
    #     only running prose as 1-bit; figures, notation, halftones, faint tables and colour stay grayscale/colour.
    faint_table = bool(content and content.table and content.faint)
    if (is_cover and keep_page1_color) or force_photo:
        render_kind = "color" if detected_kind == "photo_color" or (is_cover and keep_page1_color) else "photo_gray"
    elif detected_kind == "photo_color":
        render_kind = "color"
    elif detected_kind == "photo_gray":
        render_kind = "photo_gray"
    elif graphic or faint_table:
        render_kind = "graphic_gray"
    elif quality == "compact_1bit":
        render_kind = "bilevel"
    else:
        render_kind = "text_gray"

    if render_kind in ("photo_gray", "color"):
        photo_box = _photo_content_bbox(norm_gray, dpi)
        if photo_box is not None:
            bx0, by0, bx1, by1 = geom["content_bbox"]
            geom["content_bbox"] = [min(bx0, photo_box[0]), min(by0, photo_box[1]), max(bx1, photo_box[2]), max(by1, photo_box[3])]
            geom["content_height"] = int(geom["content_bbox"][3] - geom["content_bbox"][1])

    tag = f"p{source_page_1based:05d}_{sub_index}"
    gray_path = ""
    bin_cut = 128
    if render_kind == "color" and work_rgb is not None:
        rgb_float = work_rgb.astype(np.float32)
        p95 = np.percentile(rgb_float, 95, axis=(0, 1))
        scale_c = np.where(p95 > 160, 250.0 / np.maximum(p95, 1.0), 1.0)
        clean_rgb = np.clip(rgb_float * scale_c[None, None, :], 0, 255).astype(np.uint8)
        clean_path = os.path.join(work_dir, f"{tag}_color.png")
        Image.fromarray(clean_rgb, mode="RGB").save(clean_path, format="PNG", compress_level=1)
    elif render_kind == "photo_gray":
        sharp_gray, _ = _apply_unsharp_and_binarize(norm_gray, threshold=threshold, dpi=dpi)
        clean_path = os.path.join(work_dir, f"{tag}_gray.png")
        Image.fromarray(sharp_gray, mode="L").save(clean_path, format="PNG", compress_level=1)
    elif render_kind == "graphic_gray":
        tone = print_tone_curve(norm_gray, s_curve=0.25)  # gentle: no sharpening, hairlines and labels stay open
        clean_path = os.path.join(work_dir, f"{tag}_graphic.png")
        Image.fromarray(tone, mode="L").save(clean_path, format="PNG", compress_level=1)
    elif render_kind == "text_gray":
        tone = print_tone_curve(norm_gray)
        clean_path = os.path.join(work_dir, f"{tag}_text.png")
        Image.fromarray(tone, mode="L").save(clean_path, format="PNG", compress_level=1)
    else:  # bilevel (Compact 1-Bit): decide on stroke-safe ink, keep the anti-aliased tone page for OCR
        if bilevel_source:
            soft = np.where(norm_gray < threshold, 0, 255).astype(np.uint8)
        else:
            soft = compact_soft_ink(norm_gray, dpi)
            hard = np.where(soft < 128, 0, 255).astype(np.uint8)
            erased = _drop_faint_halo_components(hard, norm_gray, threshold, dpi / 300.0)
            if erased.any():
                soft[erased] = 255
        clean_path = os.path.join(work_dir, f"{tag}_ink.png")
        Image.fromarray(soft, mode="L").save(clean_path, format="PNG", compress_level=1)
        gray_path = os.path.join(work_dir, f"{tag}_ocr.png")
        Image.fromarray(print_tone_curve(norm_gray), mode="L").save(gray_path, format="PNG", compress_level=1)
        bin_cut = 140

    return {
        "source_page": source_page_1based,
        "sub_index": sub_index,
        "is_cover": is_cover,
        "force_photo": force_photo,
        "render_kind": render_kind,
        "skew_angle": angle,
        "rotated_cw": applied_rot_cw,
        "clean_path": clean_path,
        "gray_path": gray_path,
        "bin_cut": bin_cut,
        **geom,
    }


# Measured peak of one page worker: ~0.9 GB for a 400 DPI page of ~13 megapixels
_WORKER_BASE_BYTES = 120 * 1024 * 1024
_WORKER_BYTES_PER_PIXEL = 62
# Left for macOS, the app window and whatever else the user has open
_RESERVED_RAM_BYTES = int(3.5 * 1024**3)


def page_worker_limit(max_page_pixels: float, total_ram_bytes: Optional[int] = None) -> int:
    """How many page workers fit in RAM at once. Over-committing makes long books swap and appear hung."""
    if total_ram_bytes is None:
        total_ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    per_worker = _WORKER_BASE_BYTES + max_page_pixels * _WORKER_BYTES_PER_PIXEL
    fits = int(max(0, total_ram_bytes - _RESERVED_RAM_BYTES) // per_worker)
    return max(1, min(os.cpu_count() or 4, 8, fits))


def _max_page_pixels(pdf_path: Path, source_pages: List[int], dpi: int) -> float:
    doc = pymupdf.open(str(pdf_path))
    try:
        areas = [doc[sp - 1].rect.width * doc[sp - 1].rect.height for sp in source_pages]
    finally:
        doc.close()
    return max(areas, default=0.0) * (dpi / 72.0) ** 2


def _clean_source_page_worker(args: Tuple[str, int, Dict[str, Any], str]) -> List[Dict[str, Any]]:
    """Top-level multiprocessing worker: render source page (MRC-safe), split 2-up, clean."""
    pdf_path, source_page_1based, settings_dict, work_dir = args
    dpi = int(settings_dict["dpi"])
    split_2up = bool(settings_dict["split_2up"])
    preserve_cover = bool(settings_dict["preserve_cover"])
    photo_pages = set(int(p) for p in settings_dict.get("photo_pages", []))

    doc = pymupdf.open(pdf_path)
    try:
        page = doc[source_page_1based - 1]
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        rgb = _pixmap_to_rgb(pix)
        del pix
        bilevel_source = is_bilevel_scan_page(page)
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)  # decoded page images must not pile up in long-lived workers

    is_cover = source_page_1based == 1 and preserve_cover
    force_photo = source_page_1based in photo_pages

    # If fix_orientation is enabled and a sideways 2-up spread was rotated 90/270 or 180, orient before 2-up split
    pre_rot_cw = 0
    # Rotated-table awareness: a page whose text runs vertically is oriented even when the global option is
    # off (the geometric hint is cheap; the OSD probe only runs for suspects or when the option is on).
    if not is_cover:
        pre_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if settings_dict.get("fix_orientation", False) or looks_rotated_quarter_turn(pre_gray):
            # Only pre-rotate full spread before splitting if whole page is rotated (180 or sideways portrait->landscape)
            pre_rot_cw = detect_page_orientation_cw(pre_gray)
            if pre_rot_cw != 0:
                rgb = rotate_orthogonal_cw(rgb, pre_rot_cw)

    h, w = rgb.shape[:2]
    if split_2up and not is_cover and (w > h * 1.1):
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gutter_x = _detect_gutter_x(gray_full)
        halves = [rgb[:, :gutter_x].copy(), rgb[:, gutter_x:].copy()]
    else:
        halves = [rgb]
    del rgb

    # Disable double orientation check inside _clean_single_image since we already checked above
    sub_settings = dict(settings_dict)
    sub_settings["_bilevel_source"] = bilevel_source
    sub_settings["fix_orientation"] = False  # orientation was decided above for the whole page

    results: List[Dict[str, Any]] = []
    for sub_idx in range(len(halves)):
        img, halves[sub_idx] = halves[sub_idx], None  # free each half as soon as it is done
        half_rot_cw = 0
        if len(halves) > 1 and not is_cover:
            # One page of a spread can carry a sideways table while its neighbour is upright: the spread as a
            # whole looked fine above, so each half is checked (and turned upright) on its own.
            half_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            if looks_rotated_quarter_turn(half_gray):
                half_rot_cw = detect_page_orientation_cw(half_gray)
                if half_rot_cw != 0:
                    img = rotate_orthogonal_cw(img, half_rot_cw)
            del half_gray
        res = _clean_single_image(
            rgb=img,
            source_page_1based=source_page_1based,
            sub_index=sub_idx,
            is_cover=is_cover and sub_idx == 0,
            force_photo=force_photo,
            settings_dict=sub_settings,
            work_dir=work_dir,
        )
        if pre_rot_cw != 0 or half_rot_cw != 0:
            res["rotated_cw"] = (pre_rot_cw + half_rot_cw) % 360
        results.append(res)
    return results


def _crop_safety_px(meta: Dict[str, Any], dpi: int) -> int:
    """Safety pad around the measured content box (larger on Page 1 / cover edge-guarded pages)."""
    base = max(4, int(round(6 * (dpi / 300.0))))
    if meta.get("edge_guard") or meta.get("is_cover"):
        base = max(base, int(round(2.0 / 25.4 * dpi)))
    return base


def _prose_scale_for_page(meta: Dict[str, Any], median_col_w: float) -> float:
    """2-pass median text-column scale normalization factor for a single page."""
    text_col_w = float(meta.get("text_col_width") or 0.0)
    if meta.get("is_full_prose") and not meta.get("is_cover") and median_col_w > 0 and text_col_w > 0:
        ratio = median_col_w / text_col_w
        if 0.80 <= ratio <= 1.25:
            return ratio
    return 1.0


def _padded_crop_box(meta: Dict[str, Any], dpi: int) -> Tuple[int, int, int, int]:
    page_w, page_h = int(meta["page_w"]), int(meta["page_h"])
    cx0, cy0, cx1, cy1 = (int(v) for v in meta["content_bbox"])
    safety = _crop_safety_px(meta, dpi)
    return (
        max(0, cx0 - safety),
        max(0, cy0 - safety),
        min(page_w, cx1 + safety),
        min(page_h, cy1 + safety),
    )


BOOK_MARGIN_MM = (15.0, 15.0, 15.0, 17.5)  # left, top, right, bottom: print-ready book margins
COMPACT_MARGIN_MM = 6.0
MIN_PORTRAIT_ASPECT = 1.25  # book canvases are never squarer than this (height / width)


def margin_pads_px(settings: Any, dpi: int) -> Tuple[int, int, int, int]:
    """Per-side output margins (left, top, right, bottom) in pixels for the selected margin preset."""
    style = str(getattr(settings, "margin_style", "book"))
    if style == "compact":
        mm = (COMPACT_MARGIN_MM,) * 4
    elif style == "custom":
        mm = (float(settings.padding_mm),) * 4
    else:
        mm = BOOK_MARGIN_MM
    return tuple(int(round(v / 25.4 * dpi)) for v in mm)  # type: ignore[return-value]


def _page_header_offset(meta: Dict[str, Any], dpi: int, median_col_w: float) -> Optional[float]:
    """Scaled distance from the padded crop top to the running-header baseline (None without a header)."""
    hb = meta.get("header_base")
    if hb is None or meta.get("is_cover") or meta.get("graphic") or meta.get("is_blank"):
        return None
    _, cy0, _, _ = _padded_crop_box(meta, dpi)
    return float(hb - cy0) * _prose_scale_for_page(meta, median_col_w)


def _compose_layout(
    meta: Dict[str, Any], doc_stats: Dict[str, Any], dpi: int, normalize_geometry: bool
) -> Dict[str, Any]:
    """Where (and at which scale) a cleaned page lands on the uniform output canvas."""
    out_w, out_h = int(doc_stats["out_w"]), int(doc_stats["out_h"])
    pad_l, pad_t = int(doc_stats["pad_l"]), int(doc_stats["pad_t"])
    pad_r, pad_b = int(doc_stats["pad_r"]), int(doc_stats["pad_b"])
    avail_w = max(16, out_w - pad_l - pad_r)
    avail_h = max(16, out_h - pad_t - pad_b)
    page_w, page_h = int(meta["page_w"]), int(meta["page_h"])

    if not normalize_geometry:
        scale = min(avail_w / max(1, page_w), avail_h / max(1, page_h))
        new_w, new_h = max(1, int(round(page_w * scale))), max(1, int(round(page_h * scale)))
        return {
            "crop": (0, 0, page_w, page_h), "size": (new_w, new_h),
            "pos": (max(0, (out_w - new_w) // 2), max(0, (out_h - new_h) // 2)),
        }

    cx0, cy0, cx1, cy1 = _padded_crop_box(meta, dpi)
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    is_full_prose = bool(meta.get("is_full_prose"))
    scale = _prose_scale_for_page(meta, float(doc_stats["median_col_w"]))
    if meta.get("is_cover") or meta.get("edge_guard"):
        scale = min(scale, 1.0)  # whole content box fits; wide cover lines are never clipped
    scale = min(scale, avail_w / cw, avail_h / ch)  # shrink only to fit, never clip
    new_w = max(1, min(avail_w, int(round(cw * scale))))
    new_h = max(1, min(avail_h, int(round(ch * scale))))

    # Horizontal: full-width / centred content is centred; narrow left-set blocks keep the left margin.
    src_center_off = abs(0.5 * (cx0 + cx1) - 0.5 * page_w) / max(1.0, float(page_w))
    if is_full_prose or new_w >= avail_w * 0.85 or src_center_off <= 0.06 or meta.get("is_cover"):
        px = pad_l + (avail_w - new_w) // 2
    else:
        px = pad_l

    # Vertical: short isolated content that starts low stays centred; text pages sit on the top margin, and
    # pages with a running header lock that header's baseline to the document-wide median row.
    source_top_frac = cy0 / max(1.0, float(page_h))
    centred = bool(meta.get("is_cover")) or (
        (not is_full_prose) and (ch < page_h * 0.50) and (source_top_frac >= 0.25)
    )
    if centred:
        py = pad_t + (avail_h - new_h) // 2
    else:
        py = pad_t
        off = _page_header_offset(meta, dpi, float(doc_stats["median_col_w"]))
        target = doc_stats.get("median_header_off")
        if off is not None and target is not None and abs(off - target) <= 0.03 * out_h:
            py = pad_t + int(round(target - off))
    py = max(0, min(py, out_h - new_h))
    px = max(0, min(px, out_w - new_w))
    return {"crop": (cx0, cy0, cx1, cy1), "size": (new_w, new_h), "pos": (px, py)}


def _paint_on_canvas(arr: np.ndarray, layout: Dict[str, Any], out_w: int, out_h: int) -> np.ndarray:
    cx0, cy0, cx1, cy1 = layout["crop"]
    new_w, new_h = layout["size"]
    px, py = layout["pos"]
    crop = arr[cy0:cy1, cx0:cx1]
    scaled = new_w != crop.shape[1] or new_h != crop.shape[0]
    shrinking = new_w < crop.shape[1]
    if scaled:
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
    canvas = np.full((out_h, out_w) + arr.shape[2:], 255, dtype=np.uint8)
    canvas[py : py + new_h, px : px + new_w] = crop[: out_h - py, : out_w - px]
    return canvas


def _compose_page_worker(
    args: Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str, int]
) -> Dict[str, Any]:
    """Top-level worker: place a cleaned page on the uniform output canvas.

    The page's full content box (+ safety) is cropped, scaled by the median text-column factor (full prose
    pages only), shrunk if needed to fit (never clipped) and placed inside the preset margins.  1-bit
    compact pages are composed from a soft ink image that is thresholded once, after all geometry; a matching
    anti-aliased grayscale page is composed for OCR.
    """
    meta, doc_stats, settings_dict, work_dir, out_idx = args
    out_w, out_h = int(doc_stats["out_w"]), int(doc_stats["out_h"])
    normalize_geometry = bool(settings_dict["normalize_geometry"])
    dpi = int(settings_dict["dpi"])
    render_kind = meta["render_kind"]

    result: Dict[str, Any] = {
        "out_idx": out_idx, "source_page": meta["source_page"], "render_kind": render_kind,
        "final_path": "", "ocr_path": "", "out_w": out_w, "out_h": out_h, "dpi": dpi,
    }
    if render_kind == "blank" or not meta.get("clean_path"):
        result["render_kind"] = "blank"
        return result

    with Image.open(meta["clean_path"]) as pil_img:
        arr = np.array(pil_img.convert("RGB" if render_kind == "color" else "L"), dtype=np.uint8)
    meta_dims = dict(meta)
    meta_dims["page_h"], meta_dims["page_w"] = arr.shape[:2]
    layout = _compose_layout(meta_dims, doc_stats, dpi, normalize_geometry)
    canvas = _paint_on_canvas(arr, layout, out_w, out_h)
    del arr

    if render_kind == "bilevel":
        bin_canvas = np.where(canvas < int(meta.get("bin_cut", 128)), 0, 255).astype(np.uint8)
        final_path = os.path.join(work_dir, f"final_{out_idx:05d}.png")
        Image.fromarray(bin_canvas, mode="L").convert("1", dither=Image.Dither.NONE).save(
            final_path, format="PNG", dpi=(dpi, dpi), optimize=True
        )
        if meta.get("gray_path"):
            with Image.open(meta["gray_path"]) as g_img:
                g_arr = np.array(g_img.convert("L"), dtype=np.uint8)
            ocr_path = os.path.join(work_dir, f"ocr_{out_idx:05d}.png")
            Image.fromarray(_paint_on_canvas(g_arr, layout, out_w, out_h), mode="L").save(
                ocr_path, format="PNG", dpi=(dpi, dpi), compress_level=1
            )
            result["ocr_path"] = ocr_path
    elif render_kind == "text_gray":  # lossless Flate, packed to 4-bit indexed gray (16..6 levels by page budget)
        final_path = os.path.join(work_dir, f"final_{out_idx:05d}.png")
        result["gray_levels"] = save_indexed_gray_png(canvas, final_path, dpi)
        result["indexed"] = True
    elif render_kind == "graphic_gray":  # music / diagrams / ruled tables / gray fills: always the finest 16 levels
        final_path = os.path.join(work_dir, f"final_{out_idx:05d}.png")
        result["gray_levels"] = save_indexed_gray_png(canvas, final_path, dpi, steps=(16,))
        result["indexed"] = True
    elif render_kind == "photo_gray":
        final_path = os.path.join(work_dir, f"final_{out_idx:05d}.jpg")
        Image.fromarray(canvas, mode="L").save(final_path, format="JPEG", quality=90, optimize=True, dpi=(dpi, dpi))
    else:
        final_path = os.path.join(work_dir, f"final_{out_idx:05d}.jpg")
        Image.fromarray(canvas, mode="RGB").save(final_path, format="JPEG", quality=88, optimize=True, dpi=(dpi, dpi))
    result["final_path"] = final_path
    return result


# ---------------------------------------------------------------------------
# Document Geometry Aggregation, PDF Assembly & Lossless OCR
# ---------------------------------------------------------------------------


def _compute_document_stats(
    cleaned_pages: List[Dict[str, Any]],
    settings: CleaningSettings,
) -> Dict[str, Any]:
    """Compute the uniform output canvas, the median text-column width and the locked header baseline.

    Canvas = median(scaled content width) + side margins by 98th-percentile(scaled content height) +
    top/bottom margins; the margins come from the preset (Print-Ready Book ~15 mm, Compact ~6 mm).
    Book canvases are kept portrait.
    """
    dpi = int(settings.dpi)
    pad_l, pad_t, pad_r, pad_b = margin_pads_px(settings, dpi)
    non_blank = [p for p in cleaned_pages if not p["is_blank"]]
    ref_pages = non_blank if non_blank else cleaned_pages

    widths = [p["page_w"] for p in ref_pages]
    heights = [p["page_h"] for p in ref_pages]
    median_page_w = float(np.median(widths)) if widths else float(int(8.27 * dpi))
    median_page_h = float(np.median(heights)) if heights else float(int(11.69 * dpi))

    full_prose = [p for p in non_blank if p["is_full_prose"] and not p["is_cover"]]
    col_sample = full_prose if full_prose else [p for p in non_blank if not p["is_cover"] and p["text_col_width"] > 0]
    median_col_w = float(np.median([p["text_col_width"] for p in col_sample])) if col_sample else 0.0

    base = {
        "pad_l": pad_l, "pad_t": pad_t, "pad_r": pad_r, "pad_b": pad_b,
        "median_col_w": median_col_w, "median_page_w": median_page_w,
        "median_header_off": None, "base_scale": 1.0,
    }

    if not settings.normalize_geometry:
        if median_page_w > median_page_h:
            out_w, out_h = int(round(8.27 * dpi)), int(round(11.69 * dpi))
        else:
            out_w, out_h = int(round(median_page_w)), int(round(median_page_h))
        return {**base, "out_w": out_w, "out_h": out_h, "tight_crop": False}

    body_pages = [p for p in non_blank if not p["is_cover"]] or non_blank
    box_ws: List[float] = []
    box_hs: List[float] = []
    header_offs: List[float] = []
    for p in body_pages:
        x0, y0, x1, y1 = _padded_crop_box(p, dpi)
        s = _prose_scale_for_page(p, median_col_w)
        box_ws.append(max(1.0, (x1 - x0) * s))
        box_hs.append(max(1.0, (y1 - y0) * s))
        off = _page_header_offset(p, dpi, median_col_w)
        if off is not None:
            header_offs.append(off)

    if box_ws:
        content_w = float(np.median(box_ws))
        content_h = float(np.percentile(box_hs, 98))
    else:
        content_w = median_page_w - pad_l - pad_r
        content_h = median_page_h - pad_t - pad_b

    # Header baselines are only locked when most header pages agree (an isolated "header" is no header)
    median_header_off: Optional[float] = None
    if len(header_offs) >= max(2, int(0.3 * len(body_pages))):
        median_header_off = float(np.median(header_offs))

    min_dim = int(round(1.5 * dpi))
    out_w = max(min_dim, int(round(content_w + pad_l + pad_r)))
    out_h = max(min_dim, int(round(content_h + pad_t + pad_b)))
    if str(settings.margin_style) == "book":
        out_h = max(out_h, int(round(MIN_PORTRAIT_ASPECT * out_w)))

    return {
        **base, "out_w": out_w, "out_h": out_h, "tight_crop": True,
        "median_header_off": median_header_off,
        "content_w_px": round(content_w, 1), "content_h_p98_px": round(content_h, 1),
    }


def _assemble_pre_ocr_pdf(
    composed_pages: List[Dict[str, Any]], output_pdf: Path, prefer_ocr_image: bool = False
) -> None:
    """Assemble uniform composed page images into a clean pre-OCR PDF via PyMuPDF.

    prefer_ocr_image: use each page's anti-aliased grayscale OCR image where one exists (Compact 1-bit pages),
    so Tesseract reads smooth strokes while the final layer stays 1-bit.
    """
    doc = pymupdf.open()
    try:
        for item in composed_pages:
            dpi = float(item["dpi"])
            w_pt = item["out_w"] * 72.0 / dpi
            h_pt = item["out_h"] * 72.0 / dpi
            page = doc.new_page(width=w_pt, height=h_pt)
            image_path = (item.get("ocr_path") if prefer_ocr_image else "") or item["final_path"]
            if item["render_kind"] != "blank" and image_path:
                xref = add_indexed_image_xref(doc, image_path) if item.get("indexed") and image_path == item["final_path"] else None
                if xref:
                    page.insert_image(page.rect, xref=xref)
                else:
                    page.insert_image(page.rect, filename=image_path)
        doc.save(str(output_pdf), garbage=3, deflate=False)  # image streams are already Flate-packed
    finally:
        doc.close()


LATIN_BODY_LANGS = ("tur", "eng", "fra", "deu")
OCR_I_ACCENT_BLACKLIST = "íìïĩīÍÌÏĨĪ"


def strict_latin_ocr_languages(languages: List[str]) -> List[str]:
    """Restrict OCR strictly to Latin body languages (never Cyrillic/Arabic/CJK/other script packs)."""
    seen: List[str] = []
    for l in languages or []:
        code = (l or "").strip().lower()
        if code in LATIN_BODY_LANGS and code not in seen:
            seen.append(code)
    return seen if seen else ["tur", "eng"]


def _run_ocrmypdf(
    input_pdf: Path,
    output_pdf: Path,
    languages: List[str],
    jobs: Optional[int] = None,
    optimize: int = 1,
) -> None:
    """Run ocrmypdf on an image-only PDF.  Images are never re-rendered (--skip-text) and optimization is
    strictly lossless: level 1 keeps Flate/JPEG pages byte-exact and packs 1-bit pages with lossless JBIG2
    (levels 2-3 would re-encode JPEG photos; --jbig2-lossy is NEVER used)."""
    env = build_tool_env()
    ocrmypdf_bin = shutil.which("ocrmypdf", path=env["PATH"])
    if not ocrmypdf_bin:
        raise RuntimeError("ocrmypdf was not found on PATH (/opt/homebrew/bin). Please install via Homebrew.")

    valid_langs = strict_latin_ocr_languages(languages)
    lang_str = "+".join(valid_langs)
    num_jobs = jobs or max(1, min(os.cpu_count() or 4, 8))

    cmd = [
        ocrmypdf_bin,
        "--language",
        lang_str,
        "--skip-text",
        "--optimize",
        str(int(optimize)),
        "--output-type",
        "pdf",
        "--jobs",
        str(num_jobs),
    ]

    # Strict script guard for Turkish/English bodies: ink haloes over 'i' must never become 'í/ì/ï'.
    # (Real accented i's in foreign bibliography names are read as plain 'i' by the tur/eng models.)
    cfg_path: Optional[Path] = None
    if set(valid_langs) <= {"tur", "eng"}:
        cfg_path = output_pdf.parent / f".{output_pdf.stem}_tess_guard.cfg"
        cfg_path.write_text(f"tessedit_char_blacklist {OCR_I_ACCENT_BLACKLIST}\n", encoding="utf-8")
        cmd += ["--tesseract-config", str(cfg_path)]

    cmd += [str(input_pdf), str(output_pdf)]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    finally:
        if cfg_path is not None:
            cfg_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"ocrmypdf failed (exit {proc.returncode}): {err_msg[-1200:]}")


def _ocr_composed_pages(
    composed: List[Dict[str, Any]], work_dir: Path, output_pdf: Path, languages: List[str], jobs: int
) -> None:
    """OCR composed pages into `output_pdf` (searchable, lossless).

    Compact 1-bit pages are read from their smooth anti-aliased grayscale twin (Tesseract is markedly more
    accurate on it than on hard 1-bit), then the 1-bit image replaces the grayscale one beneath the text layer
    and a final lossless pass packs it with JBIG2.  If the swap is not possible the grayscale page is kept.
    """
    two_pass = any(c.get("ocr_path") for c in composed)
    pre_ocr_pdf = work_dir / f"pre_{output_pdf.stem}.pdf"
    _assemble_pre_ocr_pdf(composed, pre_ocr_pdf, prefer_ocr_image=two_pass)
    if not two_pass:
        _run_ocrmypdf(pre_ocr_pdf, output_pdf, languages, jobs=jobs, optimize=1)
        return
    gray_pdf = work_dir / f"gray_{output_pdf.stem}.pdf"
    _run_ocrmypdf(pre_ocr_pdf, gray_pdf, languages, jobs=jobs, optimize=0)
    swapped_pdf = work_dir / f"swapped_{output_pdf.stem}.pdf"
    if _swap_in_final_images(gray_pdf, composed, swapped_pdf):
        _run_ocrmypdf(swapped_pdf, output_pdf, languages, jobs=jobs, optimize=1)
    else:
        _run_ocrmypdf(gray_pdf, output_pdf, languages, jobs=jobs, optimize=1)


def _swap_in_final_images(ocr_pdf: Path, composed_pages: List[Dict[str, Any]], output_pdf: Path) -> int:
    """Replace each OCR'd page's smooth grayscale image with its final 1-bit image (text layer untouched).

    Returns the number of swapped pages; pages whose structure is unexpected keep the grayscale image.
    """
    swapped = 0
    doc = pymupdf.open(str(ocr_pdf))
    try:
        for idx, item in enumerate(composed_pages):
            if idx >= len(doc) or not item.get("ocr_path") or not item.get("final_path"):
                continue
            images = doc[idx].get_images(full=True)
            if len(images) != 1:
                continue
            try:
                doc[idx].replace_image(images[0][0], filename=item["final_path"])
                swapped += 1
            except Exception:
                continue
        doc.save(str(output_pdf), garbage=3, deflate=True)
    finally:
        doc.close()
    return swapped


# ---------------------------------------------------------------------------
# Full End-to-End Document Processing & Preview APIs
# ---------------------------------------------------------------------------


@dataclass
class ProcessingResult:
    input_path: str
    output_path: str
    original_pages: int
    output_pages: int
    dropped_blank_pages: int
    excluded_pages_count: int
    original_size_bytes: int
    output_size_bytes: int
    compression_ratio_pct: float
    bookmarks_count: int
    toc_source: str
    bookmarks_text: str
    page_label_ranges: int
    page_label_rules: List[Dict[str, Any]]
    linearized: bool
    born_digital_preserved: bool
    unlocked_restrictions: bool
    markdown_path: str
    health_report: Dict[str, Any]
    summary_badges: List[str]
    elapsed_seconds: float
    page_kinds: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def process_pdf(
    input_pdf: Path,
    output_pdf: Path,
    settings: CleaningSettings,
    temp_root: Path,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> ProcessingResult:
    """Run the complete AcademicPDFCleaner pipeline (Scanned Restoration OR Born-Digital Passthrough)."""
    t0 = time.monotonic()
    input_pdf = Path(input_pdf).resolve()
    output_pdf = Path(output_pdf).resolve()
    original_size = input_pdf.stat().st_size

    def emit(step: str, current: int, total: int, message: str) -> None:
        if progress_callback:
            progress_callback(
                {
                    "step": step,
                    "current": current,
                    "total": total,
                    "message": message,
                    "elapsed_seconds": round(time.monotonic() - t0, 1),
                }
            )

    temp_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="job_", dir=str(temp_root)))

    try:
        # Step 0: Unlock owner-restricted/copy-protected PDF via qpdf --decrypt
        working_input, was_unlocked = unlock_pdf_if_needed(input_pdf, work_dir)

        src_doc = pymupdf.open(str(working_input))
        try:
            original_pages = len(src_doc)
            source_toc = src_doc.get_toc()
            db_cover = detect_database_cover(src_doc, quick_ocr_fn=_quick_tesseract_probe)
        finally:
            src_doc.close()

        excluded_set = set(int(p) for p in settings.excluded_pages if 1 <= int(p) <= original_pages)
        if settings.remove_database_cover and original_pages >= 2:
            excluded_set |= {int(pg) for pg in db_cover.get("pages", [])}

        active_source_pages = [p for p in range(1, original_pages + 1) if p not in excluded_set]
        if not active_source_pages:
            raise ValueError("All pages were excluded; at least one page must remain.")

        rotated_pages_count = 0
        dropped_blanks = 0
        source_to_output_page: Dict[int, int] = {}
        page_kinds: Dict[str, int] = {
            "bilevel": 0, "text_gray": 0, "graphic_gray": 0, "photo_gray": 0, "color": 0, "blank": 0, "vector": 0,
        }

        # ==================================================================
        # PATH A: Born-Digital Vector Passthrough (Zero Rasterization Loss)
        # ==================================================================
        if settings.born_digital_passthrough:
            emit("cleaning", 0, len(active_source_pages), "Preserving Born-Digital native vector pages...")
            pre_nav_pdf = work_dir / "born_digital_clean.pdf"
            src_doc = pymupdf.open(str(working_input))
            out_doc = pymupdf.open()
            try:
                out_idx = 0
                for sp in active_source_pages:
                    p = src_doc[sp - 1]
                    if settings.blank_page_mode == "drop" and not p.get_text("text").strip() and not p.get_images():
                        dropped_blanks += 1
                        continue
                    out_doc.insert_pdf(src_doc, from_page=sp - 1, to_page=sp - 1)
                    out_idx += 1
                    source_to_output_page[sp] = out_idx
                    page_kinds["vector"] += 1
                if len(out_doc) == 0:
                    out_doc.insert_pdf(src_doc, from_page=active_source_pages[0] - 1, to_page=active_source_pages[0] - 1)
                    source_to_output_page[active_source_pages[0]] = 1
                    page_kinds["vector"] = 1
                out_doc.save(str(pre_nav_pdf), garbage=3, deflate=True)
            finally:
                out_doc.close()
                src_doc.close()
            emit("cleaning", len(active_source_pages), len(active_source_pages), "Born-digital vector text preserved")
            has_cover_out = False

        # ==================================================================
        # PATH B: Full Conditional Scan & Photocopy Restoration + OCR
        # ==================================================================
        else:
            settings_dict = settings.model_dump()
            settings_dict["ocr_languages"] = strict_latin_ocr_languages(settings.ocr_languages)
            # Page 1 edge guard follows the first KEPT page (after database-cover / orphan exclusion)
            settings_dict["_first_active_page"] = active_source_pages[0]
            ram_limit = page_worker_limit(
                _max_page_pixels(working_input, active_source_pages, int(settings.dpi))
            )
            cpu_workers = max(1, min(ram_limit, len(active_source_pages)))
            mp_ctx = multiprocessing.get_context("spawn")

            emit("cleaning", 0, len(active_source_pages), "Rendering and restoring scanned pages...")
            per_source_results: Dict[int, List[Dict[str, Any]]] = {}

            if cpu_workers == 1:
                for idx, sp in enumerate(active_source_pages, start=1):
                    per_source_results[sp] = _clean_source_page_worker(
                        (str(working_input), sp, settings_dict, str(work_dir))
                    )
                    emit("cleaning", idx, len(active_source_pages), f"Restored source page {idx}/{len(active_source_pages)}")
            else:
                with ProcessPoolExecutor(max_workers=cpu_workers, mp_context=mp_ctx) as pool:
                    future_map = {
                        pool.submit(
                            _clean_source_page_worker, (str(working_input), sp, settings_dict, str(work_dir))
                        ): sp
                        for sp in active_source_pages
                    }
                    done_count = 0
                    for fut in as_completed(future_map):
                        sp = future_map[fut]
                        per_source_results[sp] = fut.result()
                        done_count += 1
                        emit(
                            "cleaning",
                            done_count,
                            len(active_source_pages),
                            f"Restored source page {done_count}/{len(active_source_pages)}",
                        )

            all_cleaned: List[Dict[str, Any]] = []
            for sp in active_source_pages:
                all_cleaned.extend(per_source_results[sp])

            kept_pages: List[Dict[str, Any]] = []
            for item in all_cleaned:
                if item.get("rotated_cw", 0) != 0:
                    rotated_pages_count += 1
                if item["is_blank"] and settings.blank_page_mode == "drop":
                    dropped_blanks += 1
                    continue
                kept_pages.append(item)

            if not kept_pages:
                kept_pages = [all_cleaned[0]]
                dropped_blanks = max(0, dropped_blanks - 1)

            for out_i, item in enumerate(kept_pages, start=1):
                sp = int(item["source_page"])
                if sp not in source_to_output_page:
                    source_to_output_page[sp] = out_i

            has_cover_out = bool(kept_pages and kept_pages[0].get("is_cover", False))

            # Step 2: Uniform Geometry, Scale & Alignment Normalization (Pass 2)
            emit("aligning", 0, len(kept_pages), "Normalizing geometry, scale, and alignment...")
            doc_stats = _compute_document_stats(kept_pages, settings)

            composed_map: Dict[int, Dict[str, Any]] = {}
            compose_workers = max(1, min(ram_limit, len(kept_pages)))
            if compose_workers == 1:
                for idx, item in enumerate(kept_pages):
                    composed_map[idx] = _compose_page_worker(
                        (item, doc_stats, settings_dict, str(work_dir), idx)
                    )
                    emit("aligning", idx + 1, len(kept_pages), f"Aligned page {idx + 1}/{len(kept_pages)}")
            else:
                with ProcessPoolExecutor(max_workers=compose_workers, mp_context=mp_ctx) as pool:
                    future_map = {
                        pool.submit(
                            _compose_page_worker, (item, doc_stats, settings_dict, str(work_dir), idx)
                        ): idx
                        for idx, item in enumerate(kept_pages)
                    }
                    done_count = 0
                    for fut in as_completed(future_map):
                        idx = future_map[fut]
                        composed_map[idx] = fut.result()
                        done_count += 1
                        emit("aligning", done_count, len(kept_pages), f"Aligned page {done_count}/{len(kept_pages)}")

            composed_ordered = [composed_map[i] for i in range(len(kept_pages))]
            for c in composed_ordered:
                rk = c["render_kind"]
                page_kinds[rk] = page_kinds.get(rk, 0) + 1


            # Step 3: Multilingual Lossless OCR
            emit(
                "ocr",
                0,
                len(composed_ordered),
                f"Running multilingual OCR ({'+'.join(settings.ocr_languages)}) and lossless compression...",
            )
            pre_nav_pdf = work_dir / "ocr_out.pdf"
            _ocr_composed_pages(
                composed_ordered,
                work_dir,
                pre_nav_pdf,
                settings.ocr_languages,
                jobs=min(os.cpu_count() or 4, 8, ram_limit + 2),  # OCR jobs are far lighter than cleanup
            )
            emit("ocr", len(composed_ordered), len(composed_ordered), "OCR and lossless compression complete")

        # ==================================================================
        # Step 4: Automatic Page Labels, Two-Tier Auto-TOC, Metadata & Linearize
        # ==================================================================
        emit("navigation", 0, 1, "Building automatic TOC, page labels, and linearizing PDF...")
        tmp_doc = pymupdf.open(str(pre_nav_pdf))
        out_page_total = len(tmp_doc)
        tmp_doc.close()

        remapped_toc = remap_existing_toc(source_toc, source_to_output_page, out_page_total)
        nav_stats = apply_navigation_and_linearize(
            input_pdf=pre_nav_pdf,
            output_pdf=output_pdf,
            page_label_rules=settings.page_label_rules,
            bookmarks_text=settings.bookmarks_text,
            auto_page_labels=settings.auto_page_labels,
            auto_toc=settings.auto_toc,
            has_cover_page1=has_cover_out,
            remapped_source_toc=remapped_toc,
            linearize=settings.linearize_pdf,
            fallback_stem=input_pdf.stem,
        )

        # Step 5: Optional Clean Column-Aware De-Hyphenated Markdown Export
        md_out_str = ""
        if settings.export_markdown:
            md_target = output_pdf.with_suffix(".md")
            export_clean_markdown(output_pdf, md_target)
            md_out_str = str(md_target)

        # Step 6: Post-OCR Health Report & Concise Summary Badges
        health = compute_ocr_health_report(output_pdf)
        badges = _build_result_summary_badges(
            settings=settings,
            original_pages=original_pages,
            output_pages=nav_stats["page_count"],
            was_unlocked=was_unlocked,
            db_cover=db_cover,
            rotated_pages_count=rotated_pages_count,
            nav_stats=nav_stats,
            md_exported=bool(md_out_str),
        )
        emit("navigation", 1, 1, "Finalized PDF")

        output_size = output_pdf.stat().st_size
        ratio_pct = round((1.0 - (output_size / max(1, original_size))) * 100.0, 1)

        return ProcessingResult(
            input_path=str(input_pdf),
            output_path=str(output_pdf),
            original_pages=original_pages,
            output_pages=nav_stats["page_count"],
            dropped_blank_pages=dropped_blanks,
            excluded_pages_count=len(excluded_set),
            original_size_bytes=original_size,
            output_size_bytes=output_size,
            compression_ratio_pct=ratio_pct,
            bookmarks_count=nav_stats["bookmarks_count"],
            toc_source=nav_stats["toc_source"],
            bookmarks_text=nav_stats["bookmarks_text"],
            page_label_ranges=nav_stats["page_label_ranges"],
            page_label_rules=nav_stats["page_label_rules"],
            linearized=nav_stats["linearized"],
            born_digital_preserved=settings.born_digital_passthrough,
            unlocked_restrictions=was_unlocked,
            markdown_path=md_out_str,
            health_report=health,
            summary_badges=badges,
            elapsed_seconds=round(time.monotonic() - t0, 2),
            page_kinds=page_kinds,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _build_result_summary_badges(
    settings: CleaningSettings,
    original_pages: int,
    output_pages: int,
    was_unlocked: bool,
    db_cover: Dict[str, Any],
    rotated_pages_count: int,
    nav_stats: Dict[str, Any],
    md_exported: bool,
) -> List[str]:
    """Build concise academic summary badges describing everything automatically applied."""
    badges: List[str] = []
    if settings.born_digital_passthrough:
        badges.append("Born-Digital (Vector Preserved)")
    else:
        badges.append("Scanned Book" if output_pages >= 40 else "Scanned Article")

    if was_unlocked:
        badges.append("Unlocked PDF Restrictions")
    if db_cover.get("pages") and settings.remove_database_cover and original_pages >= 2:
        providers = sorted(set(db_cover.get("providers", {}).values()))
        badges.append(f"Dropped {'/'.join(providers) or 'Archive'} Splash ({len(db_cover['pages'])} pg)")
    if settings.split_2up and not settings.born_digital_passthrough:
        badges.append("2-Up Spread Split")
    if rotated_pages_count > 0:
        badges.append(f"Auto-Rotated ({rotated_pages_count} pg)")

    cleanup_parts = []
    if settings.remove_highlighter:
        cleanup_parts.append("Highlighter")
    if settings.suppress_bleed_and_marks:
        cleanup_parts.append("Bleed-Through")
    if settings.recover_faded_ink:
        cleanup_parts.append("Faded Ink")
    if settings.dewarp_spine_curvature:
        cleanup_parts.append("Spine Dewarp")
    if settings.remove_edge_stripes:
        cleanup_parts.append("Border/Clip")
    if cleanup_parts and not settings.born_digital_passthrough:
        badges.append(" + ".join(cleanup_parts[:3]) + " Cleanup")

    if nav_stats.get("bookmarks_count", 0) > 0:
        badges.append(f"Auto-TOC ({nav_stats['bookmarks_count']} entries)")
    if nav_stats.get("page_label_ranges", 0) > 0:
        badges.append("Auto Page Labels")
    if nav_stats.get("linearized"):
        badges.append("Linearized")
    if md_exported:
        badges.append("Clean .md Exported")

    if not settings.born_digital_passthrough:
        lang_names = {"tur": "Turkish", "eng": "English", "fra": "French", "deu": "German"}
        pretty_langs = [lang_names.get(l, l.upper()) for l in settings.ocr_languages]
        badges.append(" + ".join(pretty_langs))

    return badges


def generate_preview(
    input_pdf: Path,
    page_numbers: List[int],
    settings: CleaningSettings,
    preview_dir: Path,
) -> Dict[str, Any]:
    """Generate side-by-side Before/After PNGs, fresh OCR snippets, and estimated file size."""
    input_pdf = Path(input_pdf).resolve()
    preview_dir.mkdir(parents=True, exist_ok=True)

    work_dir = Path(tempfile.mkdtemp(prefix="prev_", dir=str(preview_dir)))
    try:
        working_input, _ = unlock_pdf_if_needed(input_pdf, work_dir)
        doc = pymupdf.open(str(working_input))
        total_source_pages = len(doc)
        doc.close()

        valid_pages = []
        for p in page_numbers:
            if 1 <= p <= total_source_pages and p not in valid_pages:
                valid_pages.append(p)
        valid_pages = valid_pages[:3] or [1]

        if settings.born_digital_passthrough:
            doc = pymupdf.open(str(working_input))
            items = []
            try:
                for sp in valid_pages:
                    page = doc[sp - 1]
                    pix = page.get_pixmap(dpi=180, colorspace=pymupdf.csRGB, alpha=False)
                    b_name = f"before_p{sp}.png"
                    a_name = f"after_p{sp}_0.png"
                    pix.save(str(preview_dir / b_name))
                    pix.save(str(preview_dir / a_name))
                    items.append(
                        {
                            "source_page": sp,
                            "sub_index": 0,
                            "side_label": f"Page {sp} (Born-Digital Vector)",
                            "before_filename": b_name,
                            "after_filename": a_name,
                            "render_kind": "vector",
                            "skew_angle": 0.0,
                            "is_blank": False,
                            "ocr_snippet": page.get_text("text").strip()[:1800],
                        }
                    )
            finally:
                doc.close()
            orig_sz = input_pdf.stat().st_size
            return {
                "items": items,
                "preview_pdf_bytes": orig_sz,
                "estimated_output_pages": max(1, total_source_pages - len(settings.excluded_pages)),
                "estimated_size_bytes": orig_sz,
                "original_size_bytes": orig_sz,
            }

        settings_dict = settings.model_dump()
        excluded_prev = set(int(p) for p in settings.excluded_pages)
        settings_dict["_first_active_page"] = next(
            (p for p in range(1, total_source_pages + 1) if p not in excluded_prev), 1
        )
        sample_extra = []
        if total_source_pages > 3:
            for cand in [
                max(1, total_source_pages // 4),
                max(1, total_source_pages // 2),
                max(1, (3 * total_source_pages) // 4),
            ]:
                if cand not in valid_pages and cand not in sample_extra:
                    sample_extra.append(cand)
        all_pages_to_clean = sorted(set(valid_pages + sample_extra))

        cleaned_by_source: Dict[int, List[Dict[str, Any]]] = {}
        for sp in all_pages_to_clean:
            cleaned_by_source[sp] = _clean_source_page_worker(
                (str(working_input), sp, settings_dict, str(work_dir))
            )

        all_cleaned_flat = [item for sp in all_pages_to_clean for item in cleaned_by_source[sp]]
        doc_stats = _compute_document_stats(all_cleaned_flat, settings)

        before_doc = pymupdf.open(str(working_input))
        composed_preview: List[Dict[str, Any]] = []
        preview_items_meta: List[Dict[str, Any]] = []

        out_idx = 0
        try:
            for sp in valid_pages:
                page = before_doc[sp - 1]
                pix = page.get_pixmap(dpi=min(settings.dpi, 200), colorspace=pymupdf.csRGB, alpha=False)
                before_name = f"before_p{sp}.png"
                pix.save(str(preview_dir / before_name))

                for sub_meta in cleaned_by_source[sp]:
                    comp = _compose_page_worker(
                        (sub_meta, doc_stats, settings_dict, str(work_dir), out_idx)
                    )
                    composed_preview.append(comp)
                    after_name = f"after_p{sp}_{sub_meta['sub_index']}.png"
                    after_path = preview_dir / after_name
                    if comp["render_kind"] == "blank" or not comp["final_path"]:
                        Image.new("RGB", (comp["out_w"] // 2, comp["out_h"] // 2), (255, 255, 255)).save(
                            after_path, format="PNG"
                        )
                    else:
                        im = Image.open(comp["final_path"]).convert("RGB")
                        if im.width > 1500:
                            ratio = 1500.0 / im.width
                            im = im.resize((1500, max(1, int(im.height * ratio))), Image.Resampling.LANCZOS)
                        im.save(after_path, format="PNG", optimize=True)

                    rot_note = f" • Rotated {sub_meta.get('rotated_cw', 0)}°" if sub_meta.get("rotated_cw") else ""
                    preview_items_meta.append(
                        {
                            "source_page": sp,
                            "sub_index": sub_meta["sub_index"],
                            "side_label": (
                                f"Left Half{rot_note}"
                                if len(cleaned_by_source[sp]) == 2 and sub_meta["sub_index"] == 0
                                else f"Right Half{rot_note}"
                                if len(cleaned_by_source[sp]) == 2 and sub_meta["sub_index"] == 1
                                else f"Page {sp}{rot_note}"
                            ),
                            "before_filename": before_name,
                            "after_filename": after_name,
                            "render_kind": comp["render_kind"],
                            "skew_angle": sub_meta["skew_angle"],
                            "is_blank": sub_meta["is_blank"],
                        }
                    )
                    out_idx += 1
        finally:
            before_doc.close()

        mini_ocr = work_dir / "preview_ocr.pdf"
        _ocr_composed_pages(composed_preview, work_dir, mini_ocr, settings.ocr_languages, jobs=min(4, os.cpu_count() or 2))

        mini_size = mini_ocr.stat().st_size
        ocr_doc = pymupdf.open(str(mini_ocr))
        try:
            for idx, item in enumerate(preview_items_meta):
                item["ocr_snippet"] = ocr_doc[idx].get_text("text").strip()[:1800] if idx < len(ocr_doc) else ""
        finally:
            ocr_doc.close()

        excluded_count = len([p for p in settings.excluded_pages if 1 <= p <= total_source_pages])
        active_source = max(1, total_source_pages - excluded_count)
        avg_out_per_source = len(composed_preview) / max(1, len(valid_pages))
        estimated_out_pages = max(1, int(round(active_source * avg_out_per_source)))
        bytes_per_out_page = mini_size / max(1, len(composed_preview))
        estimated_size_bytes = int(round(bytes_per_out_page * estimated_out_pages))

        return {
            "items": preview_items_meta,
            "preview_pdf_bytes": mini_size,
            "estimated_output_pages": estimated_out_pages,
            "estimated_size_bytes": estimated_size_bytes,
            "original_size_bytes": input_pdf.stat().st_size,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Comprehensive Per-File Smart Auto-Detect Diagnosis
# ---------------------------------------------------------------------------

_LANG_STOPWORDS: Dict[str, set[str]] = {
    "tur": {
        "ve", "bir", "bu", "için", "ile", "olan", "olarak", "daha", "çok", "gibi",
        "göre", "ancak", "kadar", "sonra", "bölüm", "türkçe", "araştırma", "çalışma",
        "değerlendirme", "üzerine", "üniversitesi", "tarih", "kültür", "şekil", "tablo",
        "sonuç", "bulunan", "edilen", "büyük", "önem", "içindekiler", "giriş", "kaynakça",
    },
    "fra": {
        "les", "des", "une", "dans", "pour", "avec", "sur", "par", "plus", "sont",
        "cette", "nous", "vous", "leur", "tout", "comme", "mais", "entre", "ainsi",
        "chapitre", "section", "étude", "histoire", "française", "bibliothèque",
        "résultats", "réflexions", "méthode", "époque", "archives", "être", "matières",
    },
    "deu": {
        "der", "die", "das", "und", "den", "dem", "des", "ein", "eine", "einer",
        "einem", "nicht", "auch", "sich", "mit", "von", "auf", "für", "ist", "sind",
        "war", "werden", "über", "durch", "nach", "kapitel", "geschichte", "untersuchung",
        "wissenschaft", "bibliothek", "abbildung", "tabelle", "inhalt",
    },
    "eng": {
        "the", "and", "that", "have", "with", "this", "from", "they", "which", "their",
        "would", "there", "about", "these", "other", "into", "more", "chapter", "section",
        "introduction", "university", "study", "history", "table", "figure", "results",
        "analysis", "between", "however", "contents",
    },
}


def _detect_languages_from_text(text: str) -> List[str]:
    """Infer optimal Tesseract OCR language list from extracted text or quick OCR probe."""
    if not text or len(text.strip()) < 20:
        return []

    scores: Dict[str, float] = {"tur": 0.0, "fra": 0.0, "deu": 0.0, "eng": 0.0}

    tur_unique = sum(text.count(ch) for ch in "ğĞşŞıİ")
    fra_unique = sum(text.count(ch) for ch in "éÉèÈêÊàÀùÙœŒ")
    deu_unique = sum(text.count(ch) for ch in "ßäÄ")
    cedilla_c = sum(text.count(ch) for ch in "çÇ")
    umlaut_ou = sum(text.count(ch) for ch in "öÖüÜ")

    scores["tur"] += tur_unique * 4.5 + cedilla_c * 0.8 + umlaut_ou * 0.8
    scores["fra"] += fra_unique * 3.5 + cedilla_c * 1.2
    scores["deu"] += deu_unique * 4.5 + umlaut_ou * 1.2

    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĞğİıŞş]+", text.lower())
    for tok in tokens:
        for lang, vocab in _LANG_STOPWORDS.items():
            if tok in vocab:
                scores[lang] += 2.2

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_lang, top_score = ranked[0]
    if top_score < 3.5:
        return []

    chosen = [top_lang]
    for lang, sc in ranked[1:]:
        if sc >= max(6.0, top_score * 0.30) and len(chosen) < 3:
            chosen.append(lang)

    if top_lang != "eng" and "eng" not in chosen and len(chosen) < 3:
        chosen.append("eng")

    return chosen


_CITATION_LINE_RE = re.compile(r"\b(?:1[5-9]\d\d|20[0-3]\d)[a-z]?\b")
_TUR_SUFFIX_RE = re.compile(
    r"(?:ları|leri|ların|lerin|larak|lerek|ması|mesi|dır|dir|dur|dür|tır|tir|mış|miş|muş|müş|yor|"
    r"acak|ecek|ının|inin|unun|ünün|nda|nde|dan|den|tan|ten)$"
)


def _is_citation_line(line: str) -> bool:
    """Bibliography / reference-list line: contains a year plus citation punctuation."""
    s = line.strip()
    if len(s) < 12:
        return False
    if _CITATION_LINE_RE.search(s) and re.search(r"[,:;()]", s):
        return True
    return bool(re.match(r"^[A-ZÇĞİÖŞÜ]{3,}[A-Za-zÇĞİÖŞÜçğıöşü]*\s*,", s))


def _language_votes(text: str) -> Dict[str, float]:
    """Per-language vote weights for the Latin tokens of `text` (diacritics, stopwords, suffix cues)."""
    votes: Dict[str, float] = {"tur": 0.0, "eng": 0.0, "fra": 0.0, "deu": 0.0}
    for raw in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĞğİıŞş]{2,}", text):
        tok = raw.lower()
        if any(ch in raw for ch in "ğĞşŞıİ") or tok in _LANG_STOPWORDS["tur"]:
            votes["tur"] += 1.0
        elif tok in _LANG_STOPWORDS["eng"] or (re.search(r"[wqx]", tok) and not re.search(r"[çöü]", tok)):
            votes["eng"] += 1.0
        elif tok in _LANG_STOPWORDS["fra"] or re.search(r"[éèêàùœ]", tok):
            votes["fra"] += 1.0
        elif tok in _LANG_STOPWORDS["deu"] or re.search(r"[ßä]", tok):
            votes["deu"] += 1.0
        elif len(tok) >= 5 and _TUR_SUFFIX_RE.search(tok):
            votes["tur"] += 0.5
    return votes


SECONDARY_LANGUAGE_MIN_SHARE = 0.04
MAX_OCR_LANGUAGES = 3


def select_strict_ocr_languages(text: str, auto_secondary: bool = True) -> Tuple[List[str], Dict[str, float]]:
    """Choose the OCR language set strictly from Latin script, dominant language first.

    The PRIMARY language comes from running body prose (citation lines ignored).  SECONDARY languages are
    then taken from every line - citations and quotations included, since that is where a Turkish book's
    English or French sources live - when they make up at least ~4% of the identifiable words (and at least
    three of them), up to three languages in total: e.g. 'tur+eng', 'eng+tur', 'eng+fra+deu'.
    `auto_secondary=False` returns the primary language only.
    Returns (languages, shares of the whole text). Empty list when the text is too short to decide.
    """
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    body_votes = _language_votes(" ".join(ln for ln in lines if not _is_citation_line(ln)))
    all_votes = _language_votes(" ".join(lines))
    body_total, all_total = sum(body_votes.values()), sum(all_votes.values())
    if body_total < 12.0:
        if all_total < 12.0:
            return [], {}
        body_votes, body_total = all_votes, all_total  # e.g. a bibliography-only sample
    shares = {k: round(v / all_total, 3) for k, v in all_votes.items()}
    primary = max(body_votes, key=lambda k: body_votes[k])
    if not auto_secondary:
        return [primary], shares
    ranked = sorted((k for k in all_votes if k != primary), key=lambda k: all_votes[k], reverse=True)
    languages = [primary]
    for lang in ranked:
        if len(languages) >= MAX_OCR_LANGUAGES:
            break
        if all_votes[lang] >= 3.0 and all_votes[lang] / all_total >= SECONDARY_LANGUAGE_MIN_SHARE:
            languages.append(lang)
    return languages, shares


def _quick_tesseract_probe(gray: np.ndarray) -> str:
    """Run a fast single-page Tesseract probe on a cleaned grayscale page for scan-only PDFs."""
    env = build_probe_env()
    tess_bin = shutil.which("tesseract", path=env["PATH"])
    if not tess_bin:
        return ""

    avail = set(check_environment().get("tesseract_langs", []))
    probe_langs = [l for l in ("tur", "eng", "fra", "deu") if l in avail]
    if not probe_langs:
        return ""

    h, w = gray.shape
    if w > 1150:
        sc = 1150.0 / w
        probe_img = cv2.resize(gray, (1150, max(64, int(h * sc))), interpolation=cv2.INTER_AREA)
    else:
        probe_img = gray

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = tf.name
    try:
        Image.fromarray(probe_img, mode="L").save(tmp_png, format="PNG", compress_level=1)
        proc = subprocess.run(
            [tess_bin, tmp_png, "stdout", "-l", "+".join(probe_langs), "--psm", "3"],
            capture_output=True,
            text=True,
            env=env,
            timeout=12,
            check=False,
        )
        return (proc.stdout or "").strip()
    except Exception:
        return ""
    finally:
        try:
            os.remove(tmp_png)
        except OSError:
            pass


def _measure_dark_edges_and_paper(gray: np.ndarray, dpi: int) -> Tuple[bool, float, float]:
    """Return (has_dark_edge_stripes_or_clips, paper_brightness, illumination_spread)."""
    h, w = gray.shape
    interior = gray[int(h * 0.14) : int(h * 0.86), int(w * 0.16) : int(w * 0.84)]
    paper_brightness = float(np.percentile(interior, 85)) if interior.size else 245.0

    ds_w = min(160, w)
    ds_h = max(24, int(round(h * (ds_w / max(1, w)))))
    small = cv2.resize(gray, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    tiles = []
    ys = np.linspace(int(ds_h * 0.08), int(ds_h * 0.92), 7, dtype=int)
    xs = np.linspace(int(ds_w * 0.08), int(ds_w * 0.92), 6, dtype=int)
    for gy in range(len(ys) - 1):
        for gx in range(len(xs) - 1):
            patch = small[ys[gy] : ys[gy + 1], xs[gx] : xs[gx + 1]]
            if patch.size:
                tiles.append(float(np.percentile(patch, 90)))
    illum_spread = float(np.percentile(tiles, 90) - np.percentile(tiles, 15)) if len(tiles) >= 4 else 0.0

    cleaned_edges, _ = _neutralize_edge_stripes_and_borders(gray, None, dpi=dpi)
    changed_ratio = float(np.mean(np.abs(cleaned_edges.astype(np.int16) - gray.astype(np.int16)) > 25))
    has_dark_edges = changed_ratio >= 0.006

    return has_dark_edges, paper_brightness, illum_spread


def _count_isolated_specks(norm_gray: np.ndarray, dpi: int) -> int:
    """Count isolated tiny photocopy dust specks away from text glyphs."""
    scale = dpi / 300.0
    ink = (norm_gray < 208).astype(np.uint8)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if num_l <= 1:
        return 0

    max_speck_area = max(12, int(round(22 * (scale ** 2))))
    max_speck_dim = max(6, int(round(10 * scale)))
    min_glyph_area = max(16, int(round(36 * (scale ** 2))))

    c_w, c_h, c_area = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_AREA]
    is_glyph_lbl = c_area >= min_glyph_area
    is_glyph_lbl[0] = False
    is_speck_lbl = ~is_glyph_lbl & (c_area <= max_speck_area) & (c_w <= max_speck_dim) & (c_h <= max_speck_dim)
    is_speck_lbl[0] = False
    candidates = [int(i) for i in np.where(is_speck_lbl)[0]]
    if not candidates:
        return 0
    glyph_mask = is_glyph_lbl[labels].astype(np.uint8)

    prot_r = max(9, int(round(20 * scale)) | 1)
    protected = cv2.dilate(glyph_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (prot_r, prot_r)))

    isolated = 0
    for lbl in candidates:
        x, y, bw, bh, _ = stats[lbl]
        sub = labels[y : y + bh, x : x + bw] == lbl
        if not np.any(protected[y : y + bh, x : x + bw][sub]):
            isolated += 1
    return isolated


# ---------------------------------------------------------------------------
# Adjacent-Article Orphan Page Detection
# ---------------------------------------------------------------------------

_ABSTRACT_KW_RE = re.compile(
    r"^\s*(?:özet|ozet|abstract|résumé|zusammenfassung|anahtar\s+(?:kelimeler|sözcükler)|key\s*words?)\b",
    re.IGNORECASE | re.MULTILINE,
)
# Author byline flagged with a footnote marker: 'Deniz Örnek**', 'Ayşe Kaya*'
_BYLINE_RE = re.compile(
    r"^\s*[A-ZÇĞİÖŞÜ][\w.\-’']+(?:\s+[A-ZÇĞİÖŞÜ][\w.\-’']+){1,3}\s*[*†”\"]{1,3}\s*$",
    re.MULTILINE,
)
# Author affiliation footnote: '** Orta Doğu Teknik Üniversitesi, Sosyoloji Bölümü'
_AFFIL_FOOTNOTE_RE = re.compile(
    r"^\s*[*†”\"'’]{1,3}\s*\S.*(?:üniversite|universit|fakülte|bölüm|department|doç\.|prof\.|dr\.)",
    re.IGNORECASE | re.MULTILINE,
)


def _render_probe_gray(page: pymupdf.Page, dpi: int = 150) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    return _normalize_background(gray, strength="standard")


def _has_display_title(gray: np.ndarray, dpi: int = 150) -> bool:
    """Detect an article/chapter display title: a line in the top 65% whose glyphs are >=1.6x body size."""
    h, w = gray.shape
    ink = (gray < 170).astype(np.uint8)
    n_lbl, labels, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_lbl <= 20:
        return False
    scale = dpi / 300.0
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    ws = stats[1:, cv2.CC_STAT_WIDTH]
    areas = stats[1:, cv2.CC_STAT_AREA]
    glyph = (areas >= max(6, int(12 * scale * scale))) & (hs <= h * 0.06) & (ws <= w * 0.12)
    if int(glyph.sum()) < 40:
        return False
    body_h = float(np.median(hs[glyph]))
    gmask = np.zeros_like(ink)
    gids = np.where(glyph)[0] + 1
    keep = np.zeros(n_lbl, dtype=bool)
    keep[gids] = True
    gmask[keep[labels]] = 1
    kx = max(3, int(round(body_h * 1.6)) | 1)
    lines = cv2.dilate(gmask, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    n_ln, ln_lbl, ln_stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    cys = np.clip(cents[gids, 1].astype(int), 0, h - 1)
    cxs = np.clip(cents[gids, 0].astype(int), 0, w - 1)
    line_of = ln_lbl[cys, cxs]
    for li in range(1, n_ln):
        lx, ly, lw, lh, _ = ln_stats[li]
        if ly > h * 0.65 or lw < w * 0.15:
            continue
        members = gids[line_of == li]
        if members.size < 5:
            continue
        if float(np.median(stats[members, cv2.CC_STAT_HEIGHT])) >= body_h * 1.6:
            return True
    return False


def _citation_line_share(text: str) -> Tuple[float, int]:
    lines = [ln for ln in text.splitlines() if len(ln.strip()) >= 12]
    if not lines:
        return 0.0, 0
    hits = sum(1 for ln in lines if _is_citation_line(ln))
    return hits / len(lines), hits


def detect_adjacent_article_orphans(
    doc: pymupdf.Document,
    start_idx: int = 0,
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
) -> List[Dict[str, Any]]:
    """Detect lone leading/trailing pages that belong to an ADJACENT journal article.

    Leading orphan: the page right before the main article's title page is the tail of another
    article's bibliography (e.g. 'p. 100 Pierre Durand ... MARCHAND, Louis ... 1986.' directly
    before 'p. 101 Toplumsal Mekân Olarak Mahalle ve Apartman / Deniz Örnek**').
    Trailing orphan: the final page opens a NEW article (display title + flagged byline/affiliation).
    Journal-issue cover TOCs (page ranges such as '101-127') are covers, never orphans.
    Returns [{'page': 1-based, 'position': 'leading'|'trailing', 'reason': str}].
    """
    n = len(doc)
    if n - start_idx < 4:
        return []

    cache: Dict[int, Tuple[str, np.ndarray]] = {}

    def probe(idx: int) -> Tuple[str, np.ndarray]:
        if idx not in cache:
            page = doc[idx]
            gray = _render_probe_gray(page)
            txt = page.get_text("text")
            if len(txt.strip()) < 80 and ocr_fn is not None:
                txt = ocr_fn(gray)
            cache[idx] = (txt or "", gray)
        return cache[idx]

    def issue_toc_like(text: str) -> bool:
        ranges = 0
        for ln in text.splitlines():
            m = re.search(r"(?:^|\s)[\(\[]?(\d{1,4})\s*[-–—]\s*(\d{1,4})[\)\]]?\s*$", ln.strip())
            if m and not (1850 <= int(m.group(1)) <= 2035):
                ranges += 1
        return ranges >= 4

    def start_signals(idx: int) -> Tuple[int, List[str]]:
        text, gray = probe(idx)
        score = 0
        why: List[str] = []
        if _has_display_title(gray):
            score += 2
            why.append("display title")
        if _BYLINE_RE.search(text):
            score += 1
            why.append("author byline*")
        if _AFFIL_FOOTNOTE_RE.search(text):
            score += 1
            why.append("affiliation footnote")
        if _ABSTRACT_KW_RE.search(text):
            score += 1
            why.append("abstract/keywords")
        return score, why

    # Prefetch every page the checks below may look at; scan-only pages are OCR'd concurrently
    wanted = sorted({*range(start_idx, min(n, start_idx + 4)), n - 1})
    pending: Dict[int, np.ndarray] = {}
    for idx in wanted:
        gray = _render_probe_gray(doc[idx])
        txt = doc[idx].get_text("text")
        if len(txt.strip()) < 80 and ocr_fn is not None:
            pending[idx] = gray
        else:
            cache[idx] = (txt or "", gray)
    if pending:
        with ThreadPoolExecutor(max_workers=min(len(pending), os.cpu_count() or 4)) as pool:
            for idx, txt in zip(pending, pool.map(ocr_fn, pending.values())):
                cache[idx] = (txt or "", pending[idx])

    orphans: List[Dict[str, Any]] = []

    # Leading side: locate the main article's title page within the first 4 pages
    main_start: Optional[int] = None
    for idx in range(start_idx, min(n, start_idx + 4)):
        text, _ = probe(idx)
        if issue_toc_like(text):
            continue
        score, why = start_signals(idx)
        if score >= 3 or (score >= 2 and "display title" in why):
            main_start = idx
            break

    if main_start is not None and main_start > start_idx:
        cand = main_start - 1
        text, _ = probe(cand)
        share, hits = _citation_line_share(text)
        cand_score, _ = start_signals(cand)
        if not issue_toc_like(text) and cand_score < 2 and share >= 0.35 and hits >= 4:
            orphans.append(
                {
                    "page": cand + 1,
                    "position": "leading",
                    "reason": f"Bibliography tail of the preceding article ({hits} citation lines) right before the main title page p.{main_start + 1}",
                }
            )

    # Trailing side: the last page opens a NEW article
    last = n - 1
    body_start = main_start if main_start is not None else start_idx
    if last - body_start >= 3:
        text, _ = probe(last)
        if not issue_toc_like(text):
            score, why = start_signals(last)
            flagged_author = ("author byline*" in why) or ("affiliation footnote" in why)
            if "display title" in why and flagged_author and score >= 3:
                orphans.append(
                    {
                        "page": last + 1,
                        "position": "trailing",
                        "reason": f"Opening page of the following article ({', '.join(why)})",
                    }
                )

    return orphans


def analyze_pdf_for_auto_settings(pdf_path: Path) -> Dict[str, Any]:
    """Inspect Page 1 + 5-8 representative interior pages and enable each restoration filter conditionally."""
    pdf_path = Path(pdf_path).resolve()
    sample_dpi = 150

    with tempfile.TemporaryDirectory(prefix="apc_diag_") as tmp_d, ThreadPoolExecutor(
        max_workers=max(2, min(7, os.cpu_count() or 4))
    ) as probe_pool:
        working_pdf, is_restricted = unlock_pdf_if_needed(pdf_path, Path(tmp_d))
        doc = pymupdf.open(str(working_pdf))
        try:
            page_count = len(doc)
            if page_count == 0:
                default_s = CleaningSettings()
                return {
                    "settings": default_s.model_dump(),
                    "analysis": {
                        "sampled_pages": [],
                        "summary_badges": ["Empty PDF"],
                        "reasons": ["Empty PDF — default settings applied"],
                    },
                }

            # 1. Database Cover Detection on Page 1 (JSTOR / ProQuest / Archive.org)
            db_cover = detect_database_cover(doc, quick_ocr_fn=_quick_tesseract_probe)

            # 2. Born-Digital Guard (ignoring Page 1 if Page 1 is a database cover)
            splash_set = {int(pg) for pg in db_cover["pages"]}
            leading_splash = 0
            while (leading_splash + 1) in splash_set:
                leading_splash += 1
            is_born_digital = detect_born_digital(doc, skip_page1=bool(db_cover["detected"]))

            # 3. Aspect Ratio & 2-Up Spread Check across ALL pages
            wide_total = 0
            wide_non_cover = 0
            start_check = min(leading_splash, page_count - 1)
            p1_rect = doc[start_check].rect if start_check < page_count else doc[0].rect
            p1_is_portrait = p1_rect.width <= p1_rect.height * 1.1

            for idx in range(start_check, page_count):
                r = doc[idx].rect
                if r.width > r.height * 1.1:
                    wide_total += 1
                    if idx > start_check:
                        wide_non_cover += 1

            eff_pages = max(1, page_count - start_check)
            non_cover_count = max(1, eff_pages - 1) if eff_pages > 1 else 1
            wide_ratio = (wide_non_cover / non_cover_count) if eff_pages > 1 else (1.0 if wide_total else 0.0)
            split_2up = (not is_born_digital) and ((wide_ratio >= 0.30) or (eff_pages <= 3 and wide_total >= 1))

            # 4. Select Page 1 + 5-7 representative interior pages (up to 8 pages total)
            if page_count <= 8:
                sample_pages = list(range(1, page_count + 1))
            else:
                interior_fracs = [0.12, 0.26, 0.42, 0.58, 0.74, 0.88, 0.96]
                cands = [1] + [max(2, min(page_count, int(round(page_count * f)))) for f in interior_fracs]
                sample_pages = sorted(set(cands))[:8]

            # 4a. Start orientation probes for the first scanned samples in the background
            orientation_jobs: Dict[int, Any] = {}
            sample_rgbs: Dict[int, np.ndarray] = {}
            if not is_born_digital:
                eligible = [sp for sp in sample_pages if not (sp in splash_set and page_count >= 2)]
                for sp in eligible[:5]:
                    pix = doc[sp - 1].get_pixmap(dpi=sample_dpi, colorspace=pymupdf.csRGB, alpha=False)
                    sample_rgbs[sp] = _pixmap_to_rgb(pix)
                    del pix
                    orientation_jobs[sp] = probe_pool.submit(
                        detect_page_orientation_cw, cv2.cvtColor(sample_rgbs[sp], cv2.COLOR_RGB2GRAY)
                    )

            # 4b. Adjacent-Article Orphan Detection (lone bibliography tail / next-article opener)
            try:
                orphan_pages = detect_adjacent_article_orphans(
                    doc, start_idx=start_check, ocr_fn=_quick_tesseract_probe
                )
            except Exception:
                orphan_pages = []
            orphan_page_nums = {int(o["page"]) for o in orphan_pages}

            # 5. Extract existing text-layer sample (ignoring JSTOR cover & orphan text so it doesn't bias language!)
            text_chunks: List[str] = []
            for idx in range(start_check, min(page_count, start_check + 12)):
                if (idx + 1) in orphan_page_nums:
                    continue
                t = doc[idx].get_text("text").strip()
                if len(t) >= 20:
                    text_chunks.append(t)
            existing_text = "\n".join(text_chunks)

            # Pre-populate automatic Page Labels & TOC immediately when text layer or existing TOC exists
            pre_label_rules: List[PageLabelRule] = []
            pre_bookmarks_text = ""
            pre_toc_count = 0
            if is_born_digital or len(existing_text) >= 120 or len(doc.get_toc()) >= 1:
                pre_label_rules = detect_automatic_page_labels(doc, has_cover_page1=False)
                lbl_lookup: Dict[str, int] = {}
                for i, r in enumerate(pre_label_rules):
                    if r.style == "D":
                        end_p = pre_label_rules[i + 1].start_page - 1 if i + 1 < len(pre_label_rules) else page_count
                        for pp in range(r.start_page, end_p + 1):
                            lbl_lookup[str(r.first_pagenum + (pp - r.start_page))] = pp
                src_toc = doc.get_toc()
                pre_toc, _ = build_automatic_toc(doc, label_to_page=lbl_lookup, remapped_source_toc=src_toc)
                if pre_toc:
                    pre_toc_count = len(pre_toc)
                    pre_bookmarks_text = format_toc_as_bookmarks_text(pre_toc)

            # Fast path if Born-Digital: skip destructive raster defect scans
            if is_born_digital:
                detected_langs = (
                    select_strict_ocr_languages(existing_text)[0]
                    or _detect_languages_from_text(existing_text)
                    or ["tur", "eng"]
                )
                detected_langs = strict_latin_ocr_languages(detected_langs)
                excluded_init = sorted(splash_set) if page_count >= 2 else []
                excluded_init = sorted(set(excluded_init) | orphan_page_nums)
                blank_mode = "drop" if eff_pages < 40 else "keep_white"

                badges = ["Born-Digital (Vector Preserved)"]
                reasons = ["Crisp native vector text without full-page scan rasters → Rasterization & Re-OCR skipped"]
                if is_restricted:
                    badges.append("PDF Restrictions Detected")
                    reasons.append("Owner/copy restrictions detected → Auto-decrypt via qpdf")
                if splash_set:
                    badges.append(f"Splash Pages Detected ({', '.join(sorted(set(db_cover['providers'].values())))})")
                    reasons.append(f"Digitisation splash pages {sorted(splash_set)} → Auto-marked for removal")
                for o in orphan_pages:
                    badges.append(f"Adjacent Article p.{o['page']} Excluded")
                    reasons.append(f"p.{o['page']}: {o['reason']} → Auto-excluded (one-click restore)")
                if pre_toc_count > 0:
                    badges.append(f"Auto-TOC ({pre_toc_count} entries)")
                badges.append("Auto Page Labels")

                auto_s = CleaningSettings(
                    mode="auto_detect",
                    born_digital_passthrough=True,
                    remove_database_cover=True,
                    split_2up=False,
                    preserve_cover=False,
                    keep_page1_color=False,
                    blank_page_mode=blank_mode,
                    ocr_languages=detected_langs,
                    excluded_pages=excluded_init,
                    auto_toc=True,
                    auto_page_labels=True,
                    bookmarks_text="",
                    page_label_rules=[],
                )
                return {
                    "settings": auto_s.model_dump(),
                    "analysis": {
                        "sampled_pages": sample_pages,
                        "born_digital": True,
                        "is_restricted": is_restricted,
                        "database_cover": db_cover,
                        "split_2up": False,
                        "rotated_pages_detected": [],
                        "highlighter_detected": False,
                        "faded_ink_detected": False,
                        "spine_curvature_detected": False,
                        "has_edge_stripes": False,
                        "bleed_through_detected": False,
                        "despeckle_enabled": False,
                        "max_detected_skew": 0.0,
                        "photo_pages_in_sample": 0,
                        "detected_languages": detected_langs,
                        "language_source": "text_layer",
                        "adjacent_article_pages": orphan_pages,
                        "pre_toc_count": pre_toc_count,
                        "preview_bookmarks_text": pre_bookmarks_text,
                        "summary_badges": badges,
                        "reasons": reasons,
                    },
                }

            bilevel_hits = [is_bilevel_scan_page(doc[sp - 1]) for sp in sample_pages]
            bilevel_scan = sum(bilevel_hits) > len(bilevel_hits) / 2

            # No usable text layer: OCR the two densest samples for language detection, in the background
            language_jobs: List[Any] = []
            if not select_strict_ocr_languages(existing_text)[0]:
                candidates = []
                for sp, sample in sample_rgbs.items():
                    if sp in orphan_page_nums:
                        continue
                    gray_s = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
                    frac = float(np.mean(gray_s < 150))
                    if 0.003 <= frac <= 0.45:
                        candidates.append((frac, gray_s))
                candidates.sort(key=lambda c: c[0], reverse=True)
                language_jobs = [
                    probe_pool.submit(lambda g: _quick_tesseract_probe(_normalize_background(g)), g)
                    for _, g in candidates[:3]
                ]

            # 6. Raster Diagnosis on Sampled Pages (for Scanned / Photocopy PDFs)
            edge_stripe_hits = 0
            highlighter_hits = 0
            faded_ink_hits = 0
            curvature_hits = 0
            bleed_hits = 0
            rotated_pages_found: List[Tuple[int, int]] = []
            paper_brightness_vals: List[float] = []
            illum_spread_vals: List[float] = []
            speck_counts: List[int] = []
            max_abs_skew = 0.0
            photo_gray_hits = 0
            photo_color_hits = 0
            color_cover_detected = False
            analyzed_halves = 0

            for sp in sample_pages:
                if sp in splash_set and page_count >= 2:
                    continue
                if sp in orphan_page_nums:
                    continue

                rgb = sample_rgbs.pop(sp, None)
                if rgb is None:
                    pix = doc[sp - 1].get_pixmap(dpi=sample_dpi, colorspace=pymupdf.csRGB, alpha=False)
                    rgb = _pixmap_to_rgb(pix)
                    del pix

                is_first_kept = sp == leading_splash + 1
                # Orientation check on up to 4 sampled pages
                rot_cw = 0
                if len(rotated_pages_found) < 4 and sp in orientation_jobs:
                    rot_cw = orientation_jobs[sp].result()
                    if rot_cw != 0:
                        rotated_pages_found.append((sp, rot_cw))
                        rgb = rotate_orthogonal_cw(rgb, rot_cw)

                h, w = rgb.shape[:2]
                if split_2up and not (is_first_kept and p1_is_portrait) and (w > h * 1.1):
                    gutter_x = _detect_gutter_x(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
                    halves = [rgb[:, :gutter_x].copy(), rgb[:, gutter_x:].copy()]
                else:
                    halves = [rgb]

                for half_idx, h_rgb in enumerate(halves):
                    gray = cv2.cvtColor(h_rgb, cv2.COLOR_RGB2GRAY)

                    if is_first_kept and half_idx == 0 and p1_is_portrait:
                        c_norm = _normalize_background(gray, strength="mild")
                        if _detect_photo_or_color(c_norm, h_rgb, dpi=sample_dpi) == "photo_color":
                            # Confirm it's a real color cover, not just a yellow highlighter mark on page 1!
                            if not detect_highlighter_presence(h_rgb, dpi=sample_dpi):
                                color_cover_detected = True
                        if split_2up and eff_pages > 1:
                            continue

                    analyzed_halves += 1
                    has_edges, paper_b, illum_s = _measure_dark_edges_and_paper(gray, dpi=sample_dpi)
                    if has_edges:
                        edge_stripe_hits += 1
                    paper_brightness_vals.append(paper_b)
                    illum_spread_vals.append(illum_s)

                    edge_clean_gray, edge_clean_rgb = _neutralize_edge_stripes_and_borders(
                        gray, h_rgb, dpi=sample_dpi
                    )

                    if edge_clean_rgb is not None and detect_highlighter_presence(edge_clean_rgb, dpi=sample_dpi):
                        highlighter_hits += 1
                        edge_clean_gray, edge_clean_rgb = neutralize_highlighter_tint(
                            edge_clean_rgb, edge_clean_gray, dpi=sample_dpi
                        )

                    norm_gray = _normalize_background(edge_clean_gray, strength="standard")
                    speck_counts.append(_count_isolated_specks(norm_gray, dpi=sample_dpi))

                    angle = _estimate_skew_angle(norm_gray, max_angle=6.0)
                    if abs(angle) > max_abs_skew:
                        max_abs_skew = abs(angle)

                    if abs(angle) >= 0.2:
                        norm_eval = _rotate_image(norm_gray, angle)
                        rgb_eval = _rotate_image(edge_clean_rgb, angle) if edge_clean_rgb is not None else None
                    else:
                        norm_eval = norm_gray
                        rgb_eval = edge_clean_rgb

                    _, _, has_curve = detect_and_dewarp_spine(
                        norm_eval, None, dpi=sample_dpi, apply_dewarp=False
                    )
                    if has_curve:
                        curvature_hits += 1

                    if detect_bleed_or_watermarks(norm_eval, dpi=sample_dpi):
                        bleed_hits += 1

                    if detect_faded_ink(norm_eval):
                        faded_ink_hits += 1

                    kind = _detect_photo_or_color(norm_eval, rgb_eval, dpi=sample_dpi)
                    if kind == "photo_color":
                        photo_color_hits += 1
                    elif kind == "photo_gray":
                        photo_gray_hits += 1

        finally:
            doc.close()

    # 7. Synthesize Strictly Conditional Settings
    avg_paper = float(np.median(paper_brightness_vals)) if paper_brightness_vals else 240.0
    max_illum_spread = float(max(illum_spread_vals)) if illum_spread_vals else 0.0
    avg_specks = float(np.mean(speck_counts)) if speck_counts else 0.0
    max_specks = int(max(speck_counts)) if speck_counts else 0

    has_edge_stripes = edge_stripe_hits > 0
    has_highlighter = highlighter_hits > 0
    has_faded_ink = faded_ink_hits > 0
    has_curvature = curvature_hits > 0
    has_bleed = bleed_hits > 0
    has_rotation = len(rotated_pages_found) > 0
    photo_hits_total = photo_gray_hits + photo_color_hits

    if avg_paper < 218.0 or max_illum_spread > 26.0 or has_edge_stripes:
        bg_strength = "strong"
    elif avg_paper < 240.0 or max_illum_spread > 12.0:
        bg_strength = "standard"
    else:
        bg_strength = "mild"

    gentle_despeckle = (avg_specks >= 12.0) or (max_specks >= 20)
    if bilevel_scan:
        # 1-bit sources carry no grey levels: faded-ink / bleed filters can only damage glyphs
        has_faded_ink = False
        has_bleed = False
    deskew_max_angle = 6.0 if max_abs_skew >= 2.5 else 3.0
    threshold = 180 if (bg_strength == "strong" and avg_paper < 218.0) else 185

    quality_mode = "print_ready"  # publisher-grade smooth 8-bit grayscale; Compact 1-Bit is an explicit choice

    est_final_pages = eff_pages * (2 if split_2up else 1)
    blank_page_mode = "drop" if est_final_pages < 40 else "keep_white"

    # Strict Latin-script Language Auto-Detection from BODY prose (citation lines ignored):
    # 'tur' alone if >95% Turkish body prose, else e.g. 'tur+eng'. Probe 2 best pages when no text layer.
    detected_langs, lang_shares = select_strict_ocr_languages(existing_text)
    lang_source = "text_layer" if detected_langs else "ambiguous_default"

    if not detected_langs and language_jobs:
        probe_texts = [job.result() for job in language_jobs]
        detected_langs, lang_shares = select_strict_ocr_languages("\n".join(probe_texts))
        if not detected_langs:
            detected_langs = _detect_languages_from_text("\n".join(probe_texts))
        if detected_langs:
            lang_source = "quick_ocr"

    if not detected_langs:
        detected_langs = ["tur", "eng"]
        lang_source = "ambiguous_default"
    detected_langs = strict_latin_ocr_languages(detected_langs)

    preserve_cover_final = bool((eff_pages >= 2) and p1_is_portrait and (split_2up or color_cover_detected) and not db_cover["detected"])
    excluded_init = sorted(splash_set) if page_count >= 2 else []
    excluded_init = sorted(set(excluded_init) | orphan_page_nums)

    # Build concise summary badges & detailed reasons
    badges: List[str] = ["Scanned Book" if est_final_pages >= 40 else "Scanned Article"]
    reasons: List[str] = []

    if is_restricted:
        badges.append("PDF Unlock")
        reasons.append("Owner/copy restrictions detected → Auto-decrypt via qpdf")
    if splash_set:
        badges.append(f"Splash Pages Auto-Excluded ({', '.join(sorted(set(db_cover['providers'].values())))})")
        reasons.append(f"Digitisation splash pages {sorted(splash_set)} → Auto-marked for removal")
    for o in orphan_pages:
        badges.append(f"Adjacent Article p.{o['page']} Excluded")
        reasons.append(f"p.{o['page']}: {o['reason']} → Auto-excluded (one-click restore)")
    if split_2up:
        badges.append("2-Up Spread")
        reasons.append(f"Landscape 2-up spreads ({wide_total}/{eff_pages} pg) → Dynamic Gutter Split ON")
    if has_rotation:
        degs = sorted(set(d for _, d in rotated_pages_found))
        badges.append(f"Auto-Rotate {'/'.join(str(d) + '°' for d in degs)}")
        reasons.append(f"Rotated pages detected ({rotated_pages_found}) → Upright Orientation Fix ON")

    active_filters = []
    if has_highlighter:
        active_filters.append("Highlighter")
        reasons.append("Colored highlighter strokes over text → Highlighter Neutralization ON")
    if has_bleed:
        active_filters.append("Bleed-Through")
        reasons.append("Faint bleed-through / watermark ghosting → Bleed & Mark Suppression ON")
    if has_faded_ink:
        active_filters.append("Faded Ink")
        reasons.append("Low-contrast / faded toner strokes → CLAHE Stroke Recovery ON")
    if has_curvature:
        active_filters.append("Spine Dewarp")
        reasons.append("Curved inner-spine text baselines → Vertical Baseline Dewarping ON")
    if has_edge_stripes:
        active_filters.append("Border/Clip")
        reasons.append("Dark photocopy edge stripes / clips → Edge Neutralization ON")
    if gentle_despeckle:
        active_filters.append("Despeckle")
        reasons.append(f"Photocopy dust (~{max_specks} specks/pg) → Diacritic-Safe Despeckle ON")
    if active_filters:
        badges.append(" & ".join(active_filters[:2]) + (" +" if len(active_filters) > 2 else "") + " Cleanup")

    if bilevel_scan:
        reasons.append("1-bit source scan → smooth 400 DPI re-binarization (faded-ink / bleed filters OFF)")
    if max_abs_skew >= 0.4:
        reasons.append(f"Page skew measured ({max_abs_skew:.1f}°) → Deskew ±{deskew_max_angle:.0f}°")
    if photo_hits_total > 0 or color_cover_detected:
        badges.append("Hybrid Photo/Color")
        reasons.append("Photos/color plates detected → kept as grayscale/colour, never thresholded")
    badges.append("Print-Ready (Matbaa)")

    badges.append("Auto-TOC & Page Labels")
    lang_names = {"tur": "Turkish", "eng": "English", "fra": "French", "deu": "German"}
    badges.append(" + ".join(lang_names.get(l, l.upper()) for l in detected_langs))
    reasons.append(f"OCR Languages ({lang_source.replace('_', ' ')}) → {'+'.join(detected_langs)}")

    auto_settings = CleaningSettings(
        mode="auto_detect",
        born_digital_passthrough=False,
        remove_database_cover=True,
        fix_orientation=has_rotation,
        split_2up=split_2up,
        preserve_cover=preserve_cover_final,
        keep_page1_color=color_cover_detected,
        dpi=400 if bilevel_scan else 300,
        remove_highlighter=has_highlighter,
        recover_faded_ink=has_faded_ink,
        dewarp_spine_curvature=has_curvature,
        remove_edge_stripes=has_edge_stripes,
        suppress_bleed_and_marks=has_bleed,
        background_norm_strength=bg_strength,
        gentle_despeckle=gentle_despeckle,
        deskew_max_angle=deskew_max_angle,
        normalize_geometry=True,
        margin_note_safe=False,
        margin_style="book",
        quality_mode=quality_mode,
        threshold=threshold,
        blank_page_mode=blank_page_mode,
        ocr_languages=detected_langs,
        excluded_pages=excluded_init,
        auto_toc=True,
        auto_page_labels=True,
        bookmarks_text="",
        page_label_rules=[],
    )

    return {
        "settings": auto_settings.model_dump(),
        "analysis": {
            "sampled_pages": sample_pages,
            "analyzed_halves": analyzed_halves,
            "born_digital": False,
            "is_restricted": is_restricted,
            "database_cover": db_cover,
            "splash_pages": sorted(splash_set),
            "wide_spreads_found": wide_total,
            "split_2up": split_2up,
            "color_cover_detected": color_cover_detected,
            "rotated_pages_detected": [{"page": p, "rotate_cw": d} for p, d in rotated_pages_found],
            "highlighter_detected": has_highlighter,
            "faded_ink_detected": has_faded_ink,
            "spine_curvature_detected": has_curvature,
            "has_edge_stripes": has_edge_stripes,
            "bleed_through_detected": has_bleed,
            "paper_brightness": round(avg_paper, 1),
            "illumination_spread": round(max_illum_spread, 1),
            "bg_strength": bg_strength,
            "avg_speck_count": round(avg_specks, 1),
            "max_speck_count": max_specks,
            "despeckle_enabled": gentle_despeckle,
            "max_detected_skew": round(max_abs_skew, 2),
            "deskew_max_angle": deskew_max_angle,
            "photo_pages_in_sample": photo_hits_total,
            "quality_mode": quality_mode,
            "blank_page_mode": blank_page_mode,
            "language_source": lang_source,
            "detected_languages": detected_langs,
            "language_shares": lang_shares,
            "adjacent_article_pages": orphan_pages,
            "pre_toc_count": pre_toc_count,
            "summary_badges": badges,
            "reasons": reasons,
        },
    }
