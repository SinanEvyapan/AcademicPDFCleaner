"""Comprehensive end-to-end automated smoke test for AcademicPDFCleaner.app (v2.0).

Verifies:
  1. Automatic diagnosis & cleaning of a 2-up skewed French spread containing a printed
     Table of Contents page ('Table des matières') -> automatic clickable TOC + Page Labels.
  2. Automatic diagnosis & cleaning of a dirty, upside-down (180°) Turkish single-page
     photocopy with dark border stripe & clip, yellow highlighter stroke over text,
     faint watermark/bleed-through, faded ink paragraph, dust specks, and grayscale photo.
  3. Owner-restricted Born-Digital PDF with JSTOR boilerplate cover page + junk metadata +
     2-column hyphenated Turkish/English prose -> auto-unlock, Born-Digital vector guard,
     JSTOR cover auto-removal, Auto-TOC, Auto Page Labels, clean metadata + DOI,
     qpdf --linearize verification, and column-aware de-hyphenated .md export.
  4. Scanned 1989 Turkish journal offprint: adjacent-article orphan page (other author's bibliography
     tail) auto-excluded, tight 4 mm content-box crop with Page 1 cover edge safety (wide
     'W.Stölting-Richert' line), outer-margin dust/stripe cleanup, running-header separation,
     journal-issue cover TOC (pages 5-180) rejected -> Tier-2 ALL-CAPS Turkish bookmarks
     (KÜMELENME / DAYANIŞMA / SONUÇ / KAYNAKÇA), strict 'tur' OCR, header-free .md export.
  5. Unit checks: collinear dot runs & '*' footnote markers survive despeckle/binarization,
     outer-margin noise mask, gentle binarization ('semtlerinde', 'uygulamasıyla' read correctly),
     strict Latin-script OCR language selection.
  Plus: Post-OCR Health Report output & native AcademicPDFCleaner.app macOS bundle structure,
     Mach-O executable permissions, AppIcon.icns, Info.plist PDF drop types, port fallback,
     and pywebview Cocoa launcher readiness.
"""

from __future__ import annotations

import os
import re
import plistlib
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

os.environ["APC_DISABLE_NOTIFICATIONS"] = "1"

ROOT_DIR = Path(__file__).resolve().parent.parent


def _find_app_bundle() -> Optional[Path]:
    """The .app is built locally by install_mac.sh and git-ignored: use whichever copy is installed."""
    for cand in (ROOT_DIR / "AcademicPDFCleaner.app", Path("/Applications/AcademicPDFCleaner.app")):
        if cand.is_dir():
            return cand
    return None
sys.path.insert(0, str(ROOT_DIR))

from backend.desktop_main import extract_cli_pdf_paths, pick_available_port
from backend.engine import analyze_pdf_for_auto_settings, build_tool_env, check_environment, process_pdf
from backend.profiles import CleaningSettings


def _load_unicode_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/System/Library/Fonts/Supplemental/Verdana.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    raise RuntimeError("No macOS TrueType Unicode font found.")


def _rotate_rgb(arr: np.ndarray, angle_deg: float, fill=(232, 232, 232)) -> np.ndarray:
    h, w = arr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        arr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill
    )


def _save_images_as_pdf(images: list[tuple[np.ndarray, int]], out_pdf: Path) -> None:
    doc = pymupdf.open()
    with tempfile.TemporaryDirectory() as td:
        for idx, (arr, dpi) in enumerate(images):
            img_path = Path(td) / f"src_{idx}.png"
            Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")
            h, w = arr.shape[:2]
            page = doc.new_page(width=w * 72.0 / dpi, height=h * 72.0 / dpi)
            page.insert_image(page.rect, filename=str(img_path))
        doc.save(str(out_pdf))
    doc.close()


# ---------------------------------------------------------------------------
# Synthetic Test PDF Builders
# ---------------------------------------------------------------------------


def create_french_2up_with_printed_toc_pdf(out_pdf: Path) -> None:
    """3 source pages:
      - Source Page 1: Portrait color cover
      - Source Page 2: 2-up spread (Left = 'Table des matières', Right = Chapitre Premier p. 2)
      - Source Page 3: Skewed 2-up spread (Left = Section 1.1 p. 3, Right = Chapitre Deuxième p. 4)
    """
    dpi = 200
    f_title = _load_unicode_font(52)
    f_h = _load_unicode_font(38)
    f_body = _load_unicode_font(30)
    f_num = _load_unicode_font(28)

    # Source Page 1: Portrait Color Cover
    cw, ch = int(6.5 * dpi), int(9.2 * dpi)
    cover = Image.new("RGB", (cw, ch), (242, 236, 224))
    dc = ImageDraw.Draw(cover)
    dc.rectangle([80, 80, cw - 80, ch - 80], outline=(30, 70, 135), width=10)
    dc.rectangle([120, 140, cw - 120, 340], fill=(30, 70, 135))
    dc.text((175, 205), "HISTOIRE MODERNE", fill=(255, 255, 255), font=f_title)
    dc.text((210, 470), "Édition Critique Académique", fill=(28, 28, 28), font=f_h)

    # Source Page 2: 2-Up Spread (Left = Printed TOC, Right = Printed page 2)
    sw, sh = int(13.0 * dpi), int(9.2 * dpi)
    sp2 = Image.new("RGB", (sw, sh), (238, 236, 232))
    d2 = ImageDraw.Draw(sp2)

    d2.text((620, 95), "1", fill=(30, 30, 30), font=f_num)
    toc_lines = [
        (170, "Table des matières", f_h),
        (170, "Chapitre Premier: Les Idées ............ 2", f_body),
        (235, "1.1 Archives Nationales ............ 3", f_body),
        (170, "Chapitre Deuxième: Réflexions .......... 4", f_body),
    ]
    y = 210
    for x, txt, fnt in toc_lines:
        d2.text((x, y), txt, fill=(20, 20, 20), font=fnt)
        y += 84

    # Right half of Spread 2 (printed page 2)
    d2.text((1920, 95), "2", fill=(30, 30, 30), font=f_num)
    right2 = [
        "Chapitre Premier: Les Idées",
        "",
        "L'étude historique révèle une évolution",
        "profonde des institutions européennes.",
        "Les chercheurs analysent la société",
        "française avec une méthode rigoureuse.",
    ]
    y = 210
    for i, ln in enumerate(right2):
        d2.text((1450, y), ln, fill=(22, 22, 22), font=f_h if i == 0 else f_body)
        y += 68

    # Source Page 3: Skewed 2-Up Spread (Left = printed page 3, Right = printed page 4)
    sp3 = Image.new("RGB", (sw, sh), (236, 234, 229))
    d3 = ImageDraw.Draw(sp3)
    d3.text((620, 95), "3", fill=(30, 30, 30), font=f_num)
    left3 = [
        "1.1 Archives Nationales",
        "",
        "Les archives nationales conservent des",
        "mémoires détaillés sur l'éducation et",
        "les débats scientifiques d'aujourd'hui.",
    ]
    y = 210
    for i, ln in enumerate(left3):
        d3.text((170, y), ln, fill=(22, 22, 22), font=f_h if i == 0 else f_body)
        y += 68

    d3.text((1920, 95), "4", fill=(30, 30, 30), font=f_num)
    right3 = [
        "Chapitre Deuxième: Réflexions",
        "",
        "À l'époque contemporaine, la bibliothèque",
        "universitaire présente une synthèse claire",
        "des témoignages précieux de l'histoire.",
    ]
    y = 210
    for i, ln in enumerate(right3):
        d3.text((1450, y), ln, fill=(22, 22, 22), font=f_h if i == 0 else f_body)
        y += 68

    arr3 = _rotate_rgb(np.array(sp3, dtype=np.uint8), 2.1, fill=(236, 234, 229))

    _save_images_as_pdf(
        [
            (np.array(cover, dtype=np.uint8), dpi),
            (np.array(sp2, dtype=np.uint8), dpi),
            (arr3, dpi),
        ],
        out_pdf,
    )


def create_dirty_upside_down_turkish_photocopy_pdf(out_pdf: Path) -> None:
    """2 single-page photocopy scans:
      - Page 1: Upside-down (180°), skewed (-3.6°), thick dark border stripe + binder clip,
        bright yellow highlighter over Turkish text, faint watermark/bleed-through,
        faded low-toner ink lines, photocopy dust specks, and a grayscale photo block.
      - Page 2: Faded ink continuation page with journal page number 246 (page 1 has 245).
    """
    dpi = 200
    w, h = int(8.27 * dpi), int(11.69 * dpi)
    f_h = _load_unicode_font(40)
    f_b = _load_unicode_font(31)
    f_wm = _load_unicode_font(74)

    img = Image.new("RGB", (w, h), (206, 206, 206))
    draw = ImageDraw.Draw(img)

    # Printed running page number 245
    draw.text((w // 2 - 25, 88), "245", fill=(30, 30, 30), font=f_b)

    # Faint background bleed-through / archive watermark patch
    draw.rectangle([250, 740, 1380, 990], fill=(182, 182, 182))
    draw.text((310, 810), "ARSIV KOPYASI", fill=(172, 172, 172), font=f_wm)

    # Translucent yellow highlighter band BEFORE/OVER text line 3
    # Paint vivid yellow highlighter box at y=365..422, then multiply dark text onto it
    arr = np.array(img, dtype=np.uint8)
    arr[364:422, 255:1320] = np.array([246, 238, 62], dtype=np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    lines_dark = [
        "BÖLÜM 1: TÜRKÇE ARAŞTIRMA METNİ",
        "İstanbul Üniversitesi kütüphanesinde bulunan",
        "çağdaş kaynaklar ve özgün incelemeler",  # <- sits directly on yellow highlighter!
        "öğrenciler için büyük önem taşımaktadır.",
        "Özel karakter testi: ğşçöüıİ âîû ve 12.75",
    ]
    y = 210
    for i, line in enumerate(lines_dark):
        # Under yellow highlighter, black ink absorbs all channels -> dark (24, 22, 8)
        ink_col = (24, 22, 8) if i == 2 else (26, 26, 26)
        draw.text((265, y), line, fill=ink_col, font=f_h if i == 0 else f_b)
        y += 78

    # Faded low-toner paragraph (light grey strokes 122,122,122)
    faded_lines = [
        "Ağaçların gölgesinde yürüyen araştırmacı,",
        "şehrin geçmişini ve kültürünü değerlendirdi.",
    ]
    y = 630
    for line in faded_lines:
        draw.text((265, y), line, fill=(122, 122, 122), font=f_b)
        y += 72

    arr = np.array(img, dtype=np.uint8)

    # Shaded grayscale photograph block in lower half
    py0, py1, px0, px1 = 1060, 1520, 330, 1190
    yy, xx = np.mgrid[0 : (py1 - py0), 0 : (px1 - px0)]
    photo = 125 + 45 * np.sin(xx / 44.0) * np.cos(yy / 36.0) + 25 * np.cos((xx + yy) / 58.0)
    photo_u8 = np.clip(photo, 60, 195).astype(np.uint8)
    arr[py0:py1, px0:px1] = np.stack([photo_u8, photo_u8, photo_u8], axis=-1)

    # Skew -3.6°
    arr = _rotate_rgb(arr, -3.6, fill=(206, 206, 206))

    # Thick dark photocopy border stripe + rounded scanner finger/clip on right edge
    arr[:, :72] = 20
    cv2.circle(arr, (w - 15, 700), 85, (25, 25, 25), -1)

    # Photocopy dust specks in open whitespace
    rng = np.random.default_rng(7)
    for _ in range(95):
        sx = int(rng.integers(140, w - 130))
        sy = int(rng.integers(135, 195))
        arr[sy : sy + 3, sx : sx + 3] = 22

    # Flip Page 1 completely UPSIDE-DOWN (180°)!
    arr_upside_down = cv2.rotate(arr, cv2.ROTATE_180)

    # Page 2: Faded toner page so detect_faded_ink also sees low-toner contrast cleanly
    img2 = Image.new("RGB", (w, h), (225, 225, 225))
    d2 = ImageDraw.Draw(img2)
    d2.text((w // 2 - 25, 88), "246", fill=(118, 118, 118), font=f_b)
    lines2 = [
        "BÖLÜM 2: SONUÇ VE DEĞERLENDİRME",
        "Çalışmanın ikinci bölümünde elde edilen",
        "veriler karşılaştırmalı olarak sunulmuştur.",
        "Özellikle arşiv belgelerinin dijitalleştirilmesi",
        "akademik araştırmalar açısından kritiktir.",
    ]
    y = 220
    for i, ln in enumerate(lines2):
        d2.text((260, y), ln, fill=(128, 128, 128), font=f_h if i == 0 else f_b)
        y += 78
    arr2 = np.array(img2, dtype=np.uint8)

    _save_images_as_pdf([(arr_upside_down, dpi), (arr2, dpi)], out_pdf)


def create_restricted_born_digital_jstor_2col_pdf(out_pdf: Path) -> None:
    """Create a 3-page native vector PDF with:
      - Junk scanner title ('Scanner_0014.pdf')
      - Page 1: JSTOR boilerplate terms-and-conditions cover sheet
      - Page 2 & 3: 2-column native vector academic article (printed p. 101 & 102, DOI,
        structural headings, repetitive running header, and hyphenated words across line wraps)
      - Encrypted with qpdf owner restrictions (--extract=n)
    """
    raw_pdf = out_pdf.parent / "raw_born_digital.pdf"
    doc = pymupdf.open()

    # Page 1: JSTOR Cover
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (72, 120),
        "Downloaded from https://www.jstor.org\n\n"
        "Your use of the JSTOR archive indicates your acceptance of the Terms and Conditions of Use,\n"
        "available at https://about.jstor.org/terms.\n"
        "JSTOR is a not-for-profit service that helps scholars, researchers, and students.",
        fontsize=12,
    )

    # Page 2: 2-Column Article Start (printed page 101)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((240, 42), "JOURNAL OF SOCIAL RESEARCH", fontsize=9)
    p2.insert_text((520, 42), "101", fontsize=10)
    p2.insert_text((72, 95), "Modern Academic Archives and Digital Restoration", fontsize=18)
    p2.insert_text((72, 122), "DOI: 10.1234/apc.2026.99", fontsize=10)

    # Left Column (x = 72..275)
    p2.insert_textbox(
        pymupdf.Rect(72, 160, 278, 300),
        "1. Introduction\n",
        fontsize=13,
    )
    p2.insert_textbox(
        pymupdf.Rect(72, 195, 278, 520),
        "Contemporary university libraries preserve his-\ntorical collections for open scholarship and\nsoci-\nology students across Europe.",
        fontsize=11,
    )

    # Right Column (x = 315..525)
    p2.insert_textbox(
        pymupdf.Rect(315, 160, 525, 300),
        "2. Methodology\n",
        fontsize=13,
    )
    p2.insert_textbox(
        pymupdf.Rect(315, 195, 525, 520),
        "Automated document restoration verifies method-\nological accuracy without degrading vector\ntypography in born-digital journals.",
        fontsize=11,
    )

    # Page 3: Continuation (printed page 102)
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((240, 42), "JOURNAL OF SOCIAL RESEARCH", fontsize=9)
    p3.insert_text((520, 42), "102", fontsize=10)
    p3.insert_textbox(
        pymupdf.Rect(72, 100, 278, 200),
        "3. Conclusion\n",
        fontsize=13,
    )
    p3.insert_textbox(
        pymupdf.Rect(72, 135, 278, 420),
        "These findings confirm fast linearized viewing\nand clean structured Markdown output.",
        fontsize=11,
    )

    doc.set_metadata({"title": "Scanner_0014.pdf", "author": "Untitled"})
    doc.save(str(raw_pdf))
    doc.close()

    # Apply owner restriction encryption via qpdf
    env = build_tool_env()
    qpdf_bin = check_environment()["tools"]["qpdf"]
    subprocess.run(
        [
            qpdf_bin,
            "--encrypt",
            "",
            "owner_secret_123",
            "256",
            "--extract=n",
            "--modify=none",
            "--",
            str(raw_pdf),
            str(out_pdf),
        ],
        env=env,
        check=True,
    )
    raw_pdf.unlink(missing_ok=True)


OFFPRINT_DPI = 200
OFFPRINT_TEXT_X0 = 330   # compact article text block (px @ 200 dpi) on an oversized A4 scan
OFFPRINT_TEXT_X1 = 1330  # -> ~127 mm wide text measure inside a 210 mm wide scan


def _draw_lines(draw: ImageDraw.ImageDraw, x: int, y: int, lines: list[str], font, step: int, fill=(24, 24, 24)) -> int:
    for ln in lines:
        if ln:
            draw.text((x, y), ln, fill=fill, font=font)
        y += step
    return y


def create_turkish_journal_offprint_pdf(out_pdf: Path) -> None:
    """Scanned 1989 Turkish journal offprint mimicking a real library photocopy (6 A4 scans @ 200 dpi):

      - p.1  Journal-ISSUE cover TOC listing 8 articles spanning pages 5-180 (one '101-127' is ours),
             including a very WIDE 'W.Stölting-Richert ... 155-161' line reaching close to the edges.
      - p.2  ADJACENT-ARTICLE orphan: printed p.100 'Pierre Durand' bibliography tail (other author).
      - p.3  Main article title page (p.101): display title, 'Deniz Örnek**' byline, KÜMELENME heading,
             '*' / '**' footnotes.
      - p.4  p.102 running header '102  Deniz Örnek', DAYANIŞMA heading.
      - p.5  p.103 running header 'Mahalle ve Apartman  103', SONUÇ heading.
      - p.6  p.104 running header, KAYNAKÇA with English-titled citations.
    Every scan carries outer-margin dust specks and a dark vertical gutter/edge stripe.
    """
    dpi = OFFPRINT_DPI
    w, h = int(8.27 * dpi), int(11.69 * dpi)
    f_title = _load_unicode_font(54)
    f_head = _load_unicode_font(30)
    f_body = _load_unicode_font(27)
    f_small = _load_unicode_font(21)
    x0 = OFFPRINT_TEXT_X0
    x1 = OFFPRINT_TEXT_X1
    rng = np.random.default_rng(11)

    body_a = [
        "Mahalle ve apartmanın genel konut tipi gerekse konut",
        "çevresi düzeyinde birbirlerine benzemedikleri yalnızca",
        "ampirik ve kuramsal çalışmaların bulgularıyla ortaya",
        "koyulmuştur. Bu yazıda kent semtlerinde yaşayan ailelerin",
        "ilişkileri ve komşuluk düzeyleri karşılaştırılmaktadır.",
        "Ailelerin büyük bölümü akrabalarıyla aynı mahallede",
        "oturmakta ve dayanışma ağlarını sürdürmektedir.",
    ]
    body_b = [
        "Kümelenme olgusunun daha çarpıcı yönü göçmenlerin",
        "birbirlerine yakın semtlerde oturmasıdır. Ankara'da",
        "yapılan araştırmada köylülerin aynı sokakta toplandığı",
        "görülmüştür. Komşuluk ilişkileri gündelik yaşamın",
        "temel bir parçası olarak sürmektedir.",
    ]

    def page_canvas() -> Image.Image:
        return Image.new("RGB", (w, h), (236, 222, 184))  # yellowed 1980s offset paper

    def add_scan_noise(img: Image.Image) -> np.ndarray:
        arr = np.array(img, dtype=np.uint8)
        # Outer-margin photocopy dust specks (left/right/top/bottom margins only)
        for _ in range(70):
            side = int(rng.integers(0, 4))
            if side == 0:
                sx, sy = int(rng.integers(90, x0 - 80)), int(rng.integers(120, h - 120))
            elif side == 1:
                sx, sy = int(rng.integers(x1 + 160, w - 70)), int(rng.integers(120, h - 120))
            elif side == 2:
                sx, sy = int(rng.integers(120, w - 120)), int(rng.integers(40, 150))
            else:
                sx, sy = int(rng.integers(120, w - 120)), int(rng.integers(h - 170, h - 60))
            sz = int(rng.integers(3, 7))
            arr[sy : sy + sz, sx : sx + sz] = 30
        # Broken dark gutter/edge stripe in the left outer margin
        for yy in range(160, h - 160, 70):
            arr[yy : yy + 52, 120:124] = 25
        return arr

    pages: list[tuple[np.ndarray, int]] = []

    # ---- p.1 Journal issue cover TOC (pages 5-180 for the whole issue) ----
    img = page_canvas()
    d = ImageDraw.Draw(img)
    d.text((x0, 330), "46/47 YAZ-GÜZ 1989 / ÜÇ AYLIK DERGİ", fill=(24, 24, 24), font=f_head)
    issue_rows = [
        ("Ali Yıldız", "Osmanlı Hakimiyeti ve Kırsal Değişim", "5-39"),
        ("Zeynep Çelik", "Tanzimat ve Çağdaş Türkiye", "41-55"),
        ("A.Ece Arslan", "Türk Yapısal Uyum Programı", "57-82"),
        ("Pierre Durand", "Örgütler Neden Vardır?", "83-100"),
        ("Deniz Örnek", "Toplumsal Mekân Olarak Mahalle", "101-127"),
        ("H. Selin Demirtaş", "Modernleşme ve Siyasal İstikrar", "129-142"),
        ("Nedim Gürsel", "Ziya Gökalp'te Epik Söylem", "163-168"),
    ]
    y = 470
    for author, title, rng_txt in issue_rows:
        d.text((x0, y), author, fill=(24, 24, 24), font=f_body)
        d.text((x0 + 330, y), title, fill=(24, 24, 24), font=f_body)
        d.text((x1 + 40, y), rng_txt, fill=(24, 24, 24), font=f_body)
        y += 92
    # WIDE cover line reaching ~4 mm from both scan edges: must never be clipped
    d.text((40, y + 20), "W.Stölting-Richert  Çoğunluğun Sorunu-Azınlıklar Üzerine Bir Deneme  155-161", fill=(20, 20, 20), font=_load_unicode_font(38))
    pages.append((add_scan_noise(img), dpi))

    # ---- p.2 Adjacent-article orphan: bibliography tail of 'Pierre Durand' (printed p.100) ----
    img = page_canvas()
    d = ImageDraw.Draw(img)
    d.text((x0, 230), "100", fill=(24, 24, 24), font=f_small)
    d.text((x1 - 190, 230), "Pierre Durand", fill=(24, 24, 24), font=f_small)
    refs = [
        "WALRAS, Leon: Correspondence and Papers, Amsterdam, 1965.",
        "WARD, Benjamin: Comparative Economies, Berkeley, 1971.",
        "WEBER, Max: Social and Sample Organization, 1947.",
        "MARCHAND, Louis: Sample Structures, New York, 1975.",
        "MARCHAND, Louis: Sample Institutions, New York, 1985.",
        "MARCHAND, Louis: Sample Organization, New York, 1986.",
        "ARROW, Kenneth: The Limits of Organization, New York, 1974.",
        "COASE, Ronald: The Nature of the Firm, Economica, 1937.",
        "SIMON, Herbert: Administrative Behavior, New York, 1957.",
        "MARCH, James: Organizations, New York, Wiley, 1958.",
    ]
    _draw_lines(d, x0, 320, refs, f_small, 52)
    pages.append((add_scan_noise(img), dpi))

    # ---- p.3 Main article title page (printed p.101) ----
    img = page_canvas()
    d = ImageDraw.Draw(img)
    d.text((x1 - 60, 230), "101", fill=(24, 24, 24), font=f_small)
    d.text((x0, 330), "Toplumsal Mekân Olarak", fill=(18, 18, 18), font=f_title)
    d.text((x0, 400), "Mahalle ve Apartman*", fill=(18, 18, 18), font=f_title)
    d.text((x0, 510), "Deniz Örnek**", fill=(24, 24, 24), font=f_body)
    y = _draw_lines(d, x0, 760, body_a, f_body, 46)
    d.text((x0, y + 40), "KÜMELENME", fill=(20, 20, 20), font=f_head)
    y = _draw_lines(d, x0, y + 120, body_b, f_body, 46)
    d.line([(x0, y + 50), (x0 + 300, y + 50)], fill=(30, 30, 30), width=2)
    _draw_lines(
        d,
        x0,
        y + 70,
        [
            "* Bu yazı kent araştırması projesine dayanmaktadır.",
            "** Orta Doğu Teknik Üniversitesi, Sosyoloji Bölümü.",
        ],
        f_small,
        36,
    )
    pages.append((add_scan_noise(img), dpi))

    # ---- p.4 (printed p.102) ----
    img = page_canvas()
    d = ImageDraw.Draw(img)
    d.text((x0, 230), "102", fill=(24, 24, 24), font=f_small)
    d.text((x1 - 170, 230), "Deniz Örnek", fill=(24, 24, 24), font=f_small)
    y = _draw_lines(d, x0, 330, body_b + body_a[:4], f_body, 46)
    d.text((x0, y + 40), "DAYANIŞMA", fill=(20, 20, 20), font=f_head)
    _draw_lines(d, x0, y + 120, body_a + body_b[:3], f_body, 46)
    pages.append((add_scan_noise(img), dpi))

    # ---- p.5 (printed p.103) ----
    img = page_canvas()
    d = ImageDraw.Draw(img)
    d.text((x0, 230), "Toplumsal Mekân Olarak Mahalle ve Apartman", fill=(24, 24, 24), font=f_small)
    d.text((x1 - 60, 230), "103", fill=(24, 24, 24), font=f_small)
    y = _draw_lines(d, x0, 330, body_a + body_b, f_body, 46)
    d.text((x0, y + 40), "SONUÇ", fill=(20, 20, 20), font=f_head)
    _draw_lines(d, x0, y + 120, body_b + body_a[:3], f_body, 46)
    pages.append((add_scan_noise(img), dpi))

    # ---- p.6 (printed p.104) KAYNAKÇA ----
    img = page_canvas()
    d = ImageDraw.Draw(img)
    d.text((x0, 230), "104", fill=(24, 24, 24), font=f_small)
    d.text((x1 - 170, 230), "Deniz Örnek", fill=(24, 24, 24), font=f_small)
    y = _draw_lines(d, x0, 330, body_a, f_body, 46)
    d.text((x0, y + 40), "KAYNAKÇA", fill=(20, 20, 20), font=f_head)
    _draw_lines(
        d,
        x0,
        y + 120,
        [
            "Örnek, Deniz (1988), Kent Yaşamı, Örnek Dergi, 42.",
            "Kaya, Mehmet (1976), The Neighbourhood: Rural Migration and",
            "     Urbanization, Cambridge University Press.",
            "Aksoy, Ece (1973), Kıyı Kentinde Aile, Ankara.",
            "Hall, Robert (1969), Örnek Mahalle Bölgesi, İstanbul.",
        ],
        f_small,
        40,
    )
    pages.append((add_scan_noise(img), dpi))

    _save_images_as_pdf(pages, out_pdf)


def _ink_bbox(gray: np.ndarray, thresh: int = 160) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(gray < thresh)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _render_gray(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()


def run_unit_restoration_checks() -> None:
    """Fast deterministic checks of dot-run / footnote protection, outer-margin mask, binarization & languages."""
    from backend.engine import (
        _binarize_clean,
        _gentle_despeckle,
        _mask_outer_margin_noise,
        select_strict_ocr_languages,
        strict_latin_ocr_languages,
    )

    dpi = 300
    font = _load_unicode_font(40)

    # --- Horizontal dot runs ('...', TOC leaders, '...... (1984b)') survive despeckle; random dust dies ---
    img = Image.new("L", (2400, 900), 255)
    d = ImageDraw.Draw(img)
    d.text((100, 100), "Kaya", fill=0, font=font)
    d.text((1900, 100), "(1984b)", fill=0, font=font)
    arr = np.array(img, dtype=np.uint8)
    leader_y = 134
    leader_xs = list(range(500, 1820, 22))  # 60 dots far (>18px) from any glyph halo
    for lx in leader_xs:
        arr[leader_y : leader_y + 3, lx : lx + 3] = 0
    dust = [(300, 600), (800, 520), (1300, 700), (1750, 610), (2100, 760)]
    for sx, sy in dust:
        arr[sy : sy + 3, sx : sx + 3] = 0
    out = _gentle_despeckle(arr, dpi=dpi, threshold=182)
    kept_dots = sum(1 for lx in leader_xs if out[leader_y : leader_y + 3, lx : lx + 3].min() < 128)
    kept_dust = sum(1 for sx, sy in dust if out[sy : sy + 3, sx : sx + 3].min() < 128)
    print(f"Despeckle: leader dots kept {kept_dots}/{len(leader_xs)}, random dust kept {kept_dust}/{len(dust)}")
    assert kept_dots == len(leader_xs), "Collinear dot leaders were erased by despeckle"
    assert kept_dust == 0, "Isolated dust specks were not removed"

    # --- Faint dot runs & '*' footnote markers survive the halo filter of the gentle binarizer ---
    img = Image.new("L", (1600, 600), 255)
    d = ImageDraw.Draw(img)
    d.text((80, 80), "Örnek", fill=20, font=font)
    d.text((1400, 300), "*", fill=165, font=_load_unicode_font(44))
    arr = np.array(img, dtype=np.uint8)
    faint_dots = list(range(400, 1200, 24))
    for fx in faint_dots:
        arr[118:121, fx : fx + 3] = 168
    halos = [(300, 400), (700, 460), (1000, 380)]
    for hx, hy in halos:
        arr[hy : hy + 3, hx : hx + 3] = 170
    bil = _binarize_clean(arr, threshold=182, dpi=dpi)
    dots_ok = sum(1 for fx in faint_dots if bil[118:121, fx : fx + 3].min() == 0)
    halos_left = sum(1 for hx, hy in halos if bil[hy : hy + 3, hx : hx + 3].min() == 0)
    star_ink = int(np.count_nonzero(bil[290:360, 1395:1440] == 0))
    print(f"Binarize: faint leader dots kept {dots_ok}/{len(faint_dots)}, halos left {halos_left}, '*' ink px {star_ink}")
    assert dots_ok == len(faint_dots), "Faint dot run fractured by halo suppression"
    assert halos_left == 0, "Faint isolated halo blobs survived (false diacritic risk)"
    assert star_ink > 20, "Footnote '*' marker was erased"

    # --- Thin strokes stay continuous & haloes never become diacritics (real Tesseract read) ---
    env = build_tool_env()
    tess = check_environment()["tools"]["tesseract"]
    words_img = Image.new("L", (1500, 220), 250)
    d = ImageDraw.Draw(words_img)
    d.text((40, 60), "semtlerinde uygulamasıyla", fill=95, font=_load_unicode_font(54))
    w_arr = cv2.GaussianBlur(np.array(words_img, dtype=np.uint8), (0, 0), 1.1)
    # Ink haloes just above 'u', 's' and 'i' (vintage offset print) that must not become ü/ş/í
    for hx in (430, 470, 690, 860):
        w_arr[46:50, hx : hx + 4] = 176
    w_bil = _binarize_clean(w_arr, threshold=182, dpi=dpi)
    with tempfile.TemporaryDirectory() as td:
        pth = Path(td) / "w.png"
        Image.fromarray(w_bil).save(pth)
        ocr = subprocess.run(
            [tess, str(pth), "stdout", "-l", "tur", "--psm", "7"], capture_output=True, text=True, env=env, check=False
        ).stdout.strip()
    print(f"Gentle binarization OCR read: {ocr!r}")
    assert "semtlerinde" in ocr, f"Thin 'l' stroke fractured: {ocr!r}"
    assert "uygulamasıyla" in ocr, f"Halo turned into a false diacritic: {ocr!r}"

    # --- Outer-margin noise mask: specks/stripes outside content wiped, header + header gap untouched ---
    h, w = 3508, 2480
    page = Image.new("L", (w, h), 252)
    d = ImageDraw.Draw(page)
    d.text((520, 420), "102", fill=10, font=font)
    d.text((1650, 420), "Deniz Örnekoğlu", fill=10, font=font)
    body_y0 = 560
    for i in range(30):
        d.text((520, body_y0 + i * 70), "Kümelenme olgusunun çarpıcı yönü göçmenlerin yakın", fill=10, font=font)
    p_arr = np.array(page, dtype=np.uint8)
    original = p_arr.copy()
    for yy in range(150, h - 150, 90):  # broken left edge stripe
        p_arr[yy : yy + 60, 120:125] = 15
    for sx, sy in [(200, 300), (2300, 900), (1200, 3350), (2350, 3000), (90, 2000), (1100, 150)]:
        p_arr[sy : sy + 5, sx : sx + 5] = 15
    masked, box = _mask_outer_margin_noise(p_arr, dpi=dpi, threshold=182)
    assert box is not None
    bx0, by0, bx1, by1 = box
    outside = masked.copy()
    outside[by0:by1, bx0:bx1] = 255
    print(f"Outer-margin mask box={box}, dark px outside box={int(np.count_nonzero(outside < 128))}")
    assert int(np.count_nonzero(outside < 128)) == 0, "Specks/stripes survived outside the content box"
    assert by0 <= 420 and bx0 <= 520 and bx1 >= 1900, "Running header or text was cut by the margin mask"
    # Header row and the blank gap below it (before first body line) are byte-identical to the original
    assert np.array_equal(masked[410:body_y0, bx0:bx1], original[410:body_y0, bx0:bx1]), (
        "Header / header-to-body separation altered by margin mask"
    )

    # --- Strict Latin-script OCR language selection ---
    tur_body = (
        "Mahalle ve apartmanın genel konut tipi bakımından birbirine benzemediği açıktır. "
        "Bu çalışmada kent semtlerinde yaşayan ailelerin ilişkileri için yapılan araştırma "
        "değerlendirilmektedir. Kümelenme olgusu göçmenlerin aynı mahallede oturmasıdır.\n"
    ) * 6
    bib = (
        "Kaya, Mehmet (1976), The Neighbourhood: Rural Migration and Urbanization, Cambridge.\n"
        "Marchand, Louis (1975), Sample Structures, New York, The Example Press.\n"
    ) * 5
    langs_tr, shares_tr = select_strict_ocr_languages(tur_body + bib)
    print(f"Turkish body + English bibliography -> {langs_tr} {shares_tr}")
    assert langs_tr == ["tur", "eng"], f"Turkish body + English sources must give tur+eng, got {langs_tr}"
    assert select_strict_ocr_languages(tur_body + bib, auto_secondary=False)[0] == ["tur"], "Primary-only override"
    assert select_strict_ocr_languages(tur_body)[0] == ["tur"], "Pure Turkish prose must stay 'tur' alone"
    mixed = tur_body + (
        "This chapter examines the social networks of migrants and their relations with the city. "
        "The findings show that these families have strong ties with their villages.\n"
    ) * 4
    langs_mx, _ = select_strict_ocr_languages(mixed)
    print(f"Turkish + English body prose -> {langs_mx}")
    assert langs_mx == ["tur", "eng"], f"Expected tur+eng, got {langs_mx}"
    assert strict_latin_ocr_languages(["tur", "rus", "ara", "chi_sim", "eng"]) == ["tur", "eng"]
    assert strict_latin_ocr_languages(["ukr"]) == ["tur", "eng"]
    run_color_photo_classification_checks()

    # Despeckle must stay fast on heavily speckled/shaded pages (was ~9 minutes per page)
    noisy = np.full((3508, 2480), 255, dtype=np.uint8)
    noisy[40:3460:24, 40:2440:24] = 0
    t0 = time.monotonic()
    _gentle_despeckle(noisy, dpi=dpi, threshold=182)
    took = time.monotonic() - t0
    print(f"Despeckle on ~14k components: {took:.2f} s")
    assert took < 15.0, f"Despeckle regressed to quadratic time: {took:.1f} s"
    print("Unit restoration checks passed.")


def _justified_line(draw, x0: int, x1: int, y: int, words: list[str], font) -> None:
    widths = [draw.textlength(word, font=font) for word in words]
    gap = (x1 - x0 - sum(widths)) / max(1, len(words) - 1)
    x = float(x0)
    for word, width in zip(words, widths):
        draw.text((x, y), word, fill=0, font=font)
        x += width + gap


def _speckled_spine_and_crease(arr: np.ndarray, spine_x: int, seed: int = 5) -> None:
    """Thick speckled vertical spine shadow (at ~15% of width) plus a faint 2 px horizontal fold line."""
    h, w = arr.shape
    rng = np.random.default_rng(seed)
    arr[int(h * 0.08) : int(h * 0.92), spine_x : spine_x + 6] = 0
    for _ in range(2500):
        x = int(rng.integers(spine_x - 40, spine_x + 55))
        y = int(rng.integers(int(h * 0.08), int(h * 0.92)))
        arr[y : y + 3, x : x + 3] = 0
    for x in range(spine_x + 60, w - 100, 9):
        arr[int(h * 0.5) : int(h * 0.5) + 2, x : x + int(rng.integers(3, 9))] = 0


def run_one_bit_scan_checks(tmp_dir: Path) -> None:
    """1-bit journal scan: blank spine page dropped, gutter ticks gone, footnote/İ kept, clean metadata."""
    from backend.engine import _clean_page_gutters, _detect_blank_and_measure_bbox, _gentle_despeckle
    from backend.navigation import _dehyphenate_paragraph

    dpi = 200
    w, h = 1654, 2339
    x0, x1 = 330, 1400
    body = _load_unicode_font(30)
    small = _load_unicode_font(23)
    big = _load_unicode_font(52)
    words = "Örnekleyiciler bu sınama metninin satırlarını da hemen hemen tümüyle ayır-".split()

    def body_page(number: str) -> Image.Image:
        img = Image.new("L", (w, h), 255)
        d = ImageDraw.Draw(img)
        d.text((x0, 200), number, fill=0, font=small)
        d.text((x1 - 220, 200), "Ayşe Yılmaz-Örnek", fill=0, font=small)
        for i in range(30):
            _justified_line(d, x0, x1, 300 + i * 50, words, body)
        d.line([(x0, 1860), (x0 + 260, 1860)], fill=0, width=3)
        d.text((x0 - 24, 1885), "6", fill=0, font=small)  # footnote number hanging left of the column
        d.text((x0 + 4, 1890), "Bu dipnot yalnızca sınama amacıyla yazılmış bir örnek cümledir.", fill=0, font=small)
        for ty in (400, 750, 1100):  # pen ticks / chevrons right after the line-end hyphen
            d.text((x1 + 12, ty), ")", fill=0, font=body)
            d.line([(x1 + 40, ty + 100), (x1 + 75, ty + 140), (x1 + 40, ty + 190)], fill=0, width=3)
        return img

    # --- (b) gutter ticks removed, column text untouched; (c) footnote number kept ---
    page = np.array(body_page("94"), dtype=np.uint8)
    _speckled_spine_and_crease(page, 240)
    cleaned = _clean_page_gutters(page, dpi=dpi, threshold=140)
    right_ink = int((cleaned[250:1800, x1 + 8 :] < 128).sum())
    spine_ink = int((cleaned[200:1800, :300] < 128).sum())
    footnote_ink = int((cleaned[1885:1915, x0 - 26 : x0 - 6] < 128).sum())
    print(f"Gutter cleanup: right-margin ink={right_ink}, spine ink={spine_ink}, footnote '6' ink={footnote_ink}")
    assert right_ink == 0, "Margin ticks after line-end hyphen survived"
    assert spine_ink == 0, "Speckled spine track survived"
    assert footnote_ink > 20, "Footnote number below the separator rule was erased"
    assert np.array_equal(cleaned[300:1750, x0:x1], page[300:1750, x0:x1]) or (
        (cleaned[300:860, x0:x1] < 128).sum() == (page[300:860, x0:x1] < 128).sum()
    ), "Column text was altered"
    from backend.navigation import _norm_running_line

    assert _norm_running_line("102 Denız Örnek") == _norm_running_line("Deniz Örnek 104"), "OCR ı/i split headers"
    joined = _dehyphenate_paragraph("maddi bağlarını kopar-)\nmışlar ve göster->\nmişlerdir")
    assert "koparmışlar" in joined and "göstermişlerdir" in joined, joined
    assert "Kara, I. (1966)" in _dehyphenate_paragraph("Kara, 1. (1966) Ankara")

    # --- (c) the dot 1-6 px above a capital I stem survives despeckle ---
    stem = np.full((300, 600), 255, dtype=np.uint8)
    stem[120:170, 300:305] = 0
    stem[112:116, 301:304] = 0  # tiny faint-scan dot, 4 px above the stem
    stem[40:43, 80:83] = 0  # isolated dust
    out = _gentle_despeckle(stem, dpi=300, threshold=182)
    assert out[112:116, 301:304].min() == 0, "Dot of 'İ' was despeckled away"
    assert out[40:43, 80:83].min() == 255

    # --- (a) blank page with thick speckled spine + crease is blank ---
    blank = np.full((h, w), 255, dtype=np.uint8)
    _speckled_spine_and_crease(blank, 250)
    assert _detect_blank_and_measure_bbox(blank, 140, dpi, False)["is_blank"], "Spine-stripe page not detected as blank"

    # --- (a)+(d) end to end on a 1-bit PDF whose file name is a messy course-pack name ---
    title_page = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(title_page)
    d.text((x1 - 40, 200), "89", fill=0, font=small)
    d.text((x0, 300), "Mahallelerde Kimlik Sorunu,", fill=0, font=big)
    d.text((x0, 368), "Dayanışma Örüntüleri ve Komşuluk", fill=0, font=big)
    d.text((x0, 500), "Ayşe Yılmaz-Örnek*", fill=0, font=body)
    for i in range(22):
        _justified_line(d, x0, x1, 700 + i * 50, words, body)
    doc = pymupdf.open()
    sheets = [np.array(title_page), blank, np.array(body_page("90")), np.array(body_page("91"))]
    for i, arr in enumerate(sheets):
        path = tmp_dir / f"onebit_{i}.png"
        Image.fromarray(arr).point(lambda v: 255 if v > 140 else 0).convert("1").save(path)
        pg = doc.new_page(width=w * 72 / dpi, height=h * 72 / dpi)
        pg.insert_image(pg.rect, filename=str(path))
    src = tmp_dir / "3. hafta-ders notu.pdf"
    doc.save(str(src))
    doc.close()

    diag = analyze_pdf_for_auto_settings(src)
    settings = CleaningSettings(**diag["settings"])
    assert settings.dpi == 400 and not settings.recover_faded_ink and not settings.suppress_bleed_and_marks, (
        f"1-bit source not detected: {diag['settings']}"
    )
    settings.export_markdown = True
    out_pdf = tmp_dir / "onebit_cleaned.pdf"
    result = process_pdf(src, out_pdf, settings, tmp_dir / "work")
    cleaned_doc = pymupdf.open(str(out_pdf))
    try:
        meta = cleaned_doc.metadata
        print(f"1-bit result: pages={result.output_pages}, dropped={result.dropped_blank_pages}, "
              f"title={meta['title']!r}, author={meta['author']!r}")
        assert result.output_pages == 3 and result.dropped_blank_pages == 1, "Blank spine page was not dropped"
        assert "Mahallelerde Kimlik" in meta["title"] and "Komşuluk" in meta["title"], meta["title"]
        assert "hafta" not in meta["title"].lower()
        assert meta["author"] == "Ayşe Yılmaz-Örnek", meta["author"]
    finally:
        cleaned_doc.close()
    md = Path(result.markdown_path).read_text(encoding="utf-8")
    assert "-)" not in md and "->" not in md, "Stray ticks reached the .md export"
    assert "Ayşe Yılmaz-Örnek" in md


def run_color_photo_classification_checks() -> None:
    """Aged/yellowed paper & spine shadows must NOT become color/photo pages; real covers/photos must."""
    from backend.engine import _detect_photo_or_color, _normalize_background

    dpi = 150
    w, h = int(8.27 * dpi), int(11.69 * dpi)
    font = _load_unicode_font(22)

    def text_page(paper_rgb) -> Image.Image:
        img = Image.new("RGB", (w, h), paper_rgb)
        d = ImageDraw.Draw(img)
        for i in range(34):
            d.text((170, 160 + i * 40), "Mahalle ve apartmanın genel konut tipi bakımından farklılığı", fill=(40, 34, 26), font=font)
        return img

    def classify(img) -> str:
        arr = np.array(img, dtype=np.uint8) if isinstance(img, Image.Image) else img
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return _detect_photo_or_color(_normalize_background(gray, "standard"), arr, dpi)

    cases = {}
    # 1. Uniform yellowed 1980s paper (warm low-saturation cast, HSV S ~ 50)
    cases["uniform_yellowed"] = (classify(text_page((236, 222, 184))), "text")
    # 2. Gradient yellowing: browner toward the edges (aged offset paper)
    arr = np.array(text_page((240, 230, 200)), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    edge = np.clip(1.0 - np.minimum.reduce([xx, w - xx, yy, h - yy]) / (0.25 * w), 0, 1)[..., None]
    arr = np.clip(arr - edge * np.array([8, 22, 58], dtype=np.float32), 0, 255).astype(np.uint8)
    cases["gradient_yellowed"] = (classify(arr), "text")
    # 3. Book-spine / gutter shadow band hugging the left margin
    arr = np.array(text_page((232, 232, 232)), dtype=np.uint8)
    arr[130:h - 130, 70:150] = np.linspace(110, 200, 80, dtype=np.uint8)[None, :, None]
    cases["gutter_shadow"] = (classify(arr), "text")
    # 4. Genuine color cover on cream stock (blue band) stays color
    img = Image.new("RGB", (w, h), (242, 236, 224))
    d = ImageDraw.Draw(img)
    d.rectangle([90, 110, w - 90, 330], fill=(30, 70, 135))
    d.text((150, 600), "HISTOIRE MODERNE", fill=(28, 28, 28), font=_load_unicode_font(48))
    cases["color_cover"] = (classify(img), "photo_color")
    # 5. Pale pastel-blue cover (non-warm tint) stays color
    img = Image.new("RGB", (w, h), (196, 214, 238))
    ImageDraw.Draw(img).text((150, 600), "ÖRNEK DERGİSİ", fill=(20, 30, 60), font=_load_unicode_font(48))
    cases["pastel_blue_cover"] = (classify(img), "photo_color")
    # 6. Grayscale halftone photograph inside the text area stays photo_gray
    arr = np.array(text_page((236, 236, 236)), dtype=np.uint8)
    py, px = np.mgrid[0:420, 0:640]
    photo = np.clip(125 + 45 * np.sin(px / 30.0) * np.cos(py / 24.0), 60, 195).astype(np.uint8)
    arr[600:1020, 300:940] = photo[..., None]
    cases["gray_photo"] = (classify(arr), "photo_gray")
    # 7. Real color figure printed on yellowed paper stays color
    arr = np.array(text_page((236, 222, 184)), dtype=np.uint8)
    arr[700:1000, 300:800] = (180, 40, 40)
    cases["color_figure_on_yellowed"] = (classify(arr), "photo_color")

    for name, (got, want) in cases.items():
        print(f"Color/photo classification {name}: {got} (expected {want})")
    bad = {k: v for k, v in cases.items() if v[0] != v[1]}
    assert not bad, f"Color/photo misclassification: {bad}"


# ---------------------------------------------------------------------------
# End-to-End Verification Suite
# ---------------------------------------------------------------------------


def verify_linearized_with_qpdf(pdf_path: Path) -> bool:
    env = build_tool_env()
    qpdf_bin = check_environment()["tools"]["qpdf"]
    proc = subprocess.run(
        [qpdf_bin, "--check-linearization", str(pdf_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    out = (proc.stdout + "\n" + proc.stderr).lower()
    return proc.returncode == 0 and "no linearization errors" in out


def run_launch_and_resource_checks() -> None:
    """The app must start from any location, never share a port, fit its workers in RAM and quit cleanly."""
    from backend.desktop_main import claim_server_socket, kill_child_processes
    from backend.engine import page_worker_limit

    # A copy far from the project (like /Applications) must still find the project and import the app
    bundle = _find_app_bundle()
    with tempfile.TemporaryDirectory(prefix="apc_moved_") as tmp:
        moved = Path(tmp) / "Some Folder ü" / "AcademicPDFCleaner.app"
        moved.parent.mkdir()
        if bundle is None:
            bundle = moved  # nothing installed: skip the relocation check below
        else:
            subprocess.run(["/usr/bin/ditto", str(bundle), str(moved)], check=True)
        if moved.is_dir():
            subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(moved)], check=True)
            run = subprocess.run(
                [str(moved / "Contents" / "MacOS" / "AcademicPDFCleaner")],
                capture_output=True, text=True, cwd="/", timeout=90,
                env={"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin", "APC_SELF_TEST": "1", "APC_NO_ALERTS": "1"},
            )
            assert run.returncode == 0 and f"APC_SELF_TEST ok {ROOT_DIR}" in run.stdout, (run.returncode, run.stderr)

    first = claim_server_socket(0)
    taken = first.getsockname()[1]
    second = claim_server_socket(taken)
    try:
        assert second.getsockname()[1] != taken, "Two instances shared one port"
    finally:
        first.close()
        second.close()

    gb = 1024**3
    assert page_worker_limit(15.5e6, 8 * gb) <= 4, "8 GB Mac would over-commit RAM at 400 DPI"
    assert page_worker_limit(15.5e6, 4 * gb) == 1
    assert page_worker_limit(4e6, 64 * gb) == max(1, min(os.cpu_count() or 4, 8))

    # Quitting during a job must take the whole process tree with it (children and grandchildren)
    parent = subprocess.Popen(["/bin/sh", "-c", "/bin/sh -c '/bin/sleep 60; true'; true"])
    try:
        deadline = time.monotonic() + 5
        while kill_child_processes(parent.pid) < 1 and time.monotonic() < deadline:
            time.sleep(0.1)
        parent.wait(timeout=10)
    finally:
        parent.kill()
    print("Relocated-app launch, port isolation, RAM-aware worker limit and quit cleanup verified!")


def run_smoke_tests() -> None:
    print("=== 0. Environment & Native App Bundle Verification ===")
    env = check_environment()
    assert env["all_tools_ready"], f"Missing tools: {env['tools']}"
    assert env["required_langs_ready"], f"Missing langs: {env['tesseract_langs']}"

    # Verify AcademicPDFCleaner.app bundle & absence of legacy .command script
    assert not (ROOT_DIR / "Launch_PDF_Cleaner.command").exists(), "Legacy .command file should be removed"
    # The bundle is built locally by install_mac.sh (and git-ignored): check it wherever it was installed.
    app_bundle = _find_app_bundle()
    if app_bundle is None:
        print("   (no AcademicPDFCleaner.app installed on this machine - bundle checks skipped)")
    else:
        exe_path = app_bundle / "Contents" / "MacOS" / "AcademicPDFCleaner"
        icns_path = app_bundle / "Contents" / "Resources" / "AppIcon.icns"
        plist_path = app_bundle / "Contents" / "Info.plist"
        assert exe_path.is_file() and os.access(exe_path, os.X_OK), "Bundle MacOS executable missing or not +x"
        assert icns_path.is_file() and icns_path.stat().st_size > 10_000, "AppIcon.icns missing or invalid"
        with plist_path.open("rb") as fp:
            plist_data = plistlib.load(fp)
        assert plist_data["CFBundleExecutable"] == "AcademicPDFCleaner"
        doc_types = plist_data.get("CFBundleDocumentTypes", [])
        assert any("com.adobe.pdf" in dt.get("LSItemContentTypes", []) for dt in doc_types), "PDF drop type missing"

    # Verify port selection fallback when preferred port is occupied
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy_sock:
        busy_sock.bind(("127.0.0.1", 0))
        busy_sock.listen(1)
        occupied_port = busy_sock.getsockname()[1]
        fallback_port = pick_available_port(preferred=occupied_port)
        assert fallback_port != occupied_port and fallback_port > 1024
    print(f"Native AcademicPDFCleaner.app bundle & dynamic port fallback ({occupied_port} -> {fallback_port}) verified!")
    run_launch_and_resource_checks()

    with tempfile.TemporaryDirectory(prefix="apc_v2_smoke_") as tmp:
        tmp_dir = Path(tmp)
        work_dir = tmp_dir / "work"

        # ==================================================================
        # Scenario 1: 2-Up Skewed French Spread + Printed 'Table des matières'
        # ==================================================================
        print("\n=== 1. Testing 2-Up Skewed French Spread + Auto-TOC ('Table des matières') + Auto Page Labels ===")
        in_fr = tmp_dir / "french_2up_toc.pdf"
        out_fr = tmp_dir / "french_2up_toc_cleaned.pdf"
        create_french_2up_with_printed_toc_pdf(in_fr)

        diag_fr = analyze_pdf_for_auto_settings(in_fr)
        print(f"French Summary Badges: {diag_fr['analysis']['summary_badges']}")
        s_fr = CleaningSettings(**diag_fr["settings"])
        assert s_fr.split_2up is True
        assert s_fr.keep_page1_color is True
        assert "fra" in s_fr.ocr_languages
        s_fr.dpi = 200  # keep test brisk; zero manual bookmarks/labels!

        res_fr = process_pdf(in_fr, out_fr, s_fr, work_dir)
        print(f"French Result: pages={res_fr.output_pages}, toc_source={res_fr.toc_source}, bookmarks={res_fr.bookmarks_count}, linearized={res_fr.linearized}")
        assert res_fr.output_pages == 5, f"Expected 5 pages (1 cover + 2*2 spreads), got {res_fr.output_pages}"
        assert res_fr.linearized and verify_linearized_with_qpdf(out_fr), "Output PDF not linearized"

        doc_fr = pymupdf.open(str(out_fr))
        try:
            toc_fr = doc_fr.get_toc()
            labels_fr = [doc_fr[i].get_label() for i in range(len(doc_fr))]
            print(f"French Auto Page Labels: {labels_fr}")
            print(f"French Auto-TOC ({res_fr.toc_source}): {toc_fr}")
            assert len(toc_fr) >= 2, f"Expected automatic TOC entries, got {toc_fr}"
            assert labels_fr[0] == "Cover" and labels_fr[1] == "1", f"Expected Cover, 1..4 labels, got {labels_fr}"
            full_fr_text = "\n".join(p.get_text("text") for p in doc_fr)
            assert "Chapitre" in full_fr_text and any(c in full_fr_text for c in "éèêàÉÀ")
        finally:
            doc_fr.close()

        # ==================================================================
        # Scenario 2: Upside-Down Dirty Turkish Photocopy + Yellow Highlighter + Bleed + Faded Ink + Photo
        # ==================================================================
        print("\n=== 2. Testing Upside-Down (180°) Turkish Photocopy + Highlighter + Bleed + Faded Ink + Photo ===")
        in_tr = tmp_dir / "turkish_upside_down_dirty.pdf"
        out_tr = tmp_dir / "turkish_upside_down_dirty_cleaned.pdf"
        create_dirty_upside_down_turkish_photocopy_pdf(in_tr)

        diag_tr = analyze_pdf_for_auto_settings(in_tr)
        print(f"Turkish Diagnosis Badges: {diag_tr['analysis']['summary_badges']}")
        print(f"Turkish Diagnosis Reasons: {diag_tr['analysis']['reasons']}")
        s_tr = CleaningSettings(**diag_tr["settings"])

        assert s_tr.fix_orientation is True, f"Should detect 180° upside-down orientation: {diag_tr['analysis']}"
        assert s_tr.remove_highlighter is True, f"Should detect yellow highlighter over text: {diag_tr['analysis']}"
        assert s_tr.remove_edge_stripes is True, f"Should detect dark border stripe & clip: {diag_tr['analysis']}"
        assert s_tr.suppress_bleed_and_marks is True, f"Should detect bleed-through/watermark: {diag_tr['analysis']}"
        assert s_tr.recover_faded_ink is True, f"Should detect faded low-toner ink: {diag_tr['analysis']}"
        assert s_tr.gentle_despeckle is True, f"Should detect photocopy dust specks: {diag_tr['analysis']}"
        assert s_tr.quality_mode == "print_ready", f"Print-Ready must be the default: {diag_tr['analysis']}"
        assert "tur" in s_tr.ocr_languages, f"Should detect Turkish language: {s_tr.ocr_languages}"

        s_tr.dpi = 200
        res_tr = process_pdf(in_tr, out_tr, s_tr, work_dir)
        print(f"Turkish Result: badges={res_tr.summary_badges}, health={res_tr.health_report}")
        assert res_tr.output_pages == 2
        assert res_tr.page_kinds.get("photo_gray", 0) + res_tr.page_kinds.get("graphic_gray", 0) >= 1, (
            f"Photo page not preserved as grayscale: {res_tr.page_kinds}"
        )
        assert "overall_score" in res_tr.health_report and res_tr.health_report["checked_pages"] == 2

        doc_tr = pymupdf.open(str(out_tr))
        try:
            txt_tr1 = doc_tr[0].get_text("text")
            txt_tr2 = doc_tr[1].get_text("text")
            combined_tr = txt_tr1 + "\n" + txt_tr2
            print(f"Restored Upright Turkish Page 1 OCR: {txt_tr1.strip()[:240]!r}")
            # Verify 180° auto-rotation succeeded AND highlighted line ('çağdaş kaynaklar ve özgün incelemeler') is readable!
            assert "ÜNİVERSİTESİ" in combined_tr.upper() or "KÜTÜPHANESİNDE" in combined_tr.lower().upper() or "kütüphanesinde" in combined_tr.lower()
            assert "kaynaklar" in txt_tr1.lower() or "incelemeler" in txt_tr1.lower(), (
                f"Highlighted text line was obscured instead of neutralized: {txt_tr1}"
            )
            found_diacritics = [c for c in "ğşçöüıİ" if c in combined_tr or c in combined_tr.lower()]
            print(f"Preserved Turkish diacritics: {found_diacritics}")
            assert len(found_diacritics) >= 4
            labels_tr = [doc_tr[i].get_label() for i in range(len(doc_tr))]
            print(f"Turkish Auto Journal Page Labels: {labels_tr}")
            assert labels_tr == ["245", "246"], f"Expected auto journal labels ['245', '246'], got {labels_tr}"
            assert len(doc_tr.get_toc()) >= 1, "Expected Tier-2 structural heading bookmarks"
        finally:
            doc_tr.close()

        # ==================================================================
        # Scenario 3: Restricted Born-Digital + JSTOR Cover + Linearize + Metadata + 2-Col .md
        # ==================================================================
        print("\n=== 3. Testing Restricted Born-Digital + JSTOR Cover + Linearize + Clean Metadata + 2-Col .md ===")
        in_bd = tmp_dir / "jstor_restricted_2col.pdf"
        out_bd = tmp_dir / "jstor_restricted_2col_cleaned.pdf"
        create_restricted_born_digital_jstor_2col_pdf(in_bd)

        assert extract_cli_pdf_paths(["AcademicPDFCleaner", "-psn_0_12345", str(in_bd)]) == [in_bd.resolve()]

        diag_bd = analyze_pdf_for_auto_settings(in_bd)
        print(f"Born-Digital Diagnosis Badges: {diag_bd['analysis']['summary_badges']}")
        assert diag_bd["analysis"]["is_restricted"] is True, "Should detect owner-encrypted PDF"
        assert diag_bd["analysis"]["database_cover"]["detected"] is True
        assert diag_bd["analysis"]["database_cover"]["provider"] == "JSTOR"
        assert diag_bd["analysis"]["born_digital"] is True

        s_bd = CleaningSettings(**diag_bd["settings"])
        assert s_bd.born_digital_passthrough is True
        assert 1 in s_bd.excluded_pages
        s_bd.export_markdown = True

        res_bd = process_pdf(in_bd, out_bd, s_bd, work_dir)
        print(f"Born-Digital Result: pages={res_bd.output_pages}, unlocked={res_bd.unlocked_restrictions}, md={res_bd.markdown_path}")
        assert res_bd.unlocked_restrictions is True
        assert res_bd.born_digital_preserved is True
        assert res_bd.output_pages == 2, f"Expected JSTOR cover p.1 removed (3 -> 2 pages), got {res_bd.output_pages}"
        assert res_bd.linearized and verify_linearized_with_qpdf(out_bd), "qpdf linearization check failed"

        doc_bd = pymupdf.open(str(out_bd))
        try:
            # Verify native vector preservation (0 raster scan images!)
            assert len(doc_bd[0].get_images()) == 0, "Born-digital page should not be rasterized!"
            meta_bd = doc_bd.metadata
            print(f"Cleaned PDF Metadata: {meta_bd}")
            assert meta_bd["title"] != "Scanner_0014.pdf" and "Modern Academic Archives" in meta_bd["title"]
            assert "10.1234/apc.2026.99" in (meta_bd.get("subject") or "")

            labels_bd = [doc_bd[i].get_label() for i in range(len(doc_bd))]
            toc_bd = doc_bd.get_toc()
            print(f"Born-Digital Auto Labels: {labels_bd}")
            print(f"Born-Digital Auto TOC: {toc_bd}")
            assert labels_bd == ["101", "102"]
            toc_titles = [t[1] for t in toc_bd]
            assert any("Introduction" in t for t in toc_titles) and any("Methodology" in t for t in toc_titles)
        finally:
            doc_bd.close()

        # Verify 2-column reading order & soft de-hyphenation in exported .md
        md_file = Path(res_bd.markdown_path)
        assert md_file.is_file(), "Companion .md file was not generated"
        md_text = md_file.read_text(encoding="utf-8")
        print(f"Exported Markdown excerpt:\n{md_text[:520]}")
        assert "## Page 101" in md_text and "## Page 102" in md_text
        assert "historical" in md_text and "sociology" in md_text and "methodological" in md_text, (
            f"De-hyphenation failed in Markdown:\n{md_text}"
        )
        # Left column ('1. Introduction') must appear before Right column ('2. Methodology')
        assert md_text.index("1. Introduction") < md_text.index("2. Methodology")

        # ==================================================================
        # Scenario 4: 1989 Turkish Journal Offprint (Issue-Cover TOC + Adjacent-Article Orphan)
        #   -> adjacent-article auto-exclusion, tight 4 mm content-box crop + Page 1 edge safety,
        #      outer-margin cleanup, journal-issue TOC rejection -> Tier-2 ALL-CAPS Turkish bookmarks,
        #      strict 'tur' OCR, running-header-free .md export
        # ==================================================================
        print("\n=== 4. Testing Turkish Journal Offprint: Orphan Exclusion + Tight 4 mm Crop + Issue-TOC -> Tier-2 ===")
        in_op = tmp_dir / "offprint_scan.pdf"
        out_op = tmp_dir / "offprint_scan_cleaned.pdf"
        create_turkish_journal_offprint_pdf(in_op)

        diag_op = analyze_pdf_for_auto_settings(in_op)
        an_op = diag_op["analysis"]
        print(f"Offprint Diagnosis Badges: {an_op['summary_badges']}")
        print(f"Offprint Adjacent-Article Pages: {an_op['adjacent_article_pages']}")
        s_op = CleaningSettings(**diag_op["settings"])
        orphan_pages = [o["page"] for o in an_op["adjacent_article_pages"]]
        assert orphan_pages == [2], f"Expected p.2 (Pierre Durand bibliography tail) as adjacent orphan, got {orphan_pages}"
        assert an_op["adjacent_article_pages"][0]["position"] == "leading"
        assert 2 in s_op.excluded_pages and 1 not in s_op.excluded_pages, f"Bad default exclusion {s_op.excluded_pages}"
        assert s_op.remove_adjacent_orphan_pages is True
        assert s_op.margin_style == "book", f"Default margin style must be Print-Ready Book, got {s_op.margin_style}"
        assert s_op.ocr_languages == ["tur"], f"Strict script guard: expected ['tur'], got {s_op.ocr_languages}"
        assert any("Adjacent Article" in b for b in an_op["summary_badges"])
        assert s_op.keep_page1_color is False, "Yellowed paper was mistaken for a color cover"
        assert an_op["photo_pages_in_sample"] == 0, "Yellowed paper / gutter stripe classified as photo"

        s_op.export_markdown = True
        s_op.quality_mode = "compact_1bit"  # this scenario guards the 1-bit path (yellowed paper must binarize clean)
        s_op.margin_style, s_op.padding_mm = "custom", 4.0  # and the tight 4 mm crop geometry
        res_op = process_pdf(in_op, out_op, s_op, work_dir)
        print(f"Offprint Result: pages={res_op.output_pages}, toc_source={res_op.toc_source}, badges={res_op.summary_badges}")
        assert res_op.output_pages == 5, f"Expected 6 - 1 orphan = 5 pages, got {res_op.output_pages}"
        assert res_op.toc_source == "tier2_heading_detector", f"Issue-cover TOC must fall through to Tier-2: {res_op.toc_source}"
        assert res_op.page_kinds.get("color", 0) == 0 and res_op.page_kinds.get("text_gray", 0) == 0, (
            f"Yellowed text pages must be 1-bit: {res_op.page_kinds}"
        )

        doc_op = pymupdf.open(str(out_op))
        try:
            mm = 25.4 / 72.0
            pw_mm, ph_mm = doc_op[0].rect.width * mm, doc_op[0].rect.height * mm
            src_w_mm, src_h_mm = 210.0, 297.0
            text_measure_mm = (OFFPRINT_TEXT_X1 - OFFPRINT_TEXT_X0) / OFFPRINT_DPI * 25.4
            print(f"Tight canvas: {pw_mm:.1f} x {ph_mm:.1f} mm (source {src_w_mm:.0f} x {src_h_mm:.0f} mm, text measure ~{text_measure_mm:.0f} mm)")
            assert all(abs(doc_op[i].rect.width - doc_op[0].rect.width) < 0.5 for i in range(len(doc_op))), "Non-uniform page widths"
            assert pw_mm < src_w_mm * 0.80 and ph_mm < src_h_mm * 0.95, "Compact article still forced onto an oversized A4 canvas"
            assert pw_mm <= text_measure_mm + 2 * 4.0 + 8.0, f"Canvas wider than content + 2 x 4 mm margins: {pw_mm:.1f} mm"

            # Body page margins ~= 4 mm (+ small content safety), outer-margin dust & edge stripe gone
            render_dpi = 150
            body_gray = _render_gray(doc_op[2], render_dpi)  # printed p.102
            bb = _ink_bbox(body_gray)
            assert bb is not None
            px_mm = 25.4 / render_dpi
            left_mm, top_mm = bb[0] * px_mm, bb[1] * px_mm
            right_mm = (body_gray.shape[1] - bb[2]) * px_mm
            print(f"Body page ink margins: left={left_mm:.1f} mm, top={top_mm:.1f} mm, right={right_mm:.1f} mm")
            assert 2.5 <= left_mm <= 8.0 and 2.5 <= top_mm <= 8.0, "Tight 4 mm margin not applied"
            assert right_mm >= 2.0, "Content clipped at the right edge"

            # Page 1 cover edge guard: the very wide 'W.Stölting-Richert ... 155-161' line is fully kept
            cover_gray = _render_gray(doc_op[0], render_dpi)
            cb = _ink_bbox(cover_gray)
            assert cb is not None
            edge_gap_mm = min(cb[0], cb[1], cover_gray.shape[1] - cb[2], cover_gray.shape[0] - cb[3]) * px_mm
            cover_txt = doc_op[0].get_text("text")
            print(f"Cover min edge gap={edge_gap_mm:.1f} mm, wide line OCR ok={'Richert' in cover_txt and '155-161' in cover_txt}")
            assert edge_gap_mm >= 2.0, "Page 1 cover content touches / is clipped at the page edge"
            assert "Richert" in cover_txt and "155-161" in cover_txt, f"Wide cover line clipped: {cover_txt!r}"

            # Running header stays separated from the first body line (vertical gap preserved)
            hdr_lines = []
            for blk in doc_op[2].get_text("dict")["blocks"]:
                for ln in blk.get("lines", []):
                    t = "".join(sp["text"] for sp in ln["spans"]).strip()
                    if t:
                        hdr_lines.append((ln["bbox"][1], ln["bbox"][3], t))
            hdr_lines.sort()
            hdr, first_body = hdr_lines[0], next(l for l in hdr_lines if l[0] > hdr_lines[0][1] + 1)
            gap = first_body[0] - hdr[1]
            print(f"Header {hdr[2]!r} -> first body {first_body[2][:30]!r}: gap {gap:.1f} pt")
            assert gap >= 0.5 * (hdr[1] - hdr[0]), "Running header merged into the first body line"

            labels_op = [doc_op[i].get_label() for i in range(len(doc_op))]
            toc_op = doc_op.get_toc()
            print(f"Offprint Labels: {labels_op}")
            print(f"Offprint Tier-2 TOC: {toc_op}")
            assert labels_op[0] == "Cover" and labels_op[1] == "101", f"Expected Cover, 101.. labels: {labels_op}"
            toc_titles = [t[1] for t in toc_op]
            assert any(t.startswith("Toplumsal Mekân Olarak Mahalle ve Apartman") for t in toc_titles), (
                f"Wrapped display title not merged into one bookmark: {toc_titles}"
            )
            for heading in ("KÜMELENME", "DAYANIŞMA", "SONUÇ", "KAYNAKÇA"):
                assert heading in toc_titles, f"Missing ALL-CAPS Turkish bookmark {heading}: {toc_titles}"
            assert all(t[2] != 1 for t in toc_op), "Journal-issue cover TOC page leaked into bookmarks"
            assert not any("Durand" in t or "MARCHAND" in t for t in toc_titles)

            full_txt = "\n".join(p.get_text("text") for p in doc_op)
            assert "MARCHAND" not in full_txt, "Adjacent-article orphan page was not excluded"
            bad_glyphs = [c for c in full_txt if ("Ѐ" <= c <= "ӿ") or ("؀" <= c <= "ۿ") or ("一" <= c <= "鿿") or c in "íìïÍÌÏ"]
            assert not bad_glyphs, f"Foreign-script / false accent glyphs injected: {bad_glyphs[:10]}"
        finally:
            doc_op.close()

        md_op = Path(res_op.markdown_path).read_text(encoding="utf-8")
        # Article pages only (the issue-cover TOC legitimately lists 'Deniz Örnek ... 101-127')
        md_article = md_op[md_op.index("## Page 102"):]
        md_lines = [ln.strip() for ln in md_article.splitlines() if ln.strip()]
        leaked = [
            ln for ln in md_lines
            if re.fullmatch(r"(?:10[1-4]\s*)?Deniz Örnek(?:\s*10[1-4])?", ln)
            or re.fullmatch(r"Toplumsal Mekân Olarak Mahalle ve Apartman\s*10[1-4]", ln)
            or re.fullmatch(r"10[1-4]", ln)
        ]
        print(f"Markdown running-header leaks: {leaked}")
        assert not leaked, f"Running headers leaked into .md: {leaked}"
        assert "KÜMELENME" in md_op and "Deniz Örnek" in md_op  # heading + title-page byline kept

    print("\n=== 5. Unit Checks: Dot Runs, Footnote Markers, Margin Mask, Gentle Binarization, Strict Languages ===")
    run_unit_restoration_checks()

    print("\n=== 6. 1-bit Journal Scan: Blank Spine Page, Gutter Ticks, Footnote/İ Safety, Metadata ===")
    with tempfile.TemporaryDirectory(prefix="apc_1bit_") as tmp_1bit:
        run_one_bit_scan_checks(Path(tmp_1bit))

    print("\nALL V2 NATIVE APP & CONDITIONAL RESTORATION SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_smoke_tests()
