"""Automatic Page Labels, Two-Tier Automatic TOC, Linearization, Metadata, Health Report & Markdown Export."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from backend.profiles import PageLabelRule

HOMEBREW_PATHS = ["/opt/homebrew/bin", "/usr/local/bin"]


def _tool_env() -> Dict[str, str]:
    env = os.environ.copy()
    parts = [p for p in env.get("PATH", "").split(":") if p]
    for hp in reversed(HOMEBREW_PATHS):
        if hp not in parts:
            parts.insert(0, hp)
    env["PATH"] = ":".join(parts)
    return env


# ---------------------------------------------------------------------------
# Roman Numeral & Page Token Utilities
# ---------------------------------------------------------------------------

_ROMAN_MAP = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_VALID_ROMAN_RE = re.compile(
    r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$",
    re.IGNORECASE,
)


def roman_to_int(token: str) -> Optional[int]:
    s = token.strip().upper()
    if not s or not _VALID_ROMAN_RE.match(s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        val = _ROMAN_MAP[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if 1 <= total <= 250 else None


def int_to_roman(num: int, lower: bool = True) -> str:
    vals = [
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ]
    n = max(1, num)
    res = []
    for v, sym in vals:
        while n >= v:
            res.append(sym)
            n -= v
    out = "".join(res)
    return out.lower() if lower else out


# ---------------------------------------------------------------------------
# 1. Automatic Page Labels Detection
# ---------------------------------------------------------------------------


def _extract_page_number_candidates(page: pymupdf.Page) -> List[Tuple[str, Any, bool]]:
    """Inspect top/bottom 14% header/footer zones for standalone printed page numbers.

    Returns list of (kind: 'arabic'|'roman', value: int, is_upper_roman: bool).
    """
    rect = page.rect
    h = max(1.0, float(rect.height))
    w = max(1.0, float(rect.width))
    top_limit = rect.y0 + h * 0.14
    bot_limit = rect.y0 + h * 0.86

    candidates: List[Tuple[str, Any, bool]] = []
    blocks = page.get_text("blocks")

    for b in blocks:
        if len(b) < 5:
            continue
        x0, y0, x1, y1, txt = b[:5]
        cy = 0.5 * (y0 + y1)
        if not (cy <= top_limit or cy >= bot_limit):
            continue

        for raw_line in txt.splitlines():
            line = raw_line.strip()
            if not line or len(line) > 75:
                continue

            # Clean decorative page markers like "- 14 -", "[xii]", "Page 245", "p. 12", "245 | Author"
            tokens: List[str] = []
            stripped = re.sub(r"^[\[\(\-–—•\s]+|[\]\)\-–—•\s]+$", "", line)
            if len(stripped) <= 10:
                tokens.append(stripped)
            else:
                # Check start or end token of a running header ("245   HISTORY REVIEW" or "INTRODUCTION   12")
                parts = re.split(r"\s{2,}|\s+[|•–—]\s+", stripped)
                if parts:
                    if len(parts[0].strip()) <= 6:
                        tokens.append(parts[0].strip())
                    if len(parts) > 1 and len(parts[-1].strip()) <= 6:
                        tokens.append(parts[-1].strip())
                m_pg = re.match(r"^(?:page|sayfa|p\.|s\.)\s*(\d{1,4}|[ivxlc]{1,8})$", stripped, re.IGNORECASE)
                if m_pg:
                    tokens.append(m_pg.group(1))
                # OCR running headers use single spaces: '102 Deniz Örnek' / 'Mahalle ve Apartman 103'
                if len(stripped.split()) <= 9:
                    m_lead = re.match(r"^(\d{1,4})\s*[|•]?\s+[^\d\s]", stripped)
                    m_trail = re.search(r"[^\d\s]\s+[|•]?\s*(\d{1,4})$", stripped)
                    if m_lead:
                        tokens.append(m_lead.group(1))
                    if m_trail:
                        tokens.append(m_trail.group(1))

            for tok in tokens:
                clean = tok.strip(".,:;()[]-–— ")
                if not clean:
                    continue
                if clean.isdigit():
                    val = int(clean)
                    if 1 <= val <= 9999:
                        candidates.append(("arabic", val, False))
                elif re.fullmatch(r"[ivxlcIVXLC]{1,7}", clean):
                    rval = roman_to_int(clean)
                    if rval is not None and 1 <= rval <= 60:
                        candidates.append(("roman", rval, clean.isupper()))

    return candidates


def detect_automatic_page_labels(
    doc: pymupdf.Document,
    has_cover_page1: bool = False,
) -> List[PageLabelRule]:
    """Automatically detect Cover, Roman numeral front matter, and Arabic start page labels."""
    n_pages = len(doc)
    if n_pages == 0:
        return []

    scan_limit = min(18, n_pages)
    per_page_cands: Dict[int, List[Tuple[str, int, bool]]] = {}
    for idx in range(scan_limit):
        phys = idx + 1
        per_page_cands[phys] = _extract_page_number_candidates(doc[idx])

    # Find consistent Arabic sequence: offset = printed_num - phys_page
    arabic_offset_hits: Dict[int, List[Tuple[int, int]]] = {}
    for phys, cands in per_page_cands.items():
        seen_offsets = set()
        for kind, val, _ in cands:
            if kind == "arabic":
                # Filter standalone 4-digit publication years (1850..2035) unless confirmed by sequence
                off = val - phys
                if off not in seen_offsets:
                    seen_offsets.add(off)
                    arabic_offset_hits.setdefault(off, []).append((phys, val))

    best_arabic_offset: Optional[int] = None
    best_arabic_hits: List[Tuple[int, int]] = []
    for off, hits in arabic_offset_hits.items():
        # Filter out static repeated year numbers (a static year gives decreasing offset each page, so len==1)
        if len(hits) > len(best_arabic_hits):
            best_arabic_hits = hits
            best_arabic_offset = off
        elif len(hits) == len(best_arabic_hits) and best_arabic_offset is not None:
            # Prefer smaller absolute offset or journal sequential pages
            if abs(off) < abs(best_arabic_offset):
                best_arabic_hits = hits
                best_arabic_offset = off

    # Also allow single clear hit on short 1-2 page documents if reasonable (not a 4-digit year 1900-2035)
    arabic_confirmed = False
    if len(best_arabic_hits) >= 2:
        arabic_confirmed = True
    elif len(best_arabic_hits) == 1 and n_pages <= 3:
        _, val = best_arabic_hits[0]
        if not (1850 <= val <= 2035):
            arabic_confirmed = True

    # Find consistent Roman sequence in early front-matter pages
    roman_offset_hits: Dict[int, List[Tuple[int, int, bool]]] = {}
    for phys, cands in per_page_cands.items():
        seen_r = set()
        for kind, val, is_up in cands:
            if kind == "roman":
                off = val - phys
                if off not in seen_r:
                    seen_r.add(off)
                    roman_offset_hits.setdefault(off, []).append((phys, val, is_up))

    best_roman_hits: List[Tuple[int, int, bool]] = []
    best_roman_offset: Optional[int] = None
    for off, hits in roman_offset_hits.items():
        if len(hits) >= 2 and len(hits) > len(best_roman_hits):
            best_roman_hits = hits
            best_roman_offset = off

    rules: List[PageLabelRule] = []

    if arabic_confirmed and best_arabic_offset is not None:
        # Determine where Arabic main text starts
        if best_arabic_offset < 0:
            # Printed page 1 starts at physical page (1 - offset), e.g., offset=-4 -> phys page 5 is printed page 1
            arabic_start_phys = 1 - best_arabic_offset
            arabic_first_num = 1
        else:
            # Journal article or start-at-page-1 (e.g., phys page 1 = printed 245, or cover on 1 + phys 2 = 245)
            first_hit_phys, first_hit_val = min(best_arabic_hits, key=lambda x: x[0])
            if has_cover_page1 and first_hit_phys >= 2:
                arabic_start_phys = 2
                arabic_first_num = 2 + best_arabic_offset
            else:
                arabic_start_phys = 1
                arabic_first_num = max(1, 1 + best_arabic_offset)

        arabic_start_phys = max(1, min(n_pages, arabic_start_phys))

        # Front matter before arabic_start_phys
        if arabic_start_phys > 1:
            if has_cover_page1:
                rules.append(PageLabelRule(start_page=1, style="none", prefix="Cover", first_pagenum=1))
                fm_start = 2
            else:
                fm_start = 1

            if fm_start < arabic_start_phys:
                if best_roman_offset is not None:
                    r_first = max(1, fm_start + best_roman_offset)
                    r_upper = sum(1 for _, _, u in best_roman_hits if u) > len(best_roman_hits) / 2
                    rules.append(
                        PageLabelRule(
                            start_page=fm_start,
                            style="R" if r_upper else "r",
                            prefix="",
                            first_pagenum=r_first,
                        )
                    )
                else:
                    rules.append(PageLabelRule(start_page=fm_start, style="r", prefix="", first_pagenum=1))

        rules.append(
            PageLabelRule(
                start_page=arabic_start_phys,
                style="D",
                prefix="",
                first_pagenum=max(1, arabic_first_num),
            )
        )
        return rules

    # Fallback when no printed numbers are readable on headers/footers:
    if has_cover_page1 and n_pages >= 2:
        return [
            PageLabelRule(start_page=1, style="none", prefix="Cover", first_pagenum=1),
            PageLabelRule(start_page=2, style="D", prefix="", first_pagenum=1),
        ]

    return [PageLabelRule(start_page=1, style="D", prefix="", first_pagenum=1)]


# ---------------------------------------------------------------------------
# 2. Fully Automatic Two-Tier Table of Contents (Bookmarks) Builder
# ---------------------------------------------------------------------------

_TOC_PAGE_TITLE_RE = re.compile(
    r"^\s*(?:table\s+of\s+contents|contents|içindekiler|icindekiler|"
    r"table\s+des\s+mati[èe]res|sommaire|inhaltsverzeichnis|inhalt)\s*$",
    re.IGNORECASE,
)

_TOC_ENTRY_LINE_RE = re.compile(
    r"^(?P<title>.+?)(?:\s*(?:\.{2,}|…+|·{2,}|_{2,}|\s{2,}|\t+)\s*|\s+)(?P<page>\d{1,4}|[ivxlcIVXLC]{1,7})\s*$"
)

_ACADEMIC_HEADING_KEYWORDS_RE = re.compile(
    r"^(?:"
    r"(?:chapter|bölüm|bolum|chapitre|kapitel|part|kısım|kisim|partie|teil|section|appendix|ek|ekler)\b\s*(?:[\dIVXLC]+|[A-Z]|premier|deuxième|troisième|birinci|ikinci)?[:.\-–—\s]*.*|"
    r"(?:abstract|özet|ozet|résumé|zusammenfassung|introduction|giriş|giris|einleitung|"
    r"literature\s+review|background|methodology|methods|materials\s+and\s+methods|yöntem|yontem|"
    r"results|findings|bulgular|discussion|tartışma|tartisma|results\s+and\s+discussion|"
    r"conclusion|conclusions|sonuç|sonuc|sonuç\s+ve\s+değerlendirme|"
    r"references|kaynakça|kaynakca|kaynaklar|bibliography|bibliographie|literatur|literaturverzeichnis|"
    r"acknowledgements|acknowledgments|teşekkür|notes|notlar|dipnotlar|appendices)\s*"
    r")$",
    re.IGNORECASE,
)

_NUMBERED_HEADING_RE = re.compile(
    r"^(?P<num>(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,4}\.))\s+(?P<rest>[A-ZÀ-ÖØ-ÞĞİŞÇÖÜ].{2,95})$"
)

_MASTHEAD_NOISE_RE = re.compile(
    r"^(?:issn\b.*|isbn\b.*|cilt\b.*|sayı\b.*|sayi\b.*|vol\.?\b.*|no\.?\b.*|"
    r"üç\s+ayda\s+bir.*|bahar|yaz|güz|kış|\d{4})$",
    re.IGNORECASE,
)


# Journal issue cover TOCs print article page RANGES ('5-39', '101-127', '(169-177'), often on their own
# OCR line, which the 'Title .... 12' entry regex cannot see.
_PAGE_RANGE_TAIL_RE = re.compile(r"(?:^|\s)[\(\[]?(\d{1,4})\s*[-–—]\s*(\d{1,4})[\)\]]?\s*[.,;:]?\s*$")


def _page_ranges_on_page(page: pymupdf.Page) -> List[Tuple[int, int]]:
    """Return plausible article page ranges (start, end) printed at line ends on a page."""
    ranges: List[Tuple[int, int]] = []
    for raw in page.get_text("text").splitlines():
        m = _PAGE_RANGE_TAIL_RE.search(raw.strip())
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        # Skip year spans like '1979-1983' and reversed / implausibly long spans
        if 1850 <= a <= 2035 and 1850 <= b <= 2035:
            continue
        if b < a or (b - a) > 400:
            continue
        ranges.append((a, b))
    return ranges


def _issue_ranges_exceed_document(
    ranges: List[Tuple[int, int]],
    n_pages: int,
    label_to_page: Dict[str, int],
) -> bool:
    """True when printed article ranges describe a whole journal issue rather than this PDF."""
    if len(ranges) < 3:
        return False
    lo = min(a for a, _ in ranges)
    hi = max(b for _, b in ranges)
    if (hi - lo) > max(int(n_pages * 1.65), n_pages + 10):
        return True
    doc_arabic = sorted(int(k) for k in label_to_page if k.isdigit())
    if len(doc_arabic) >= 2:
        d_lo, d_hi = doc_arabic[0], doc_arabic[-1]
        inside = sum(1 for a, b in ranges if a >= d_lo - 2 and b <= d_hi + 2)
        return (inside / len(ranges)) < 0.55
    return False


def _lists_issue_start_pages(page: pymupdf.Page, n_pages: int) -> bool:
    """True for a cover listing article START pages (7, 33, 51 ... 183) far beyond this PDF's length."""
    numbers: List[int] = []
    for raw in page.get_text("text").splitlines():
        m = re.search(r"(?:^|\s)(\d{1,3})\s*$", raw.strip())
        if m:
            numbers.append(int(m.group(1)))
    if len(numbers) < 6:
        return False
    rising = sum(1 for a, b in zip(numbers, numbers[1:]) if b > a)
    return rising >= 0.75 * (len(numbers) - 1) and max(numbers) > max(n_pages * 2, n_pages + 30)


def detect_journal_issue_cover_pages(
    doc: pymupdf.Document,
    label_to_page: Optional[Dict[str, int]] = None,
) -> set[int]:
    """Detect 0-based leading pages that are a journal-issue cover TOC listing other articles.

    Example: Page 1 lists 'Deniz Örnek ... 101-127' among 9 articles spanning pages 5-180,
    while the PDF itself is a single ~27-page offprint.
    """
    n_pages = len(doc)
    found: set[int] = set()
    if n_pages < 2:
        return found
    for idx in range(min(2, n_pages)):
        ranges = _page_ranges_on_page(doc[idx])
        if len(ranges) >= 4 and _issue_ranges_exceed_document(ranges, n_pages, label_to_page or {}):
            found.add(idx)
            continue
        if idx == 0 and _lists_issue_start_pages(doc[idx], n_pages):
            found.add(idx)
    return found


def _is_all_caps_academic_heading(text: str) -> bool:
    """Detect standalone ALL-CAPS Turkish/English/French/German section headings.

    Supports full Turkish uppercase (Ç, Ğ, İ, Ö, Ş, Ü) and rhetorical question headings
    such as 'APARTMAN NİÇİN İSTENİR?' or 'FİZİKİ MEKÂN OLARAK APARTMAN VE MAHALLE'.
    """
    t = text.strip()
    if len(t) < 4 or len(t) > 95:
        return False
    if _MASTHEAD_NOISE_RE.match(t) or _TOC_PAGE_TITLE_RE.match(t):
        return False
    # Reject lines ending in ordinary sentence continuation punctuation
    if t[-1] in ".,;":
        return False
    words = t.split()
    if len(words) > 13:
        return False

    letters = [c for c in t if c.isalpha()]
    if len(letters) < 4:
        return False
    if (len(letters) / max(1, len(t))) < 0.55:
        return False
    # Reject pure Roman numerals like "II" or "IV" without title text
    if len(words) == 1 and roman_to_int(t.strip(".:")) is not None:
        return False

    # Allow 1 minor OCR lowercase slip (e.g. 'I' read as 'l') on >=10-letter headings; 100% uppercase otherwise
    upper_count = sum(1 for c in letters if c.isupper())
    ratio = upper_count / len(letters)
    if len(letters) >= 10:
        return ratio >= 0.90
    return ratio >= 0.99


def _looks_like_display_title(text: str) -> bool:
    """Accept short capitalized display titles; reject wrapped prose fragments from OCR layers."""
    t = text.strip()
    words = t.split()
    if not words or len(words) > 12:
        return False
    first_alpha = next((c for c in t if c.isalpha()), "")
    if not first_alpha or not first_alpha.isupper():
        return False
    if sum(1 for c in t if c.isalpha()) < 4:
        return False
    if t.endswith(("-", ",", ";", ":")):
        return False
    # Sentence-internal full stops ('... yaşamakta. Böyle ...') indicate running prose
    if re.search(r"[a-zçğıöşü]\.\s+\S", t):
        return False
    return True


def remap_existing_toc(
    source_toc: List[List[Any]],
    source_to_output_page: Dict[int, int],
    output_page_count: int,
) -> List[List[Any]]:
    """Accurately remap an existing PDF outline across excluded pages and 2-up splits."""
    if not source_toc or output_page_count <= 0:
        return []

    sorted_src_keys = sorted(source_to_output_page.keys())
    if not sorted_src_keys:
        return []

    remapped: List[List[Any]] = []
    prev_lvl = 0
    for entry in source_toc:
        if len(entry) < 3:
            continue
        lvl, title, src_p = int(entry[0]), str(entry[1]).strip(), int(entry[2])
        if not title:
            continue
        if src_p in source_to_output_page:
            out_p = source_to_output_page[src_p]
        else:
            # Map to next surviving page if a cover/blank page was dropped
            later = [k for k in sorted_src_keys if k >= src_p]
            out_p = source_to_output_page[later[0]] if later else source_to_output_page[sorted_src_keys[-1]]
        out_p = max(1, min(output_page_count, out_p))

        lvl = 1 if not remapped else max(1, min(lvl, prev_lvl + 1))
        remapped.append([lvl, title, out_p])
        prev_lvl = lvl

    return remapped


def _normalize_toc_hierarchy(raw_entries: List[Tuple[int, str, int]], max_pages: int) -> List[List[Any]]:
    """Clean titles, deduplicate identical consecutive entries, and enforce valid PDF TOC levels."""
    cleaned: List[List[Any]] = []
    prev_level = 0
    seen_pairs = set()

    for lvl, title, page_num in raw_entries:
        t = re.sub(r"\s+", " ", title).strip(" .·…-–—\t")
        # Drop trailing footnote markers on titles ('ve Apartman*', OCR 've Apartman”')
        t = re.sub(r"\s*[*†‡”“\"’']+$", "", t).strip(" .·…-–—\t")
        if len(t) < 2 or len(t) > 140:
            continue
        p = max(1, min(max_pages, int(page_num)))
        key = (t.lower(), p)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        if not cleaned:
            norm_lvl = 1
        else:
            norm_lvl = max(1, min(int(lvl), prev_level + 1, 3))
        cleaned.append([norm_lvl, t, p])
        prev_level = norm_lvl

    return cleaned


_LEADER_CUT_RE = re.compile(r"\s*(?:[\.·…_]{3,}|(?:\.\s){3,}|-{4,})")
_LEADER_NOISE_CHARS = set("ceouns0il1.,:;'\"`~-_")


def _strip_leader_noise(title: str) -> str:
    """Remove dotted-leader residue from a printed-TOC title.

    OCR reads a row of leader dots as dots ('.....'), or as a run of look-alike letters ('cece cee 0000').
    Cut at the first real dot run; then drop a trailing run of three or more noise-looking tokens.
    """
    title = _LEADER_CUT_RE.split(title, maxsplit=1)[0].strip()
    tokens = title.split()
    end = len(tokens)
    while end > 0:
        tok = tokens[end - 1]
        if set(tok.lower()) <= _LEADER_NOISE_CHARS and (len(tok) <= 3 or len(set(tok.lower())) <= 6):
            end -= 1
        else:
            break
    if len(tokens) - end >= 3:
        title = " ".join(tokens[:end])
    return title.strip()


def _parse_tier1_printed_toc(
    doc: pymupdf.Document,
    label_to_page: Dict[str, int],
) -> Tuple[List[List[Any]], set[int]]:
    """Tier 1: Detect printed Table of Contents pages and parse entries + hierarchy + page offset.

    Also detects Journal Issue Cover TOCs (where Page 1 lists an entire journal issue like 5-180
    while the PDF only contains a single offprint article like 101-127), rejecting unrelated
    articles and returning rejected_issue_cover_pages so Tier 2 ignores the issue cover too.
    """
    n_pages = len(doc)
    if n_pages < 2:
        return [], set()

    # Journal-Issue Cover TOC printed as page ranges (one range per OCR line) -> reject, fall through to Tier 2
    issue_cover_pages = detect_journal_issue_cover_pages(doc, label_to_page)
    if issue_cover_pages:
        return [], issue_cover_pages

    # Check front matter (first 25 pages) and back matter (last 8 pages, common for French Table des matières)
    search_indices = list(range(min(25, n_pages)))
    for back_idx in range(max(0, n_pages - 8), n_pages):
        if back_idx not in search_indices:
            search_indices.append(back_idx)

    toc_page_indices: List[int] = []
    for idx in search_indices:
        lines = [ln.strip() for ln in doc[idx].get_text("text").splitlines() if ln.strip()]
        head_lines = lines[:10]
        has_toc_header = any(_TOC_PAGE_TITLE_RE.match(ln) for ln in head_lines)
        # Page 1 of a journal issue may list 4+ 'Title / Author ... PageNum' lines even under a journal masthead
        p1_entry_matches = sum(1 for ln in lines if _TOC_ENTRY_LINE_RE.match(ln)) if idx == 0 else 0
        if has_toc_header or (idx == 0 and p1_entry_matches >= 4):
            toc_page_indices.append(idx)
            for cont in range(idx + 1, min(n_pages, idx + 5)):
                c_lines = [ln.strip() for ln in doc[cont].get_text("text").splitlines() if ln.strip()]
                if not c_lines:
                    break
                matches = sum(1 for ln in c_lines if _TOC_ENTRY_LINE_RE.match(ln))
                if matches >= 3 and (matches / max(1, len(c_lines))) >= 0.30:
                    if cont not in toc_page_indices:
                        toc_page_indices.append(cont)
                else:
                    break
            break

    if not toc_page_indices:
        return [], set()

    parsed_rows: List[Tuple[float, str, str]] = []  # (x0, clean_title, page_token)
    for idx in toc_page_indices:
        p_dict = doc[idx].get_text("dict")
        visual_lines: List[Tuple[float, float, str]] = []
        for blk in p_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                bbox = ln.get("bbox", [0, 0, 0, 0])
                txt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                if txt:
                    visual_lines.append((float(bbox[1]), float(bbox[0]), txt))

        visual_lines.sort(key=lambda item: (round(item[0] / 5.0), item[1]))

        merged_lines: List[Tuple[float, str]] = []
        i = 0
        while i < len(visual_lines):
            y0, x0, txt = visual_lines[i]
            j = i + 1
            combined = txt
            while j < len(visual_lines) and abs(visual_lines[j][0] - y0) <= 6.0:
                combined = f"{combined}   {visual_lines[j][2]}"
                j += 1
            merged_lines.append((x0, combined))
            i = j

        for x0, line in merged_lines:
            if _TOC_PAGE_TITLE_RE.match(line.strip()):
                continue
            m = _TOC_ENTRY_LINE_RE.match(line.strip())
            if not m:
                continue
            raw_title = _strip_leader_noise(re.sub(r"[\.·…_]{2,}\s*$", "", m.group("title")).strip())
            page_tok = m.group("page").strip()
            if len(raw_title) < 2 or raw_title.isdigit():
                continue
            # Ignore 4-digit year lines like "Bahar 1989" unless page_tok is within plausible bounds
            if page_tok.isdigit() and 1880 <= int(page_tok) <= 2035 and n_pages < 500:
                continue
            parsed_rows.append((x0, raw_title, page_tok))

    if len(parsed_rows) < 2:
        return [], set()

    # Validate parsed printed page range against the PDF's actual printed page range & physical page count!
    arabic_nums = [int(pt) for _, _, pt in parsed_rows if pt.isdigit()]
    doc_arabic_labels = sorted(int(k) for k in label_to_page.keys() if k.isdigit())

    if arabic_nums:
        page_span = max(arabic_nums) - min(arabic_nums)
        # Rule 1: Span vastly exceeds physical document length (e.g., issue pages 5..180 in a 27-page PDF)
        if len(arabic_nums) >= 3 and page_span > max(int(n_pages * 1.65), n_pages + 10):
            return [], set(toc_page_indices)

        # Rule 2: Document has specific journal page labels (e.g. 101..127), check overlap ratio
        if len(doc_arabic_labels) >= 2:
            min_lbl, max_lbl = doc_arabic_labels[0], doc_arabic_labels[-1]
            # Only enforce strict label-window match when labels represent an interior offprint or known range
            if min_lbl > 5 or max_lbl <= n_pages + 5:
                in_range = sum(1 for n in arabic_nums if (min_lbl - 2) <= n <= (max_lbl + 2))
                if (in_range / len(arabic_nums)) < 0.55:
                    return [], set(toc_page_indices)

    x0_vals = sorted(r[0] for r in parsed_rows)
    base_x0 = x0_vals[max(0, len(x0_vals) // 5)]

    inferred_offset = 0
    if not label_to_page or all(k == str(v) for k, v in label_to_page.items()):
        offsets_found: List[int] = []
        for _, t_title, p_tok in parsed_rows[:6]:
            if p_tok.isdigit():
                p_num = int(p_tok)
                words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĞğİıŞş]{4,}", t_title)][:3]
                if not words:
                    continue
                for p_idx in range(n_pages):
                    if p_idx in toc_page_indices:
                        continue
                    ptxt = doc[p_idx].get_text("text").lower()
                    if all(w in ptxt for w in words):
                        offsets_found.append((p_idx + 1) - p_num)
                        break
        if offsets_found:
            inferred_offset = Counter(offsets_found).most_common(1)[0][0]
        elif toc_page_indices[0] < n_pages // 2:
            first_arabic = next((int(pt) for _, _, pt in parsed_rows if pt.isdigit()), None)
            if first_arabic == 1 and (toc_page_indices[-1] + 2) <= n_pages:
                inferred_offset = (toc_page_indices[-1] + 2) - 1

    raw_toc: List[Tuple[int, str, int]] = []
    for x0, title, page_tok in parsed_rows:
        lvl = 1
        if re.match(r"^\d+\.\d+\.\d+", title):
            lvl = 3
        elif re.match(r"^\d+\.\d+\b", title) or (x0 - base_x0) >= 16.0:
            lvl = 2
        if re.match(r"^(?:part|kısım|partie|teil)\b", title, re.IGNORECASE):
            lvl = 1

        tok_low = page_tok.lower()
        if tok_low in label_to_page:
            phys_p = label_to_page[tok_low]
        elif page_tok.isdigit():
            phys_p = int(page_tok) + inferred_offset
            if phys_p < 1 or phys_p > n_pages + 1:
                continue
        else:
            rval = roman_to_int(page_tok)
            phys_p = rval if rval is not None else 1

        raw_toc.append((lvl, title, max(1, min(n_pages, phys_p))))

    return _normalize_toc_hierarchy(raw_toc, n_pages), set()


def _detect_tier2_structural_headings(
    doc: pymupdf.Document,
    skip_page_indices: Optional[set[int]] = None,
) -> List[List[Any]]:
    """Tier 2: Scan full document blocks for structural academic & ALL-CAPS Turkish headings."""
    n_pages = len(doc)
    if n_pages == 0:
        return []

    skip_set = skip_page_indices or set()

    # First pass: collect span font sizes & repeated top/bottom running headers
    font_sizes: List[float] = []
    top_line_counts: Counter[str] = Counter()

    for idx in range(n_pages):
        if idx in skip_set:
            continue
        page = doc[idx]
        h = max(1.0, float(page.rect.height))
        p_dict = page.get_text("dict")
        for blk in p_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                bbox = ln.get("bbox", [0, 0, 0, 0])
                spans = ln.get("spans", [])
                txt = "".join(s.get("text", "") for s in spans).strip()
                if not txt:
                    continue
                if bbox[1] <= page.rect.y0 + h * 0.12 and len(txt) <= 85:
                    norm_h = re.sub(r"\d+", "", txt.lower()).strip()
                    if len(norm_h) >= 4:
                        top_line_counts[norm_h] += 1
                for sp in spans:
                    sz = float(sp.get("size", 0.0))
                    if sz > 4.0 and len(sp.get("text", "").strip()) >= 3:
                        font_sizes.append(sz)

    median_size = float(sorted(font_sizes)[len(font_sizes) // 2]) if font_sizes else 11.0
    running_headers = {k for k, c in top_line_counts.items() if c >= 2 and n_pages >= 3}

    candidates: List[Tuple[int, str, int]] = []

    for idx in range(n_pages):
        if idx in skip_set:
            continue
        phys_p = idx + 1
        page = doc[idx]
        h = max(1.0, float(page.rect.height))
        p_dict = page.get_text("dict")
        # (candidate index, bottom y, font size) of the last display title on this page, so a title that
        # OCR split into separate blocks ('Toplumsal Mekân Olarak' / 'Mahalle ve Apartman*') is merged.
        last_display: Optional[Tuple[int, float, float]] = None

        for blk in p_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            lines = blk.get("lines", [])
            if not lines:
                continue

            # Pre-extract line strings & sizes in this block
            line_infos: List[Tuple[List[float], str, float]] = []
            for ln in lines:
                bbox = ln.get("bbox", [0, 0, 0, 0])
                spans = ln.get("spans", [])
                t = re.sub(r"\s+", " ", "".join(s.get("text", "") for s in spans)).strip()
                sz = max((float(s.get("size", median_size)) for s in spans), default=median_size)
                if t:
                    line_infos.append((bbox, t, sz))

            if not line_infos:
                continue

            # Check if a standalone 2-line block is a wrapped ALL-CAPS heading
            # (e.g. "FİZİKİ MEKÂN OLARAK\nAPARTMAN VE MAHALLE")
            if len(line_infos) == 2:
                b0, t0, sz0 = line_infos[0]
                b1, t1, sz1 = line_infos[1]
                if (
                    b0[1] > page.rect.y0 + h * 0.08
                    and b1[1] < page.rect.y0 + h * 0.89
                    and _is_all_caps_academic_heading(t0)
                    and _is_all_caps_academic_heading(t1)
                ):
                    merged_caps = f"{t0} {t1}"
                    norm_m = re.sub(r"\d+", "", merged_caps.lower()).strip()
                    if norm_m not in running_headers and len(merged_caps) <= 125:
                        candidates.append((1, merged_caps, phys_p))
                        continue

            # Examine standalone short blocks (1-2 lines) or an isolated heading at top of a block
            for ln_idx, (bbox, text, line_size) in enumerate(line_infos[:2]):
                if len(line_infos) > 2:
                    if ln_idx > 0:
                        break
                    # Only accept line 0 of a multi-line block if it has clear vertical gap or larger font or ALL-CAPS
                    next_bbox, next_txt, _ = line_infos[1]
                    line_h = max(1.0, bbox[3] - bbox[1])
                    gap_below = next_bbox[1] - bbox[3]
                    has_visual_break = (
                        gap_below >= line_h * 0.45
                        or line_size >= median_size * 1.15
                        or (_is_all_caps_academic_heading(text) and not _is_all_caps_academic_heading(next_txt))
                    )
                    if not has_visual_break:
                        break

                if bbox[1] >= page.rect.y0 + h * 0.90:
                    continue
                if len(text) < 3 or len(text) > 110:
                    continue

                # Skip top running header zone (top 9%) unless it's a large main title
                if bbox[1] <= page.rect.y0 + h * 0.09 and line_size < median_size * 1.28:
                    continue

                norm_top = re.sub(r"\d+", "", text.lower()).strip()
                if norm_top in running_headers:
                    continue
                # A top-of-page row carrying this page's own number is a running header, however OCR garbled it
                page_label = (page.get_label() or "").strip()
                if page_label.isdigit() and bbox[1] <= page.rect.y0 + h * 0.10:
                    row_text = " ".join(
                        t for b, t, _ in line_infos if min(b[3], bbox[3]) - max(b[1], bbox[1]) > 0
                    )
                    if re.search(rf"(?:^{page_label}\s+\D|\D\s+{page_label}$)", row_text):
                        continue

                alpha_chars = sum(1 for c in text if c.isalpha())
                if alpha_chars < 3 or (alpha_chars / max(1, len(text))) < 0.52:
                    continue

                # Allow '?' for question headings ('APARTMAN NİÇİN İSTENİR?'), reject ordinary '.,;' endings
                if text[-1] in ".,;" and not _ACADEMIC_HEADING_KEYWORDS_RE.match(text):
                    continue

                is_standalone_block = len(line_infos) <= 2

                # Match 1: Explicit multilingual academic heading keyword
                if _ACADEMIC_HEADING_KEYWORDS_RE.match(text):
                    lvl = 2 if re.match(r"^(?:section)\b", text, re.IGNORECASE) else 1
                    candidates.append((lvl, text, phys_p))
                    break

                # Match 2: Numbered section heading ("1. Introduction", "1.1 Historical Context", "II. Methods")
                m_num = _NUMBERED_HEADING_RE.match(text)
                is_footnote_text = bool(m_num) and "." not in m_num.group("num") and len(text) > 45
                if m_num and not is_footnote_text and (is_standalone_block or line_size >= median_size * 1.08):
                    num_part = m_num.group("num").rstrip(".")
                    lvl = min(3, 1 + num_part.count("."))
                    candidates.append((lvl, text, phys_p))
                    break

                # Match 3: Standalone ALL-CAPS Turkish / multilingual section heading
                if _is_all_caps_academic_heading(text):
                    candidates.append((1, text, phys_p))
                    break

                # Match 4: Distinctly larger standalone display heading.
                # OCR text layers carry noisy per-line font sizes, so reject anything that reads like a
                # wrapped prose fragment ('mamıştır. Sanıyorum ...', 'iti', '‘ taşma ve ...').
                if (
                    is_standalone_block
                    and line_size >= median_size * 1.26
                    and bbox[1] <= page.rect.y0 + h * 0.65
                    and _looks_like_display_title(text)
                ):
                    lvl = 1 if line_size >= median_size * 1.42 else 2
                    title_txt = text
                    # Merge a wrapped 2-line display title ('Toplumsal Mekân Olarak Mahalle' + 've Apartman*')
                    title_bottom = float(bbox[3])
                    if ln_idx == 0 and len(line_infos) == 2:
                        _b1, t1, sz1 = line_infos[1]
                        if sz1 >= line_size * 0.85 and len(t1.split()) <= 8 and not t1.rstrip().endswith((".", ",", ";")):
                            title_txt = f"{text} {t1}"
                            title_bottom = float(_b1[3])
                    if last_display is not None:
                        prev_i, prev_bottom, prev_size = last_display
                        gap = float(bbox[1]) - prev_bottom
                        if -2.0 <= gap <= line_size * 1.1 and abs(line_size - prev_size) <= prev_size * 0.18:
                            p_lvl, p_txt, p_pg = candidates[prev_i]
                            candidates[prev_i] = (p_lvl, f"{p_txt} {title_txt}", p_pg)
                            last_display = (prev_i, title_bottom, prev_size)
                            break
                    candidates.append((lvl, title_txt, phys_p))
                    last_display = (len(candidates) - 1, title_bottom, line_size)
                    break

    return _normalize_toc_hierarchy(candidates, n_pages)


def build_automatic_toc(
    doc: pymupdf.Document,
    label_to_page: Dict[str, int],
    remapped_source_toc: Optional[List[List[Any]]] = None,
    has_cover_page1: bool = False,
) -> Tuple[List[List[Any]], str]:
    """Build clickable nested TOC via Existing Outline -> Tier 1 Printed TOC -> Tier 2 Heading Detector.

    Returns (toc_entries, source_tier_name).
    """
    if remapped_source_toc and len(remapped_source_toc) >= 2:
        return remapped_source_toc, "preserved_source_outline"

    tier1, rejected_issue_cover_pages = _parse_tier1_printed_toc(doc, label_to_page=label_to_page)
    if len(tier1) >= 2:
        return tier1, "tier1_printed_toc"

    skip_for_tier2 = set(rejected_issue_cover_pages)
    if has_cover_page1 and len(doc) >= 2:
        skip_for_tier2.add(0)

    tier2 = _detect_tier2_structural_headings(doc, skip_page_indices=skip_for_tier2)
    if tier2:
        return tier2, "tier2_heading_detector"

    if tier1:
        return tier1, "tier1_printed_toc"
    if remapped_source_toc:
        return remapped_source_toc, "preserved_source_outline"
    return [], "none"


def format_toc_as_bookmarks_text(
    toc: List[List[Any]],
    doc: Optional[pymupdf.Document] = None,
) -> str:
    """Format PyMuPDF [[level, title, page], ...] into user-editable 'Title | PageLabel' lines."""
    lines: List[str] = []
    for entry in toc:
        if len(entry) < 3:
            continue
        lvl, title, phys_p = int(entry[0]), str(entry[1]).strip(), int(entry[2])
        indent = "  " * max(0, lvl - 1)
        bullet = "- " if lvl > 1 else ""
        page_disp = str(phys_p)
        if doc is not None and 1 <= phys_p <= len(doc):
            lbl = (doc[phys_p - 1].get_label() or "").strip()
            if lbl:
                page_disp = lbl
        lines.append(f"{indent}{bullet}{title} | {page_disp}")
    return "\n".join(lines)


def parse_bookmarks_text(
    bookmarks_text: str,
    page_count: int,
    label_to_page: Optional[Dict[str, int]] = None,
) -> List[List[Any]]:
    """Parse 'Title | Page' lines (supporting spaces/'-' nesting) into PyMuPDF TOC entries."""
    if not bookmarks_text or not bookmarks_text.strip() or page_count <= 0:
        return []

    label_lookup: Dict[str, int] = {}
    if label_to_page:
        for k, v in label_to_page.items():
            label_lookup[k.strip().lower()] = v

    toc: List[List[Any]] = []
    prev_level = 0

    for raw_line in bookmarks_text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue

        expanded = raw_line.replace("\t", "  ")
        stripped_left = expanded.lstrip(" ")
        indent_spaces = len(expanded) - len(stripped_left)
        level = 1 + (indent_spaces // 2)

        bullet_match = re.match(r"^([-*•]+)\s+(.*)$", stripped_left)
        if bullet_match:
            bullets = bullet_match.group(1)
            body = bullet_match.group(2).strip()
            if indent_spaces == 0:
                level = 1 + len(bullets)
            else:
                level = max(2, level + (len(bullets) - 1))
        else:
            body = stripped_left.strip()

        if "|" not in body:
            continue
        title, page_spec = body.rsplit("|", 1)
        title = title.strip()
        page_spec = page_spec.strip()
        if not title or not page_spec:
            continue

        page_num: Optional[int] = None
        spec_key = page_spec.lower()
        if spec_key in label_lookup:
            page_num = label_lookup[spec_key]
        else:
            m_int = re.search(r"\d+", page_spec)
            if m_int:
                page_num = int(m_int.group(0))

        if page_num is None:
            continue
        page_num = max(1, min(page_count, page_num))

        level = 1 if not toc else max(1, min(level, prev_level + 1))
        toc.append([level, title, page_num])
        prev_level = level

    return toc


# ---------------------------------------------------------------------------
# 3. Clean Metadata, Academic Navigation Application & qpdf --linearize
# ---------------------------------------------------------------------------

_JUNK_METADATA_RE = re.compile(
    r"^(?:untitled.*|scanner[_\-\s]?\d*.*|scan[_\-\s]?\d*.*|microsoft\s+word\s*-.*|"
    r".*\.(?:pdf|doc|docx|indd|qxd|ps|tif|tiff)|document\d*|page\s*\d+)$",
    re.IGNORECASE,
)

_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")


def extract_clean_document_metadata(
    doc: pymupdf.Document,
    fallback_stem: str,
    skip_page_indices: Optional[set[int]] = None,
) -> Dict[str, str]:
    """Clean junk scanner metadata and extract clean Title / Author / DOI when reliably present."""
    skip = skip_page_indices or set()
    orig = doc.metadata or {}
    raw_title = (orig.get("title") or "").strip()
    raw_author = (orig.get("author") or "").strip()
    raw_subject = (orig.get("subject") or "").strip()

    title = "" if (not raw_title or _JUNK_METADATA_RE.match(raw_title)) else raw_title
    author = "" if (not raw_author or _JUNK_METADATA_RE.match(raw_author)) else raw_author
    # Course-pack style file names ('3. hafta-...') or the file stem are not real titles
    if title and (title == fallback_stem or re.search(r"\bhafta\b|^\d{1,2}\s*[.\-_]", title, re.IGNORECASE)):
        title = ""

    opening_title, opening_author = detect_article_title_author(doc, skip_page_indices=skip)
    if opening_title and not title:
        title = opening_title
    if opening_author and not author:
        author = opening_author

    # Scan pages 1-2 for DOI and prominent display title if title is missing
    found_doi = ""
    for idx in range(min(2, len(doc))):
        txt = doc[idx].get_text("text")
        m_doi = _DOI_RE.search(txt)
        if m_doi and not found_doi:
            found_doi = m_doi.group(1).rstrip(".,;)")

    if not title and len(doc) > 0:
        # Pick largest clean alphabetic heading on page 1 (or page 2 if page 1 is sparse cover)
        best_line = ""
        best_sz = 0.0
        title_pages = [i for i in range(len(doc)) if i not in skip][:2]
        for idx in title_pages:
            p_dict = doc[idx].get_text("dict")
            for blk in p_dict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", []):
                    spans = ln.get("spans", [])
                    t = re.sub(r"\s+", " ", "".join(s.get("text", "") for s in spans)).strip()
                    if 5 <= len(t) <= 120 and sum(c.isalpha() for c in t) >= 4:
                        if not _JUNK_METADATA_RE.match(t) and "jstor" not in t.lower():
                            sz = max((float(s.get("size", 0.0)) for s in spans), default=0.0)
                            if sz > best_sz:
                                best_sz = sz
                                best_line = t
            if best_line:
                break
        title = best_line or fallback_stem.replace("_", " ").strip()

    subject = raw_subject
    if found_doi and found_doi not in subject:
        subject = f"DOI: {found_doi}" if not subject else f"{subject} | DOI: {found_doi}"

    return {
        "title": title,
        "author": author,
        "subject": subject,
        "doi": found_doi,
        "producer": "AcademicPDFCleaner (macOS Offline Studio)",
        "creator": "AcademicPDFCleaner",
    }


def apply_navigation_and_linearize(
    input_pdf: Path,
    output_pdf: Path,
    page_label_rules: List[PageLabelRule],
    bookmarks_text: str,
    auto_page_labels: bool = True,
    auto_toc: bool = True,
    has_cover_page1: bool = False,
    remapped_source_toc: Optional[List[List[Any]]] = None,
    linearize: bool = True,
    fallback_stem: str = "Document",
) -> Dict[str, Any]:
    """Embed Page Labels, Clickable TOC, Clean Metadata, and run qpdf --linearize."""
    doc = pymupdf.open(str(input_pdf))
    temp_saved = input_pdf.parent / f"{input_pdf.stem}_nav.pdf"
    try:
        page_count = len(doc)

        # A leading journal-issue cover TOC (pages 5-180 listed for a single offprint) acts as a cover page
        issue_cover_pages = detect_journal_issue_cover_pages(doc)
        has_cover_page1 = has_cover_page1 or (0 in issue_cover_pages)

        # 1. Page Labels (user rules take precedence; else auto-detect)
        effective_rules = list(page_label_rules)
        auto_labels_used = False
        if not effective_rules and auto_page_labels and page_count > 0:
            effective_rules = detect_automatic_page_labels(doc, has_cover_page1=has_cover_page1)
            auto_labels_used = True

        applied_labels: List[Dict[str, Any]] = []
        if effective_rules and page_count > 0:
            by_start: Dict[int, PageLabelRule] = {}
            for rule in effective_rules:
                sp0 = max(0, min(page_count - 1, rule.start_page - 1))
                by_start[sp0] = rule
            if 0 not in by_start:
                by_start[0] = PageLabelRule(start_page=1, style="D", prefix="", first_pagenum=1)

            for sp0 in sorted(by_start.keys()):
                rule = by_start[sp0]
                applied_labels.append(
                    {
                        "startpage": sp0,
                        "prefix": rule.prefix,
                        "firstpagenum": rule.first_pagenum,
                        "style": "" if rule.style == "none" else rule.style,
                    }
                )
            doc.set_page_labels(applied_labels)

        label_to_page: Dict[str, int] = {}
        for idx in range(page_count):
            lbl = (doc[idx].get_label() or "").strip()
            if lbl and lbl.lower() not in label_to_page:
                label_to_page[lbl.lower()] = idx + 1

        # 2. Clickable TOC / Bookmarks (manual text takes precedence; else two-tier auto-TOC)
        toc_source = "manual"
        if bookmarks_text and bookmarks_text.strip():
            toc = parse_bookmarks_text(bookmarks_text, page_count, label_to_page=label_to_page)
        elif auto_toc:
            toc, toc_source = build_automatic_toc(
                doc,
                label_to_page=label_to_page,
                remapped_source_toc=remapped_source_toc,
                has_cover_page1=has_cover_page1,
            )
        else:
            toc = []
            toc_source = "disabled"

        # A title wrapped over two lines ('..., Sorunu,' / 'Dayanışma ...') becomes one full-title bookmark
        if toc and toc_source == "tier2_heading_detector":
            full_title = detect_article_title_author(doc, skip_page_indices=issue_cover_pages)[0]
            for entry in toc:
                if (
                    full_title
                    and len(entry[1]) >= 10
                    and entry[1] != full_title
                    and _fold_diacritics(entry[1]) in _fold_diacritics(full_title)
                ):
                    entry[1] = full_title
                    break

        if toc:
            doc.set_toc(toc)

        formatted_bookmarks = format_toc_as_bookmarks_text(toc, doc=doc) if toc else (bookmarks_text or "")

        # 3. Clean Metadata
        clean_meta = extract_clean_document_metadata(
            doc, fallback_stem=fallback_stem, skip_page_indices=issue_cover_pages
        )
        doc.set_metadata(
            {
                "title": clean_meta["title"],
                "author": clean_meta["author"],
                "subject": clean_meta["subject"],
                "producer": clean_meta["producer"],
                "creator": clean_meta["creator"],
            }
        )

        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        save_target = temp_saved if linearize else output_pdf
        doc.save(str(save_target), garbage=3, deflate=True)
    finally:
        doc.close()

    # 4. Fast Web View Linearization via qpdf --linearize
    is_linearized = False
    if linearize:
        env = _tool_env()
        qpdf_bin = shutil.which("qpdf", path=env["PATH"])
        if qpdf_bin:
            proc = subprocess.run(
                [qpdf_bin, "--linearize", str(temp_saved), str(output_pdf)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            # qpdf exit code 0 = success, 3 = succeeded with minor PDF warnings
            if proc.returncode in (0, 3) and output_pdf.exists() and output_pdf.stat().st_size > 0:
                is_linearized = True
                temp_saved.unlink(missing_ok=True)
            else:
                shutil.move(str(temp_saved), str(output_pdf))
        else:
            shutil.move(str(temp_saved), str(output_pdf))

    return {
        "page_count": page_count,
        "bookmarks_count": len(toc),
        "toc_source": toc_source,
        "bookmarks_text": formatted_bookmarks,
        "page_label_ranges": len(applied_labels),
        "page_label_rules": [r.model_dump() for r in effective_rules],
        "auto_labels_used": auto_labels_used,
        "linearized": is_linearized,
        "metadata": clean_meta,
    }


# ---------------------------------------------------------------------------
# 4. Column-Aware, De-Hyphenated Clean Markdown (.md) Export
# ---------------------------------------------------------------------------


def _dehyphenate_paragraph(text: str) -> str:
    """Repair end-of-line soft word-wrap hyphens while keeping real compound words intact."""
    # Margin marks OCR'd after a line-end hyphen ('kopar-)', 'göster->') must not block de-hyphenation
    text = re.sub(r"(?<=[A-Za-zÀ-ÖØ-öø-ÿĞğİıŞş])([-‐‑])[ \t]*[)>»›〉く:;|]+[ \t]*(?=\n|$)", r"\1", text)
    # A capital-I author initial misread as digit one ('Kara, 1. (1966)')
    text = re.sub(r"(\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+, )1\.(?= ?\(1[89]\d\d)", r"\1I.", text)
    # Join 'sos-\nyoloji' or 'histor-\nical' where continuation starts with lowercase letter
    joined = re.sub(
        r"([A-Za-zÀ-ÖØ-öø-ÿĞğİıŞş]{2,})[-‐‑]\s*\n\s*([a-zà-öø-ÿğıüşçö]{2,})",
        r"\1\2",
        text,
    )
    # Collapse remaining single line-wrap newlines inside a paragraph block into spaces
    lines = [ln.strip() for ln in joined.splitlines() if ln.strip()]
    return " ".join(lines)


def _order_page_blocks_column_aware(
    blocks: List[Tuple[float, float, float, float, str]],
    page_width: float,
) -> List[str]:
    """Order text blocks preserving 2-column academic reading order when two columns exist."""
    if len(blocks) <= 2:
        return [b[4] for b in sorted(blocks, key=lambda b: (b[1], b[0]))]

    mid_x = page_width * 0.50
    left_margin_cut = page_width * 0.53
    right_margin_cut = page_width * 0.47

    left_col = []
    right_col = []
    spanning = []

    for b in blocks:
        x0, y0, x1, y1, txt = b
        bw = x1 - x0
        if x1 <= left_margin_cut and bw <= page_width * 0.50:
            left_col.append(b)
        elif x0 >= right_margin_cut and bw <= page_width * 0.50:
            right_col.append(b)
        else:
            spanning.append((b, 0.5 * (y0 + y1)))

    # Treat as 2-column page only when BOTH columns carry substantial, vertically overlapping text.
    # (Short headings / page numbers on either side of a 1-column page must not trigger column order.)
    def _chars(items: List[Tuple[float, float, float, float, str]]) -> int:
        return sum(len(b[4]) for b in items)

    total_chars = max(1, _chars(blocks))
    is_two_col = len(left_col) >= 2 and len(right_col) >= 2
    if is_two_col:
        l_top, l_bot = min(b[1] for b in left_col), max(b[3] for b in left_col)
        r_top, r_bot = min(b[1] for b in right_col), max(b[3] for b in right_col)
        overlap = max(0.0, min(l_bot, r_bot) - max(l_top, r_top))
        shorter = max(1.0, min(l_bot - l_top, r_bot - r_top))
        is_two_col = (
            _chars(left_col) >= 0.22 * total_chars
            and _chars(right_col) >= 0.22 * total_chars
            and overlap >= 0.40 * shorter
        )
    if is_two_col:
        col_top_y = min(min(b[1] for b in left_col), min(b[1] for b in right_col))
        col_bot_y = max(max(b[3] for b in left_col), max(b[3] for b in right_col))

        top_span = [b for b, cy in spanning if cy < col_top_y + 12.0]
        mid_or_bot_span = [b for b, cy in spanning if cy >= col_top_y + 12.0]

        ordered = (
            sorted(top_span, key=lambda b: (b[1], b[0]))
            + sorted(left_col, key=lambda b: (b[1], b[0]))
            + sorted(right_col, key=lambda b: (b[1], b[0]))
            + sorted(mid_or_bot_span, key=lambda b: (b[1], b[0]))
        )
        return [b[4] for b in ordered]

    return [b[4] for b in sorted(blocks, key=lambda b: (b[1], b[0]))]


_PAGE_NUM_ONLY_RE = re.compile(
    r"[\[\(\-–—|•\s]*(?:page|sayfa|p\.|s\.)?\s*(?:\d{1,4}|[ivxlcIVXLC]{1,7})[\]\)\-–—|•\s]*", re.I
)
# 'Page number + short author/journal name' header, e.g. '101 Deniz Örnek' or 'Pierre Durand 100'
_NUM_PLUS_NAME_RE = re.compile(
    r"^(?:\d{1,4}\s+[A-ZÇĞİÖŞÜ][\w.\-’' ]{2,60}|[A-ZÇĞİÖŞÜ][\w.\-’' ]{2,60}\s+\d{1,4})$"
)


def _norm_running_line(txt: str) -> str:
    # Diacritics folded: OCR reads the same header as 'Deniz' on one page and 'Denız' on the next
    return re.sub(r"[\d\s\-–—|•.]+", " ", _fold_diacritics(txt.strip())).strip()


def _page_hf_bands(page: pymupdf.Page) -> Tuple[float, float]:
    """Return (header_max_cy, footer_min_cy) page-relative bands for running headers/footers.

    Bands follow the page's own topmost / bottommost text lines (scans place running headers anywhere
    from 3% to 13% of the height), capped to the top 18% / bottom 18% of the page.
    """
    h = max(1.0, float(page.rect.height))
    tops: List[float] = []
    bots: List[float] = []
    heights: List[float] = []
    for blk in page.get_text("dict").get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            lb = ln.get("bbox", [0, 0, 0, 0])
            if "".join(s.get("text", "") for s in ln.get("spans", [])).strip():
                tops.append(float(lb[1]) - page.rect.y0)
                bots.append(float(lb[3]) - page.rect.y0)
                heights.append(max(1.0, float(lb[3]) - float(lb[1])))
    if not tops:
        return h * 0.09, h * 0.93
    line_h = float(sorted(heights)[len(heights) // 2])
    # Relative to the page's own top/bottom text (tight-cropped pages have no fixed 9% header zone)
    header_max = min(h * 0.18, min(tops) + 2.6 * line_h)
    footer_min = max(h * 0.82, max(bots) - 2.6 * line_h)
    return header_max, footer_min


def _line_zone(page: pymupdf.Page, bbox: Any, bands: Optional[Tuple[float, float]] = None) -> str:
    """Classify a line as 'header', 'footer', or 'body' by vertical position within page bands."""
    header_max, footer_min = bands if bands is not None else _page_hf_bands(page)
    cy = 0.5 * (float(bbox[1]) + float(bbox[3])) - page.rect.y0
    if cy <= header_max:
        return "header"
    if cy >= footer_min:
        return "footer"
    return "body"


def _page_text_lines(page: pymupdf.Page) -> List[Tuple[float, float, float, float, str, str]]:
    bands = _page_hf_bands(page)
    out = []
    for blk in page.get_text("dict").get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            lb = ln.get("bbox", [0, 0, 0, 0])
            txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
            if txt:
                out.append((lb[0], lb[1], lb[2], lb[3], txt, _line_zone(page, lb, bands)))
    return out


def _is_running_header_line(txt: str, repeated_hf: set) -> bool:
    t = txt.strip()
    if _PAGE_NUM_ONLY_RE.fullmatch(t):
        return True
    if _norm_running_line(t) in repeated_hf:
        return True
    return bool(_NUM_PLUS_NAME_RE.match(t)) and len(t.split()) <= 6


_DETACHED_TAIL_RE = re.compile(r"^(?:\(\s*\d{4}\s*[-–—]\s*\d{2,4}\s*\)|[\)\]\.,;:'\"’”]{1,3})$")
_NAME_LINE_RE = re.compile(
    r"^[A-ZÇĞİÖŞÜÂÎ][\w.’'\-]*(?:\s+(?:ve\s+|and\s+)?[A-ZÇĞİÖŞÜÂÎ][\w.’'\-]*){1,4}\s*[*†‡”“\"’'`°]{0,3}$"
)


def _attach_detached_tails(blocks: List[Tuple[float, float, float, float, str]]) -> List[Tuple[float, float, float, float, str]]:
    """Re-attach trailing '(1980-1988)' / lone punctuation blocks to the line they belong to."""
    out = list(blocks)
    for tail in [b for b in blocks if _DETACHED_TAIL_RE.match(b[4].strip())]:
        height = max(1.0, tail[3] - tail[1])
        best = None
        for other in out:
            if other is tail:
                continue
            same_row = min(other[3], tail[3]) - max(other[1], tail[1]) > 0.4 * height and other[0] < tail[0]
            just_above = 0 <= tail[1] - other[3] <= 0.8 * height and other[0] <= tail[0]
            if same_row or just_above:
                if best is None or other[3] > best[3]:
                    best = other
        if best is not None:
            merged = (best[0], best[1], max(best[2], tail[2]), best[3], f"{best[4]} {tail[4].strip()}")
            out[out.index(best)] = merged
            out.remove(tail)
    return out


def _page_number_after_byline(blocks: List[Tuple[float, float, float, float, str]]) -> List[Tuple[float, float, float, float, str]]:
    """On an opening page keep reading order title -> byline -> page number when they share a band."""
    numbers = [b for b in blocks if _PAGE_NUM_ONLY_RE.fullmatch(b[4].strip())]
    out = list(blocks)
    for num in numbers:
        height = max(1.0, num[3] - num[1])
        names = [
            b for b in out
            if b is not num and _NAME_LINE_RE.match(b[4].strip()) and b[0] < num[0]
            and -6 * height <= b[1] - num[1] <= 14 * height
        ]
        if names:
            byline = min(names, key=lambda b: b[1])
            if byline[1] >= num[1]:
                out[out.index(num)] = (num[0], byline[3] + 0.1, num[2], byline[3] + 0.1 + height, num[4])
    return out


def _fold_diacritics(value: str) -> str:
    return value.translate(str.maketrans("çğıöşüÇĞİÖŞÜâîû", "cgiosuCGIOSUaiu")).casefold()


def _correct_title_from_running_headers(doc: pymupdf.Document, title: str) -> str:
    """Fix diacritic misreads in a large display title ('Orüntüleri') from its repeated running headers."""
    pattern = _fold_diacritics(title)
    variants: Counter[str] = Counter()
    for page in doc:
        for line in page.get_text("text").splitlines():
            candidate = re.sub(r"\s+", " ", line).strip()[: len(title)]
            if len(candidate) == len(title) and _fold_diacritics(candidate) == pattern:
                variants[candidate] += 1
    if variants:
        best, count = variants.most_common(1)[0]
        if count >= 2 and count > variants.get(title, 0):
            return best
    return title


def detect_article_title_author(
    doc: pymupdf.Document,
    skip_page_indices: Optional[set[int]] = None,
) -> Tuple[str, str]:
    """Return (title, author) from the article's opening page: large display lines + the byline below."""
    skip = skip_page_indices or set()
    for idx in [i for i in range(len(doc)) if i not in skip][:3]:
        page = doc[idx]
        height = max(1.0, float(page.rect.height))
        lines: List[Tuple[float, float, str, float]] = []
        for blk in page.get_text("dict").get("blocks", []):
            for ln in blk.get("lines", []):
                spans = ln.get("spans", [])
                text = re.sub(r"\s+", " ", "".join(sp.get("text", "") for sp in spans)).strip()
                if text:
                    box = ln["bbox"]
                    lines.append((box[1], box[3], text, max(float(sp.get("size", 0)) for sp in spans)))
        if len(lines) < 8:
            continue
        lines.sort(key=lambda item: item[0])
        body = sorted(item[3] for item in lines)[len(lines) // 2]
        display = [
            i for i, (top, _b, text, size) in enumerate(lines)
            if size >= body * 1.3 and top <= page.rect.y0 + height * 0.55 and sum(c.isalpha() for c in text) >= 4
        ]
        if not display:
            continue
        first = display[0]
        title_lines = [lines[first]]
        for i in display[1:]:
            top, _bottom, _text, size = lines[i]
            if top - title_lines[-1][1] <= title_lines[-1][3] * 1.2 and size >= title_lines[0][3] * 0.75:
                title_lines.append(lines[i])
        title = " ".join(item[2] for item in title_lines)
        title = re.sub(r"\s*[*†‡”“\"’'`°]+$", "", title).strip()
        if not _looks_like_display_title(title.split(" ", 1)[0] + " " + title) or len(title) > 200 or len(title) < 6:
            continue
        title_bottom = title_lines[-1][1]
        title = _correct_title_from_running_headers(doc, title)
        author = ""
        for top, _bottom, text, _size in lines:
            if top < title_bottom - 1 or top > title_bottom + height * 0.12:
                continue
            candidate = re.sub(r"(?:\s+\d{1,4})+$", "", text).strip()
            if _NAME_LINE_RE.match(candidate) and not candidate.isupper():
                author = re.sub(r"[\s*†‡”“\"’'`°]+$", "", candidate)
                break
        if author:
            return title, author
    return "", ""


def export_clean_markdown(pdf_path: Path, md_path: Path) -> Path:
    """Export column-aware, de-hyphenated Markdown with ## Page X markers and stripped running headers."""
    doc = pymupdf.open(str(pdf_path))
    try:
        n_pages = len(doc)
        meta = doc.metadata or {}
        doc_title = (meta.get("title") or pdf_path.stem).strip()

        # Pass 1: Line-level running header/footer detection by vertical position + cross-page repetition.
        # Digits are normalized away so '101 Deniz Örnek' and '103 Deniz Örnek' count as the same header.
        page_lines = [_page_text_lines(doc[idx]) for idx in range(n_pages)]
        header_footer_counts: Counter[str] = Counter()
        for lines in page_lines:
            seen_on_page = set()
            for (_x0, _y0, _x1, _y1, txt, zone) in lines:
                if zone == "body":
                    continue
                norm = _norm_running_line(txt)
                if len(norm) >= 3 and norm not in seen_on_page:
                    seen_on_page.add(norm)
                    header_footer_counts[norm] += 1

        repeat_threshold = 2 if n_pages >= 2 else 99
        repeated_hf = {k for k, count in header_footer_counts.items() if count >= repeat_threshold}

        md_sections: List[str] = [f"# {doc_title}\n"]

        for idx in range(n_pages):
            page = doc[idx]
            h = max(1.0, float(page.rect.height))
            w = max(1.0, float(page.rect.width))
            lbl = (page.get_label() or "").strip()
            page_heading = f"## Page {lbl}" if (lbl and lbl != str(idx + 1)) else f"## Page {idx + 1}"
            if lbl and lbl != str(idx + 1):
                page_heading = f"## Page {lbl} (PDF p. {idx + 1})"

            kept_blocks: List[Tuple[float, float, float, float, str]] = []
            bands = _page_hf_bands(page)
            for blk in page.get_text("dict").get("blocks", []):
                if blk.get("type") != 0:
                    continue
                kept_lines: List[str] = []
                bx0 = by0 = float("inf")
                bx1 = by1 = float("-inf")
                for ln in blk.get("lines", []):
                    lb = ln.get("bbox", [0, 0, 0, 0])
                    txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
                    if not txt:
                        continue
                    zone = _line_zone(page, lb, bands)
                    if zone != "body" and _is_running_header_line(txt, repeated_hf):
                        continue
                    kept_lines.append(txt)
                    bx0, by0 = min(bx0, lb[0]), min(by0, lb[1])
                    bx1, by1 = max(bx1, lb[2]), max(by1, lb[3])
                if not kept_lines:
                    continue
                cleaned_para = _dehyphenate_paragraph("\n".join(kept_lines))
                if cleaned_para:
                    kept_blocks.append((float(bx0), float(by0), float(bx1), float(by1), cleaned_para))

            kept_blocks = _page_number_after_byline(_attach_detached_tails(kept_blocks))
            ordered_paras = _order_page_blocks_column_aware(kept_blocks, page_width=w)
            body = "\n\n".join(ordered_paras) if ordered_paras else "_[Blank Page]_"
            md_sections.append(f"{page_heading}\n\n{body}\n")

        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(md_sections), encoding="utf-8")
        return md_path
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# 5. Post-OCR Health Report
# ---------------------------------------------------------------------------


def compute_ocr_health_report(pdf_path: Path) -> Dict[str, Any]:
    """Compute per-page OCR/text sanity scores (0-100) and flag suspicious low-confidence pages."""
    doc = pymupdf.open(str(pdf_path))
    try:
        page_scores: List[int] = []
        low_pages: List[Dict[str, Any]] = []

        for idx in range(len(doc)):
            page = doc[idx]
            phys = idx + 1
            lbl = (page.get_label() or str(phys)).strip()
            txt = page.get_text("text").strip()

            if not txt:
                # Check if the page actually has non-white visual ink or is intentionally blank/photo
                pix = page.get_pixmap(dpi=36, colorspace=pymupdf.csGRAY, alpha=False)
                samples = pix.samples
                dark_count = sum(1 for b in samples if b < 200)
                dark_ratio = dark_count / max(1, len(samples))
                if dark_ratio < 0.01:
                    # Clean intentional blank page
                    page_scores.append(100)
                    continue
                # Visual ink/figure with zero recognized words
                score = 55
                low_pages.append(
                    {
                        "page": phys,
                        "label": lbl,
                        "score": score,
                        "reason": "Graphic/plate or unrecognized text (0 OCR words)",
                    }
                )
                page_scores.append(score)
                continue

            non_ws = [c for c in txt if not c.isspace()]
            total_ch = max(1, len(non_ws))
            alnum_ch = sum(1 for c in non_ws if c.isalnum())
            weird_ch = sum(1 for c in non_ws if not (c.isalnum() or c in ".,;:!?-'\"()[]/%+=$€£&•–—«»“”‘’"))

            words = re.findall(r"\S+", txt)
            valid_words = [w for w in words if sum(c.isalpha() for c in w) >= 2 or w.isdigit()]
            valid_word_ratio = len(valid_words) / max(1, len(words))
            alnum_ratio = alnum_ch / total_ch
            weird_ratio = weird_ch / total_ch

            raw_score = 100.0
            raw_score -= max(0.0, (0.78 - alnum_ratio) * 90.0)
            raw_score -= max(0.0, (0.70 - valid_word_ratio) * 75.0)
            raw_score -= min(45.0, weird_ratio * 180.0)
            if "\ufffd" in txt:
                raw_score -= 25.0

            score = int(round(max(10.0, min(100.0, raw_score))))
            page_scores.append(score)

            if score < 72:
                reason = (
                    "High symbol/noise ratio in OCR text"
                    if weird_ratio > 0.08
                    else "Fragmented short tokens / degraded scan legibility"
                )
                low_pages.append(
                    {
                        "page": phys,
                        "label": lbl,
                        "score": score,
                        "reason": reason,
                    }
                )

        overall = round(sum(page_scores) / max(1, len(page_scores)), 1) if page_scores else 100.0
        return {
            "overall_score": overall,
            "checked_pages": len(doc),
            "low_confidence_count": len(low_pages),
            "low_confidence_pages": low_pages[:25],
        }
    finally:
        doc.close()
