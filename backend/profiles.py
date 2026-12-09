"""Zero-preset Smart Auto-Detect configuration models for AcademicPDFCleaner."""

from __future__ import annotations

from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field


class PageLabelRule(BaseModel):
    """Defines a PDF page label range (1-based physical page start in the output PDF)."""

    start_page: int = Field(..., ge=1, description="1-based physical page index in the output PDF")
    style: Literal["D", "R", "r", "A", "a", "none"] = Field(
        default="D",
        description="Numbering style: D (Arabic), R (Upper Roman), r (Lower Roman), A/a (Alpha), none (prefix only)",
    )
    prefix: str = Field(default="", description="Optional prefix such as 'Cover' or 'A-'")
    first_pagenum: int = Field(default=1, ge=1, description="Starting number for this label range")


class CleaningSettings(BaseModel):
    """Complete per-document cleaning, restoration, navigation, and export configuration.

    Populated automatically per uploaded PDF via Smart Auto-Detect diagnosis,
    while allowing optional manual overrides from the Advanced Manual Overrides accordion.
    """

    mode: Literal["auto_detect", "manual_override"] = Field(
        default="auto_detect",
        description="auto_detect when untouched from automatic diagnosis; manual_override if customized",
    )

    # Born-digital, database cover & adjacent-article orphan guard
    born_digital_passthrough: bool = Field(
        default=False,
        description="Preserve crisp native vector text without rasterization/re-OCR when PDF is born-digital",
    )
    remove_database_cover: bool = Field(
        default=True,
        description=(
            "Automatically drop digitisation splash pages (Internet Archive, Google Books, JSTOR, ProQuest, "
            "HathiTrust, Project MUSE) at the start or end of the document"
        ),
    )
    remove_adjacent_orphan_pages: bool = Field(
        default=True,
        description="Automatically exclude lone leading/trailing pages belonging to an adjacent journal article",
    )

    # Orientation, splitting & cover
    fix_orientation: bool = Field(
        default=False,
        description="Auto-rotate sideways or upside-down pages (90/180/270 deg) upright before deskew & OCR",
    )
    split_2up: bool = Field(
        default=False,
        description="Split wide landscape 2-up spreads along the dynamic 42%-58% gutter",
    )
    preserve_cover: bool = Field(
        default=True,
        description="Keep portrait page 1 cover intact without 2-up splitting",
    )
    keep_page1_color: bool = Field(
        default=False,
        description="Preserve page 1 cover in optimized color when color saturation is present",
    )

    # Conditional scan & photocopy restoration filters (enabled only when detected)
    dpi: int = Field(default=300, ge=150, le=600, description="MRC-safe flattened render resolution (DPI)")
    remove_highlighter: bool = Field(
        default=False,
        description="Neutralize translucent colored highlighter strokes over dark text before binarization",
    )
    recover_faded_ink: bool = Field(
        default=False,
        description="Apply gentle local CLAHE contrast & stroke recovery for low-toner/faded photocopies",
    )
    dewarp_spine_curvature: bool = Field(
        default=False,
        description="Straighten curved text baselines near inner binding margins",
    )
    remove_edge_stripes: bool = Field(
        default=False,
        description="Neutralize dark photocopy edge stripes, outer borders, binder clips, and scanner fingers",
    )
    suppress_bleed_and_marks: bool = Field(
        default=False,
        description="Suppress faint back-side bleed-through, light watermarks, stamps, and light pencil underlines",
    )
    background_norm_strength: Literal["mild", "standard", "strong"] = Field(
        default="standard",
        description="Illumination normalization strength",
    )
    gentle_despeckle: bool = Field(
        default=False,
        description="Diacritic-, ellipsis-, and decimal-safe photocopy dust speck removal",
    )
    deskew_max_angle: float = Field(
        default=3.0,
        ge=0.0,
        le=10.0,
        description="Maximum fine deskew angle in degrees (up to 6 deg for heavily skewed copies)",
    )

    # Tight Content-Box Geometry & Scale Normalization
    normalize_geometry: bool = Field(
        default=True,
        description="Tight content-box auto-crop with 2-pass median text-column scale normalization",
    )
    margin_note_safe: bool = Field(
        default=False,
        description="Protect wide margin notes when centering",
    )
    margin_style: Literal["book", "compact", "custom"] = Field(
        default="book",
        description=(
            "book = generous typographic margins (15 mm sides/top, 17.5 mm bottom); "
            "compact = tight 6 mm margins for tablets; custom = uniform padding_mm"
        ),
    )
    padding_mm: float = Field(
        default=6.0,
        ge=2.0,
        le=25.0,
        description="Uniform margin in millimeters, used when margin_style is 'custom'",
    )

    # Tone, blanks & strict Latin-script OCR
    quality_mode: Literal["print_ready", "compact_1bit"] = Field(
        default="print_ready",
        description=(
            "print_ready = smooth anti-aliased 8-bit grayscale (publisher quality, lossless Flate); "
            "compact_1bit = supersampled stroke-safe 1-bit with lossless JBIG2 (smallest files). "
            "Figures, notation, halftones, faint tables and colour pages always stay grayscale/colour."
        ),
    )
    threshold: int = Field(default=182, ge=120, le=240, description="Gentle binarization threshold")
    blank_page_mode: Literal["keep_white", "drop"] = Field(
        default="keep_white",
        description="drop for articles (<40 pages); keep_white to preserve pagination for books (>=40 pages)",
    )
    ocr_languages: List[str] = Field(
        default_factory=lambda: ["tur"],
        description="Tesseract OCR languages restricted to detected Latin body languages (tur, eng, fra, deu)",
    )
    auto_secondary_language: bool = Field(
        default=True,
        description="Keep a recurring secondary language (e.g. English citations in a Turkish text) in the OCR set",
    )

    # Per-page overrides (1-based source PDF page indices)
    excluded_pages: List[int] = Field(default_factory=list, description="1-based source pages excluded from output")
    photo_pages: List[int] = Field(default_factory=list, description="1-based source pages forced to Color/Photo")

    # Automatic & editable Academic Navigation + Export
    auto_toc: bool = Field(
        default=True,
        description="Automatically build nested clickable bookmarks if none are manually edited",
    )
    auto_page_labels: bool = Field(
        default=True,
        description="Automatically detect Cover, Roman front matter, and Arabic start page labels",
    )
    bookmarks_text: str = Field(
        default="",
        description="Editable 'Title | PageNumber' outline lines",
    )
    page_label_rules: List[PageLabelRule] = Field(
        default_factory=list,
        description="PDF page label ranges",
    )
    linearize_pdf: bool = Field(
        default=True,
        description="Fast Web View linearization via qpdf --linearize and clean metadata",
    )
    export_markdown: bool = Field(
        default=False,
        description="Also generate column-aware, de-hyphenated <filename>_cleaned.md companion file",
    )


def get_default_settings() -> CleaningSettings:
    """Return baseline Smart Auto-Detect settings before per-file analysis runs."""
    return CleaningSettings()


def get_default_settings_payload() -> Dict[str, Any]:
    """Return serialized baseline settings for the UI."""
    return get_default_settings().model_dump()
