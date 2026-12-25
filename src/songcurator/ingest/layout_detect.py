"""Choose between supported sheet layouts using real font metadata or alignment evidence.

When ingesting a DOCX or PDF, inspect the declared font first (``word/styles.xml``
or ``pdffonts``). For plain text where no font is declared, parse the sheet with
every supported proportional/monospace layout and keep the one that places chords
closest to real character boundaries without collisions. An explicit ``--layout``
always wins.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from ..metrics import ARIAL, CALIBRI, MONOSPACE, TIMES_NEW_ROMAN, Layout, LayoutError, get_layout
from ..sheet import parse_sheet
from .contract import IngestError, IngestIssue
from .tools import run_tool, tool_path

_CANDIDATES: tuple[Layout, ...] = (MONOSPACE, ARIAL, CALIBRI, TIMES_NEW_ROMAN)
_COLLISION_WARNING = "compite"

_ARIAL_FONT_HINTS = ("arial", "helvetica", "liberation sans")
_CALIBRI_FONT_HINTS = ("calibri", "carlito")
_TIMES_FONT_HINTS = ("times new roman", "times", "liberation serif")
_MONOSPACE_FONT_HINTS = ("courier", "consolas", "mono", "menlo", "monaco", "fira code", "inconsolata")


@dataclass(frozen=True)
class LayoutChoice:
    layout: Layout
    score: float
    issues: tuple[IngestIssue, ...] = ()

    @property
    def name(self) -> str:
        return self.layout.name


def _map_font_family(font_name: str) -> str | None:
    lower = font_name.strip().lower()
    if any(hint in lower for hint in _MONOSPACE_FONT_HINTS):
        return "monospace"
    if any(hint in lower for hint in _CALIBRI_FONT_HINTS):
        return "Calibri"
    if any(hint in lower for hint in _TIMES_FONT_HINTS):
        return "Times New Roman"
    if any(hint in lower for hint in _ARIAL_FONT_HINTS):
        if "bold" in lower:
            return "Arial Bold"
        return "Arial"
    return None


def detect_font_from_docx(path: Path) -> tuple[str | None, str | None]:
    """Return ``(mapped_layout, raw_font_name)`` from a DOCX file's styles/document XML."""

    try:
        with zipfile.ZipFile(path) as archive:
            candidates = [name for name in ("word/styles.xml", "word/document.xml") if name in archive.namelist()]
            for entry in candidates:
                root = ET.fromstring(archive.read(entry))
                for elem in root.iter():
                    if elem.tag.split("}")[-1] == "rFonts":
                        for attr in ("ascii", "hAnsi", "cs"):
                            for key, value in elem.attrib.items():
                                if key.endswith(attr) and value.strip():
                                    mapped = _map_font_family(value)
                                    return mapped, value.strip()
    except (OSError, zipfile.BadZipFile, ET.ParseError):
        return None, None
    return None, None


def detect_fonts_from_pdf(path: Path) -> list[str]:
    """Return raw font names reported by ``pdffonts`` (empty list if unavailable)."""

    if tool_path("pdffonts") is None:
        return []
    try:
        result = run_tool(["pdffonts", str(path)], timeout=30, check=False)
    except IngestError:
        return []
    if result.returncode != 0:
        return []
    fonts: list[str] = []
    for line in result.stdout.splitlines()[2:]:
        parts = line.split()
        if not parts:
            continue
        raw_name = parts[0]
        # Strip subset prefix like "AAAAAD+ArialMT"
        clean = re.sub(r"^[A-Z]{6}\+", "", raw_name)
        fonts.append(clean)
    return fonts


def _score_layout(text: str, layout: Layout) -> float:
    sheet = parse_sheet(text, layout)
    placements = [chord for block in sheet.blocks for chord in block.chords]
    collisions = sum(
        1 for block in sheet.blocks for warning in block.warnings if _COLLISION_WARNING in warning
    )
    if not placements:
        return 0.0
    # Normalize distance by each layout's typical lowercase 'a' width so narrower
    # proportional glyphs do not get an artificial advantage over monospace.
    unit = layout.char_width("a") if layout.is_proportional else layout.monospace_width
    mean_norm_distance = sum(chord.distance / unit for chord in placements) / len(placements)
    far = sum(1 for chord in placements if chord.distance > 0.75)
    # In the true layout, chords fall on word boundaries (offset == 0) far more
    # often than under a wrong font that shifts chords horizontally into random
    # mid-word characters. Keep weight modest so real mid-word anchors (Arial)
    # still win whenever monospace causes far chords or collisions.
    mid_word_ratio = sum(1 for chord in placements if chord.offset > 0) / len(placements)
    return mean_norm_distance + 0.35 * far + 0.8 * collisions + 0.15 * mid_word_ratio


def choose_layout(text: str, forced: str | None = None, *, where: str = "") -> LayoutChoice:
    if forced is not None:
        try:
            layout = get_layout(forced)
        except LayoutError as exc:
            raise IngestError(str(exc)) from exc
        return LayoutChoice(layout=layout, score=_score_layout(text, layout))

    scored: list[tuple[float, Layout]] = []
    for layout in _CANDIDATES:
        score = _score_layout(text, layout)
        scored.append((score, layout))
    scored.sort(key=lambda item: item[0])
    best_score, best_layout = scored[0]
    issues: list[IngestIssue] = []
    if len(scored) > 1 and abs(scored[1][0] - best_score) < 1e-6 and scored[1][0] > 0:
        issues.append(
            IngestIssue(
                "warning",
                "layout-ambiguous",
                "no se pudo determinar con confianza si la cifra es proporcional o monoespaciada; "
                "se eligió el layout por empate. Revisar o pasar --layout explícitamente.",
                where,
            )
        )
    if best_score > 1.5:
        issues.append(
            IngestIssue(
                "warning",
                "layout-poor-fit",
                f"ningún layout soportado alinea bien la cifra (mejor: {best_layout.name}, "
                f"error medio ponderado {best_score:.2f}em). Revisar la fuente o declarar --layout.",
                where,
            )
        )
    return LayoutChoice(layout=best_layout, score=best_score, issues=tuple(issues))
