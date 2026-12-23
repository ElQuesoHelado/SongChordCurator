"""DOCX ingestion adapter using Python stdlib (zipfile + ElementTree).

Reads both the paragraph text from ``word/document.xml`` and the real font
family from ``word/styles.xml`` so proportional Google Docs / Word sheets are
aligned with the right metrics instead of guessing monospace.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from .chords_text import extract_text_sheet
from .contract import ExtractionResult, IngestError, IngestIssue
from .layout_detect import detect_font_from_docx

_W_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def extract_docx_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            xml_bytes = archive.read("word/document.xml")
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        raise IngestError(f"no se pudo leer el archivo DOCX '{path.name}': {exc}") from exc
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise IngestError(f"XML inválido dentro de '{path.name}': {exc}") from exc

    lines: list[str] = []
    for para in root.findall(".//w:body/w:p", _W_NS):
        parts: list[str] = []
        for elem in para.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "t" and elem.text:
                parts.append(elem.text)
            elif tag == "tab":
                parts.append("\t")
            elif tag == "br":
                parts.append("\n")
        lines.append("".join(parts))
    return "\n".join(lines)


def ingest_docx_file(path: Path, *, layout: str | None = None) -> ExtractionResult:
    text = extract_docx_text(path)
    detected_layout, raw_font = detect_font_from_docx(path)
    issues: list[IngestIssue] = []

    effective_layout = layout or detected_layout
    if layout is None and raw_font is not None and detected_layout is None:
        issues.append(
            IngestIssue(
                "warning",
                "docx-unknown-font",
                f"el DOCX usa la tipografía '{raw_font}', que no tiene métricas exactas; "
                "se estimó el layout por alineación. Revisar o agregar métricas en metrics.py.",
                path.name,
            )
        )

    fallback_title = path.stem.replace("_", " ").replace("+", " ").strip()
    result = extract_text_sheet(
        text,
        is_markdown=False,
        layout=effective_layout,
        where=path.name,
        fallback_title=fallback_title or None,
    )
    extra_notes = list(result.notes)
    if raw_font:
        extra_notes.append(f"Tipografía detectada en DOCX: {raw_font} (layout usado: {result.layout or 'N/A'}).")
    return ExtractionResult(
        adapter="docx",
        document=result.document,
        issues=tuple([*issues, *result.issues]),
        layout=result.layout,
        title=result.title,
        notes=tuple(dict.fromkeys(extra_notes)),
        extracted_text=text,
    )
