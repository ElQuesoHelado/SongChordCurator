"""PDF ingestion adapter (text chord sheets, Guitar Pro / score PDFs, and scanned PDFs).

Uses local free CLI tools:
- ``pdftotext -layout`` for text extraction
- ``pdffonts`` for font and score-font detection (e.g. ``GPBravura``)
- ``pdftoppm`` / ``gs`` + ``tesseract`` as OCR fallback for scanned PDFs
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from ..sheet import ChordPlacement, is_chord
from .chords_text import extract_text_sheet
from .contract import (
    ExtractedDocument,
    ExtractionResult,
    IngestError,
    IngestIssue,
    LineDraft,
    SectionDraft,
)
from .layout_detect import detect_fonts_from_pdf
from .tools import require_tool, run_tool, tool_path

_SCORE_FONT_HINTS = ("gpbravura", "bravura", "petaluma", "sonata", "maestro", "guitarpro", "lilypond", "feta")
_CAPO_RE = re.compile(r"capo\.?\s*(?:fret\s*)?(\d+)", re.IGNORECASE)
_TUNING_RE = re.compile(r"([A-Za-z]+\s+tuning|drop\s+[A-G])", re.IGNORECASE)
_TAB_NUMERIC_RE = re.compile(r"^\s*(?:[0-9]{1,2}\s+){3,}[0-9]{1,2}\s*$")


def _extract_pdf_text_pdftotext(path: Path) -> str:
    require_tool("pdftotext", "extraer texto de PDF")
    result = run_tool(["pdftotext", "-layout", str(path), "-"], timeout=60)
    return result.stdout


def _ocr_scanned_pdf(path: Path, *, language: str = "es") -> tuple[str, list[IngestIssue]]:
    issues: list[IngestIssue] = []
    if tool_path("tesseract") is None:
        return "", [
            IngestIssue(
                "warning",
                "pdf-ocr-missing-tool",
                "el PDF parece escaneado (sin capa de texto) y falta 'tesseract' para OCR.",
                path.name,
            )
        ]
    renderer = tool_path("pdftoppm") or tool_path("gs")
    if renderer is None:
        return "", [
            IngestIssue(
                "warning",
                "pdf-ocr-missing-renderer",
                "el PDF parece escaneado y falta 'pdftoppm' o 'gs' para rasterizar páginas.",
                path.name,
            )
        ]

    tess_lang = "spa+eng" if language.startswith("es") else "eng"
    texts: list[str] = []
    with tempfile.TemporaryDirectory(prefix="songs-pdf-ocr-") as tmp:
        tmp_dir = Path(tmp)
        if tool_path("pdftoppm") is not None:
            run_tool(
                ["pdftoppm", "-png", "-r", "200", str(path), str(tmp_dir / "page")],
                timeout=180,
            )
        else:
            run_tool(
                [
                    "gs",
                    "-dNOPAUSE",
                    "-dBATCH",
                    "-sDEVICE=pnggray",
                    "-r200",
                    f"-sOutputFile={tmp_dir / 'page-%03d.png'}",
                    str(path),
                ],
                timeout=180,
            )
        for img in sorted(tmp_dir.glob("page*.png")):
            res = run_tool(
                ["tesseract", str(img), "stdout", "-l", tess_lang, "--psm", "6"],
                timeout=120,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                texts.append(res.stdout)
    issues.append(
        IngestIssue(
            "warning",
            "pdf-ocr-used",
            f"el PDF no tenía capa de texto usable; se aplicó OCR ({tess_lang}) sobre {len(texts)} página(s). Revisar el resultado.",
            path.name,
        )
    )
    return "\n\n".join(texts), issues


def _is_score_or_tab_pdf(fonts: list[str], text: str) -> bool:
    if any(any(hint in font.lower() for hint in _SCORE_FONT_HINTS) for font in fonts):
        return True
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    numeric_tab_lines = sum(1 for line in lines if _TAB_NUMERIC_RE.match(line))
    return numeric_tab_lines >= 6


def _extract_score_pdf_chords(
    text: str,
    *,
    fallback_title: str | None,
    bbox_xml: str | None = None,
) -> ExtractedDocument:
    """Extract metadata and chord progressions from a Guitar Pro / score PDF."""

    lines = text.splitlines()
    title: str | None = None
    artist: str | None = None
    capo: int | None = None
    notes: list[str] = []

    # Top non-empty lines often carry Title and Artist in Guitar Pro exports.
    header_lines = [ln.strip() for ln in lines[:12] if ln.strip()]
    if header_lines and not _TUNING_RE.search(header_lines[0]) and not _CAPO_RE.search(header_lines[0]):
        title = header_lines[0]
        if len(header_lines) > 1 and not _TUNING_RE.search(header_lines[1]) and not _CAPO_RE.search(header_lines[1]):
            artist = header_lines[1]

    for ln in lines[:30]:
        if capo is None:
            m = _CAPO_RE.search(ln)
            if m:
                capo = int(m.group(1))
        m_tun = _TUNING_RE.search(ln)
        if m_tun:
            note = f"Afinación detectada en PDF: {m_tun.group(1)}"
            if note not in notes:
                notes.append(note)

    # Merge stray SMuFL sharp/flat glyphs (U+E262 sharp, U+E260 flat) placed on
    # the line directly above a chord symbol like "F m7" -> "F#m7", and strip
    # standalone SMuFL glyphs so chords sharing the line above (like "Am7 G ")
    # are not discarded.
    extracted_chords: list[str] = []
    for idx, line in enumerate(lines):
        # Skip numeric fret lines.
        if _TAB_NUMERIC_RE.match(line):
            continue
        prev = lines[idx - 1] if idx > 0 else ""
        patched = line
        if "\ue262" in prev or "\ue260" in prev:
            for m in re.finditer(r"([A-G])\s+(m\d*|maj\d*|dim\d*|sus\d*|\d+)", patched):
                col = m.start() + 1
                window = prev[max(0, col - 2) : col + 3]
                if "\ue262" in window:
                    patched = patched[: m.start()] + f"{m.group(1)}#{m.group(2)}" + patched[m.end() :]
                elif "\ue260" in window:
                    patched = patched[: m.start()] + f"{m.group(1)}b{m.group(2)}" + patched[m.end() :]

        # Remove standalone SMuFL accidental glyphs (U+E260..U+E269) from token check.
        cleaned_line = re.sub(r"[\ue260-\ue269]", " ", patched)
        tokens = re.findall(r"\S+", cleaned_line)
        if not tokens:
            continue
        chords_on_line = [tok for tok in tokens if is_chord(tok)]
        if chords_on_line and len(chords_on_line) == len(tokens):
            extracted_chords.extend(chords_on_line)

    sections: list[SectionDraft] = []
    if extracted_chords:
        placements = tuple(
            ChordPlacement(chord=ch, column=i, before=0, offset=0, token="")
            for i, ch in enumerate(extracted_chords)
        )
        sections.append(
            SectionDraft(
                label="Progresión extraída del PDF",
                kind="instrumental",
                lines=(LineDraft(text="", chords=placements),),
                instrumental=True,
            )
        )

    from ..tablature import parse_pdf_bbox_xml, parse_pdf_tab_text, render_ascii_tab

    tab_track = None
    if bbox_xml:
        cand_track = parse_pdf_bbox_xml(bbox_xml, title=title or fallback_title, artist=artist)
        if cand_track.measures and any(m.beats for m in cand_track.measures):
            tab_track = cand_track
    if tab_track is None:
        tab_track = parse_pdf_tab_text(text, title=title or fallback_title, artist=artist)
    if tab_track.measures:
        ascii_lines = tuple(render_ascii_tab(tab_track).splitlines())
        while ascii_lines and not ascii_lines[0].strip():
            ascii_lines = ascii_lines[1:]
        while ascii_lines and not ascii_lines[-1].strip():
            ascii_lines = ascii_lines[:-1]
        if ascii_lines:
            sections.append(
                SectionDraft(
                    label="Tablatura extraída del PDF",
                    kind="tab",
                    tab=ascii_lines,
                )
            )
    tempo = str(tab_track.tempo) if tab_track.tempo is not None else None
    if capo is None and tab_track.capo is not None:
        capo = tab_track.capo

    notes.append(
        "PDF identificado como partitura/tablatura (p. ej. Guitar Pro). "
        "Se extrajeron metadatos, símbolos de acorde y tablatura por coordenadas exactas; revisar duraciones y letra."
    )
    return ExtractedDocument(
        title=title or fallback_title,
        artist=artist,
        tempo=tempo,
        capo=capo,
        sections=tuple(sections),
        notes=tuple(notes),
        metadata={"pdf_kind": "score-tab", "measures": str(len(tab_track.measures))},
    )


def _guess_pdf_layout(fonts: list[str]) -> str | None:
    lower_fonts = [font.lower() for font in fonts]
    if any("courier" in f or "mono" in f or "consolas" in f for f in lower_fonts):
        return "monospace"
    if any("calibri" in f or "carlito" in f for f in lower_fonts):
        return "Calibri"
    if any("times" in f or "liberationserif" in f or "liberation serif" in f for f in lower_fonts):
        return "Times New Roman"
    if any("arial" in f or "helvetica" in f or "liberation" in f for f in lower_fonts):
        return "Arial"
    return None


def ingest_pdf_file(
    path: Path,
    *,
    layout: str | None = None,
    language: str = "es",
) -> ExtractionResult:
    fonts = detect_fonts_from_pdf(path)
    text = _extract_pdf_text_pdftotext(path)
    issues: list[IngestIssue] = []

    if len(text.strip()) < 20:
        ocr_text, ocr_issues = _ocr_scanned_pdf(path, language=language)
        issues.extend(ocr_issues)
        if ocr_text.strip():
            text = ocr_text

    fallback_title = path.stem.replace("_", " ").replace("+", " ").strip()
    if _is_score_or_tab_pdf(fonts, text):
        bbox_res = run_tool(["pdftotext", "-bbox-layout", str(path), "-"], timeout=60, check=False)
        bbox_xml = bbox_res.stdout if bbox_res.returncode == 0 and bbox_res.stdout.strip() else None
        doc = _extract_score_pdf_chords(text, fallback_title=fallback_title or None, bbox_xml=bbox_xml)
        issues.append(
            IngestIssue(
                "warning",
                "pdf-score-tab",
                "el PDF contiene partitura/tablatura musical; se extrajo la progresión de acordes como borrador instrumental. "
                "Revisar letra/estructura o complementar con otra fuente.",
                path.name,
            )
        )
        return ExtractionResult(
            adapter="pdf-score",
            document=doc,
            issues=tuple(issues),
            layout=None,
            title=doc.title,
            notes=doc.notes,
            extracted_text=text,
        )

    effective_layout = layout or _guess_pdf_layout(fonts)
    result = extract_text_sheet(
        text,
        is_markdown=False,
        layout=effective_layout,
        where=path.name,
        fallback_title=fallback_title or None,
    )
    notes = list(result.notes)
    if fonts:
        notes.append(f"Fuentes en PDF: {', '.join(sorted(set(fonts))[:6])}.")
    return ExtractionResult(
        adapter="pdf-text",
        document=result.document,
        issues=tuple([*issues, *result.issues]),
        layout=result.layout,
        title=result.title,
        notes=tuple(dict.fromkeys(notes)),
        extracted_text=text,
    )
