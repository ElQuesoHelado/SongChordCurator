"""Plain text and Markdown song ingestion adapter.

Converts chord-over-lyrics sheets (plain text, Google Docs text exports,
Markdown notes with headings/voicings/tabs) or lyrics-only text files into the
common :class:`ExtractedDocument` contract.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..sheet import (
    ChordPlacement,
    InstrumentalLine,
    ParsedBlock,
    TabBlock,
    is_chord,
    is_tab_line,
    parse_section_header,
    parse_sheet,
)
from .contract import (
    ExtractedDocument,
    ExtractionResult,
    IngestIssue,
    LineDraft,
    SectionDraft,
)
from .layout_detect import choose_layout

_TITLE_MD_RE = re.compile(r"^\s*#\s+(.+?)\s*$")
_CAPO_RE = re.compile(r"\bcapo(?:\s*\.|\s*[:=-]|\s+fret)?\s*(\d+)\b", re.IGNORECASE)
_KEY_RE = re.compile(r"^\s*(?:key|tonalidad|tono)\s*[:=-]\s*([A-G][#b]?m?)\b", re.IGNORECASE)
_TIME_RE = re.compile(r"^\s*(?:time|comp[aá]s)\s*[:=-]\s*(\d+/\d+)\b", re.IGNORECASE)
_TEMPO_RE = re.compile(r"^\s*(?:tempo|bpm)\s*[:=-]\s*(\d+)\b", re.IGNORECASE)
_ARTIST_RE = re.compile(r"^\s*(?:artist|artista|int[eé]rprete)\s*[:=-]\s*(.+?)\s*$", re.IGNORECASE)
_COMPOSER_RE = re.compile(r"^\s*(?:composer|compositor|autor)\s*[:=-]\s*(.+?)\s*$", re.IGNORECASE)
_VOICING_LINE_RE = re.compile(r"^\s*([A-G][#b]?(?:m|maj|min|dim|aug|sus|add)?\d*)\s*:\s*[-xX0-9\s]{4,}\s*$")
_REPEAT_NOTE_RE = re.compile(r"repite\s+(?:toda\s+la\s+)?(?:estrofa|secci[oó]n)", re.IGNORECASE)
_FRONTMATTER_DELIM = "---"


def _strip_markdown_frontmatter(text: str) -> tuple[str, dict[str, str]]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != _FRONTMATTER_DELIM:
        return text, {}
    meta: dict[str, str] = {}
    end_idx = None
    for idx in range(1, min(len(lines), 40)):
        if lines[idx].strip() == _FRONTMATTER_DELIM:
            end_idx = idx
            break
        if ":" in lines[idx]:
            key, _, val = lines[idx].partition(":")
            key = key.strip().lower()
            val = val.strip().strip('"').strip("'")
            if key and val:
                meta[key] = val
    if end_idx is None:
        return text, {}
    return "\n".join(lines[end_idx + 1 :]), meta


def _extract_metadata(text: str, frontmatter: dict[str, str]) -> dict[str, object]:
    title: str | None = frontmatter.get("title")
    artist: str | None = frontmatter.get("artist")
    composer: str | None = frontmatter.get("composer")
    key: str | None = frontmatter.get("key")
    time: str | None = frontmatter.get("time")
    tempo: str | None = frontmatter.get("tempo")
    capo: int | None = None
    if frontmatter.get("capo", "").isdigit():
        capo = int(frontmatter["capo"])
    notes: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if title is None:
            m = _TITLE_MD_RE.match(stripped)
            if m and m.group(1).strip() not in {"-", "—", "..."}:
                title = m.group(1).strip()
                continue
        if capo is None:
            m = _CAPO_RE.search(stripped)
            if m:
                capo = int(m.group(1))
        if key is None:
            m = _KEY_RE.match(stripped)
            if m and is_chord(m.group(1)):
                key = m.group(1)
        if time is None:
            m = _TIME_RE.match(stripped)
            if m:
                time = m.group(1)
        if tempo is None:
            m = _TEMPO_RE.match(stripped)
            if m:
                tempo = m.group(1)
        if artist is None:
            m = _ARTIST_RE.match(stripped)
            if m:
                artist = m.group(1)
        if composer is None:
            m = _COMPOSER_RE.match(stripped)
            if m:
                composer = m.group(1)
        if _VOICING_LINE_RE.match(stripped):
            notes.append(f"Digitación/voicing en la fuente: {stripped}")

    return {
        "title": title,
        "artist": artist,
        "composer": composer,
        "key": key,
        "time": time,
        "tempo": tempo,
        "capo": capo,
        "notes": notes,
    }


def _strip_code_fences(text: str) -> str:
    """Keep content inside fenced code blocks (often used for chord sheets in Markdown)."""

    return "\n".join(line for line in text.splitlines() if not line.strip().startswith("```"))


def _build_sections_from_parsed(
    text: str,
    blocks: list[ParsedBlock],
    instrumental: list[InstrumentalLine],
    tabs: list[TabBlock],
) -> tuple[SectionDraft, ...]:
    """Assemble ordered SectionDrafts preserving section headers, stanzas and repeats."""

    raw_lines = text.splitlines()
    # Map line number -> parsed items in document order.
    events: list[tuple[int, str, object]] = []
    for block in blocks:
        events.append((block.chord_line_number, "block", block))
    for inst in instrumental:
        events.append((inst.line_number, "inst", inst))
    for tab in tabs:
        events.append((tab.start_line, "tab", tab))
    events.sort(key=lambda item: item[0])

    # Check if document has explicit section headers.
    has_headers = any(
        (isinstance(obj, ParsedBlock) and obj.section_label is not None)
        or (isinstance(obj, InstrumentalLine) and obj.section_label is not None)
        for _, _, obj in events
    )

    sections: list[SectionDraft] = []
    cur_label: str | None = None
    cur_kind: str = "verse"
    cur_lines: list[LineDraft] = []
    cur_instrumental: bool = False
    cur_repeat: int = 1
    prev_end_line: int | None = None
    verse_counter = 0

    def flush() -> None:
        nonlocal cur_label, cur_kind, cur_lines, cur_instrumental, cur_repeat, verse_counter
        if not cur_lines:
            return
        label = cur_label
        if label is None:
            verse_counter += 1
            label = f"Sección {verse_counter}"
        sections.append(
            SectionDraft(
                label=label,
                kind=cur_kind,
                lines=tuple(cur_lines),
                repeat=cur_repeat,
                instrumental=cur_instrumental,
            )
        )
        cur_lines = []
        cur_repeat = 1
        cur_instrumental = False

    for start_line, etype, obj in events:
        if etype == "tab":
            flush()
            tab = obj
            assert isinstance(tab, TabBlock)
            sections.append(
                SectionDraft(
                    label=tab.section_label or "Tablatura",
                    kind="tab",
                    tab=tuple(tab.lines),
                )
            )
            prev_end_line = tab.start_line + len(tab.lines)
            continue

        # Check lines between previous event and this one for repeat notes or stanza breaks.
        gap_has_blank = False
        gap_repeat = False
        if prev_end_line is not None and start_line > prev_end_line + 1:
            for ln in range(prev_end_line, start_line - 1):
                if 0 <= ln < len(raw_lines):
                    s = raw_lines[ln].strip()
                    if not s:
                        gap_has_blank = True
                    elif _REPEAT_NOTE_RE.search(s):
                        gap_repeat = True
        if gap_repeat and cur_lines:
            cur_repeat = max(cur_repeat, 2)

        if etype == "inst":
            inst = obj
            assert isinstance(inst, InstrumentalLine)
            # An instrumental line starts its own section if we were in a vocal section
            # or if the header changed.
            target_kind = inst.section_kind if inst.section_kind in {"intro", "outro", "solo", "instrumental"} else "instrumental"
            target_label = inst.section_label or target_kind.capitalize()
            if cur_lines and (not cur_instrumental or cur_label != target_label):
                flush()
            cur_label = target_label
            cur_kind = target_kind
            cur_instrumental = True
            cur_repeat = max(cur_repeat, inst.repeat)
            placements = tuple(
                ChordPlacement(chord=ch, column=idx, before=0, offset=0, token="")
                for idx, ch in enumerate(inst.chords)
            )
            cur_lines.append(LineDraft(text="", chords=placements, source_line=inst.line_number))
            prev_end_line = inst.line_number
            continue

        block = obj
        assert isinstance(block, ParsedBlock)
        if has_headers:
            target_label = block.section_label or "Estrofa"
            target_kind = block.section_kind or "verse"
            if cur_lines and (cur_instrumental or target_label != cur_label or gap_repeat):
                flush()
            cur_label = target_label
            cur_kind = target_kind
        else:
            if cur_lines and (cur_instrumental or gap_has_blank or gap_repeat):
                flush()
                cur_label = None
                cur_kind = "verse"

        cur_instrumental = False
        cur_lines.append(
            LineDraft(
                text=block.text,
                chords=tuple(block.chords),
                source_line=block.lyric_line_number,
            )
        )
        prev_end_line = block.lyric_line_number

    # Check trailing lines after the last block for a repeat note.
    if prev_end_line is not None and cur_lines:
        for ln in range(prev_end_line, len(raw_lines)):
            if _REPEAT_NOTE_RE.search(raw_lines[ln]):
                cur_repeat = max(cur_repeat, 2)
                break

    flush()
    return tuple(sections)


def _extract_lyrics_only_sections(text: str) -> tuple[SectionDraft, ...]:
    """Fallback for plain lyrics files with no chords at all."""

    sections: list[SectionDraft] = []
    cur_label: str | None = None
    cur_kind = "verse"
    cur_lines: list[LineDraft] = []
    stanza_num = 0

    def flush() -> None:
        nonlocal cur_label, cur_kind, cur_lines, stanza_num
        if not cur_lines:
            return
        if cur_label is None:
            stanza_num += 1
            cur_label = f"Estrofa {stanza_num}"
        sections.append(SectionDraft(label=cur_label, kind=cur_kind, lines=tuple(cur_lines)))
        cur_lines = []

    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            if cur_lines:
                flush()
                cur_label = None
                cur_kind = "verse"
            continue
        if stripped.startswith("#") or is_tab_line(raw) or _VOICING_LINE_RE.match(stripped):
            continue
        header = parse_section_header(stripped)
        if header is not None:
            flush()
            cur_label, cur_kind = header
            continue
        if stripped.startswith("(") and stripped.endswith(")"):
            continue
        cur_lines.append(LineDraft(text=stripped, chords=(), source_line=line_no))

    flush()
    return tuple(sections)


def extract_text_sheet(
    text: str,
    *,
    is_markdown: bool = False,
    layout: str | None = None,
    where: str = "",
    fallback_title: str | None = None,
) -> ExtractionResult:
    """Parse a plain text or Markdown song sheet into an :class:`ExtractionResult`."""

    cleaned, frontmatter = _strip_markdown_frontmatter(text) if is_markdown else (text, {})
    if is_markdown:
        cleaned = _strip_code_fences(cleaned)

    meta = _extract_metadata(cleaned, frontmatter)
    choice = choose_layout(cleaned, forced=layout, where=where)
    sheet = parse_sheet(cleaned, choice.layout)

    issues: list[IngestIssue] = list(choice.issues)
    for block in sheet.blocks:
        for warning in block.warnings:
            issues.append(
                IngestIssue(
                    "warning",
                    "sheet-parse-warning",
                    f"línea {block.lyric_line_number}: {warning}",
                    where,
                )
            )

    notes: list[str] = list(meta["notes"])  # type: ignore[arg-type]
    notes.extend(sheet.notes)

    if sheet.blocks or sheet.instrumental_lines or sheet.tabs:
        sections = _build_sections_from_parsed(
            cleaned, sheet.blocks, sheet.instrumental_lines, sheet.tabs
        )
        detected_layout: str | None = choice.name
    else:
        sections = _extract_lyrics_only_sections(cleaned)
        detected_layout = None
        if sections:
            issues.append(
                IngestIssue(
                    "warning",
                    "lyrics-only",
                    "no se detectaron líneas de acordes; se extrajo solo la letra.",
                    where,
                )
            )
        else:
            issues.append(
                IngestIssue(
                    "warning",
                    "empty-extraction",
                    "no se encontraron ni acordes ni letra utilizables en el texto.",
                    where,
                )
            )

    title = meta["title"] or fallback_title
    doc = ExtractedDocument(
        title=title if isinstance(title, str) else None,
        artist=meta["artist"] if isinstance(meta["artist"], str) else None,
        composer=meta["composer"] if isinstance(meta["composer"], str) else None,
        key=meta["key"] if isinstance(meta["key"], str) else None,
        time=meta["time"] if isinstance(meta["time"], str) else None,
        tempo=meta["tempo"] if isinstance(meta["tempo"], str) else None,
        capo=meta["capo"] if isinstance(meta["capo"], int) else None,
        sections=sections,
        notes=tuple(dict.fromkeys(notes)),
        metadata={k: v for k, v in frontmatter.items() if isinstance(v, str)},
    )
    return ExtractionResult(
        adapter="markdown" if is_markdown else "text",
        document=doc,
        issues=tuple(issues),
        layout=detected_layout,
        title=doc.title,
        notes=doc.notes,
        extracted_text=text,
    )


def ingest_text_file(
    path: Path,
    *,
    is_markdown: bool = False,
    layout: str | None = None,
) -> ExtractionResult:
    text = path.read_text(encoding="utf-8", errors="replace")
    return extract_text_sheet(
        text,
        is_markdown=is_markdown,
        layout=layout,
        where=path.name,
        fallback_title=None,
    )
