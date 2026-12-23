"""Solo and tablature lane: parse ASCII and score-PDF tabs and export alphaTex / ChordPro.

Supports:
- Standard 6-string guitar and 4-string bass ASCII tablature (``e|---0---|``).
- Guitar Pro / score PDF text-layer numeric fret staves (via ``pdftotext -layout``).
- Export to **alphaTex** (``.atex``), the open text format for alphaTab / Guitar Pro
  workflows, and normalized ASCII blocks for Campfire ``{start_of_tab}``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .ingest.tools import require_tool, run_tool

_ASCII_TAB_RE = re.compile(r"^\s*([eBGDAEabgd])?\s*\|([-0-9hHpPbBrR/\\~^xX*()|.\s]{4,})\|\s*$")
_PDF_FRET_LINE_RE = re.compile(r"^\s*(?:[a-z.]+\s*)?(?:\d{1,2}\s*){2,}$", re.IGNORECASE)
_CAPO_RE = re.compile(r"\bcapo\.?\s*(?:fret\s*)?(\d+)\b", re.IGNORECASE)
_TEMPO_RE = re.compile(r"\b(?:tempo|bpm)\s*[:=]?\s*(\d+)\b", re.IGNORECASE)

STANDARD_GUITAR_TUNING = ("E4", "B3", "G3", "D3", "A2", "E2")
STANDARD_BASS_TUNING = ("G2", "D2", "A1", "E1")


@dataclass(frozen=True)
class TabNote:
    string: int  # 1-based (1 = highest string e.g. e4)
    fret: int | None  # None for dead note 'x'
    dead: bool = False
    technique: str | None = None  # 'h', 'p', 'sl', 'b', 'v'


@dataclass(frozen=True)
class TabBeat:
    notes: tuple[TabNote, ...]


@dataclass(frozen=True)
class TabMeasure:
    beats: tuple[TabBeat, ...]


@dataclass(frozen=True)
class TabTrack:
    title: str | None = None
    artist: str | None = None
    tempo: int | None = None
    capo: int | None = None
    tuning: tuple[str, ...] = STANDARD_GUITAR_TUNING
    measures: tuple[TabMeasure, ...] = ()
    notes: tuple[str, ...] = ()


def _technique_from_char(ch: str) -> str | None:
    lower = ch.lower()
    if lower in {"h", "p"}:
        return "h"
    if ch in {"/", "\\"}:
        return "sl"
    if lower == "b":
        return "b"
    if ch == "~":
        return "v"
    return None


def _parse_staff_block(staff_lines: list[str]) -> list[TabMeasure]:
    """Parse one aligned N-string ASCII staff (split into bars by '|') into TabMeasures."""

    # Split each string line into bar segments between '|'.
    per_string_bars: list[list[str]] = []
    for raw in staff_lines:
        m = _ASCII_TAB_RE.match(raw)
        if not m:
            continue
        inner = m.group(2)
        bars = [seg for seg in inner.split("|") if seg.strip()]
        if not bars:
            bars = [inner]
        per_string_bars.append(bars)

    if not per_string_bars:
        return []
    num_bars = min(len(bars) for bars in per_string_bars)
    measures: list[TabMeasure] = []

    for bar_idx in range(num_bars):
        bar_strings = [bars[bar_idx] for bars in per_string_bars]
        width = max(len(s) for s in bar_strings)
        padded = [s.ljust(width, "-") for s in bar_strings]

        # Scan left-to-right; handle 2-digit frets cleanly by consuming both columns.
        beats: list[TabBeat] = []
        col = 0
        while col < width:
            col_notes: list[TabNote] = []
            consumed_two = False
            for str_idx, line in enumerate(padded, start=1):
                ch = line[col]
                if ch.isdigit():
                    nxt = line[col + 1] if col + 1 < width else "-"
                    if nxt.isdigit():
                        fret = int(ch + nxt)
                        tech_char = line[col + 2] if col + 2 < width else "-"
                        consumed_two = True
                    else:
                        fret = int(ch)
                        tech_char = nxt
                    col_notes.append(TabNote(string=str_idx, fret=fret, technique=_technique_from_char(tech_char)))
                elif ch in {"x", "X"}:
                    col_notes.append(TabNote(string=str_idx, fret=None, dead=True))
            if col_notes:
                beats.append(TabBeat(notes=tuple(col_notes)))
            col += 2 if consumed_two else 1

        if beats:
            measures.append(TabMeasure(beats=tuple(beats)))
    return measures


def parse_ascii_tab(
    text: str,
    *,
    title: str | None = None,
    artist: str | None = None,
) -> TabTrack:
    """Parse ASCII guitar/bass tablature staves from plain text, Markdown or ChordPro."""

    lines = text.splitlines()
    measures: list[TabMeasure] = []
    capo: int | None = None
    tempo: int | None = None
    num_strings = 6

    idx = 0
    while idx < len(lines):
        if capo is None:
            cm = _CAPO_RE.search(lines[idx])
            if cm:
                capo = int(cm.group(1))
        if tempo is None:
            tm = _TEMPO_RE.search(lines[idx])
            if tm:
                tempo = int(tm.group(1))

        if _ASCII_TAB_RE.match(lines[idx]):
            block: list[str] = []
            while idx < len(lines) and _ASCII_TAB_RE.match(lines[idx]):
                block.append(lines[idx])
                idx += 1
            if len(block) in {4, 6}:
                num_strings = len(block)
                measures.extend(_parse_staff_block(block))
            elif len(block) >= 2:
                measures.extend(_parse_staff_block(block))
            continue
        idx += 1

    tuning = STANDARD_BASS_TUNING if num_strings == 4 else STANDARD_GUITAR_TUNING
    return TabTrack(
        title=title,
        artist=artist,
        tempo=tempo,
        capo=capo,
        tuning=tuning,
        measures=tuple(measures),
    )


def parse_pdf_tab_text(
    pdf_text: str,
    *,
    title: str | None = None,
    artist: str | None = None,
) -> TabTrack:
    """Parse numeric fret staves from a Guitar Pro / score PDF extracted by ``pdftotext -layout``."""

    lines = pdf_text.splitlines()
    capo: int | None = None
    tempo: int | None = None
    inferred_title = title
    inferred_artist = artist

    header_lines = [ln.strip() for ln in lines[:10] if ln.strip()]
    if inferred_title is None and header_lines:
        inferred_title = header_lines[0]
        if inferred_artist is None and len(header_lines) > 1 and not _CAPO_RE.search(header_lines[1]):
            inferred_artist = header_lines[1]

    for ln in lines[:40]:
        if capo is None:
            cm = _CAPO_RE.search(ln)
            if cm:
                capo = int(cm.group(1))
        if tempo is None:
            tm = _TEMPO_RE.search(ln)
            if tm:
                tempo = int(tm.group(1))

    # Detect contiguous blocks of 4..6 numeric fret rows (Guitar Pro renders 6
    # horizontal lines of fret numbers, optionally prefixed by track label like 's.guit.').
    measures: list[TabMeasure] = []
    idx = 0
    while idx < len(lines):
        if _PDF_FRET_LINE_RE.match(lines[idx]):
            block: list[str] = []
            while idx < len(lines) and _PDF_FRET_LINE_RE.match(lines[idx]):
                block.append(lines[idx])
                idx += 1
            if 4 <= len(block) <= 6:
                measures.extend(_parse_numeric_staff_block(block))
            continue
        idx += 1

    notes = (
        "Tablatura extraída desde capa de texto PDF (aproximación rítmica por columnas; "
        "revisar duraciones y técnicas antes de usar como partitura definitiva).",
    )
    return TabTrack(
        title=inferred_title,
        artist=inferred_artist,
        tempo=tempo,
        capo=capo,
        tuning=STANDARD_GUITAR_TUNING,
        measures=tuple(measures),
        notes=notes,
    )


def _parse_numeric_staff_block(block: list[str]) -> list[TabMeasure]:
    """Convert a 4..6-row block of column-aligned fret numbers into TabMeasures."""

    # Collect (x_col, string_1based, fret) for every numeric fret token.
    events: list[tuple[int, int, int]] = []
    for str_idx, line in enumerate(block, start=1):
        # Mask any leading instrument label like "s.guit."
        cleaned = re.sub(r"^[a-zA-Z.]+", lambda m: " " * len(m.group(0)), line)
        for match in re.finditer(r"\b(\d{1,2})\b", cleaned):
            fret = int(match.group(1))
            if 0 <= fret <= 24:
                events.append((match.start(), str_idx, fret))

    if not events:
        return []
    events.sort(key=lambda item: (item[0], item[1]))

    # Group notes within 2 columns into simultaneous beats, and split measures
    # when a large horizontal gap (>= 14 columns) appears.
    beats_with_x: list[tuple[int, TabBeat]] = []
    cur_x = events[0][0]
    cur_notes: list[TabNote] = []
    for x, string_no, fret in events:
        if abs(x - cur_x) <= 2:
            cur_notes.append(TabNote(string=string_no, fret=fret))
        else:
            beats_with_x.append((cur_x, TabBeat(notes=tuple(cur_notes))))
            cur_x = x
            cur_notes = [TabNote(string=string_no, fret=fret)]
    if cur_notes:
        beats_with_x.append((cur_x, TabBeat(notes=tuple(cur_notes))))

    measures: list[TabMeasure] = []
    cur_measure: list[TabBeat] = []
    prev_x: int | None = None
    for x, beat in beats_with_x:
        if prev_x is not None and (x - prev_x) >= 14 and cur_measure:
            measures.append(TabMeasure(beats=tuple(cur_measure)))
            cur_measure = []
        cur_measure.append(beat)
        prev_x = x
    if cur_measure:
        measures.append(TabMeasure(beats=tuple(cur_measure)))
    return measures


def parse_tablature_file(path: Path) -> TabTrack:
    """Parse tablature from a PDF, text, Markdown or ChordPro file."""

    path = Path(path)
    if path.suffix.lower() == ".pdf":
        require_tool("pdftotext", "extraer tablatura de PDF")
        text = run_tool(["pdftotext", "-layout", str(path), "-"], timeout=60).stdout
        track = parse_pdf_tab_text(text)
        if not track.measures:
            track = parse_ascii_tab(text, title=track.title, artist=track.artist)
        return track
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_ascii_tab(text, title=path.stem.replace("_", " ").replace("+", " ").strip() or None)


def render_alphatex(track: TabTrack) -> str:
    """Render a :class:`TabTrack` into standard alphaTex (``.atex``) markup."""

    header: list[str] = []
    if track.title:
        header.append(f'\\title "{track.title}"')
    if track.artist:
        header.append(f'\\artist "{track.artist}"')
    if track.tempo:
        header.append(f"\\tempo {track.tempo}")
    if track.capo:
        header.append(f"\\capo {track.capo}")
    header.append(f"\\tuning {' '.join(track.tuning)}")
    header.append(".")

    def fmt_note(note: TabNote) -> str:
        base = f"x.{note.string}" if note.dead or note.fret is None else f"{note.fret}.{note.string}"
        if note.technique:
            return f"{base}{{{note.technique}}}"
        return base

    def fmt_beat(beat: TabBeat) -> str:
        if len(beat.notes) == 1:
            return fmt_note(beat.notes[0])
        inner = " ".join(fmt_note(n) for n in beat.notes)
        return f"({inner})"

    body_lines: list[str] = []
    for idx, measure in enumerate(track.measures):
        beats_str = " ".join(fmt_beat(b) for b in measure.beats)
        prefix = ":8 " if idx == 0 else ""
        body_lines.append(f"{prefix}{beats_str} |")

    if not body_lines:
        body_lines.append(":4 r |")
    return "\n".join([*header, *body_lines]) + "\n"


def render_ascii_tab(track: TabTrack, *, measures_per_row: int = 4) -> str:
    """Render a :class:`TabTrack` back into clean monospace ASCII tablature."""

    num_strings = len(track.tuning)
    names = ["e", "B", "G", "D", "A", "E"] if num_strings == 6 else ["G", "D", "A", "E"]
    rows_out: list[str] = []
    for start in range(0, len(track.measures), measures_per_row):
        chunk = track.measures[start : start + measures_per_row]
        lines = [f"{names[i]}|" for i in range(num_strings)]
        for measure in chunk:
            for beat in measure.beats:
                by_str = {n.string: ("x" if n.dead or n.fret is None else str(n.fret)) for n in beat.notes}
                col_w = max((len(v) for v in by_str.values()), default=1) + 1
                for i in range(num_strings):
                    val = by_str.get(i + 1, "-")
                    lines[i] += val.ljust(col_w, "-")
            for i in range(num_strings):
                lines[i] += "|"
        rows_out.append("\n".join(lines))
    return "\n\n".join(rows_out) + ("\n" if rows_out else "")
