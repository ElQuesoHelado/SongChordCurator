"""ChordPro (.cho / .chopro / .crd) ingestion adapter.

Supports re-importing charts edited in Campfire (as a new immutable source,
never overwriting canonical charts directly) as well as external ChordPro files.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..chordpro import INSTRUMENTAL_SECTION_KINDS
from ..sheet import ChordPlacement, is_chord, normalize_latin_chord
from .contract import (
    ExtractedDocument,
    ExtractionResult,
    IngestIssue,
    LineDraft,
    SectionDraft,
)

_DIRECTIVE_RE = re.compile(r"^\{([a-zA-Z0-9_-]+)(?:\s*:\s*(.*?)|\s+(.*?))?\}$")
_TOKEN_RE = re.compile(r"\S+")

_START_ALIASES = {
    "start_of_verse": "verse",
    "sov": "verse",
    "start_of_chorus": "chorus",
    "soc": "chorus",
    "start_of_bridge": "bridge",
    "sob": "bridge",
    "start_of_intro": "intro",
    "start_of_outro": "outro",
    "start_of_pre_chorus": "pre_chorus",
    "start_of_solo": "solo",
    "start_of_instrumental": "instrumental",
    "start_of_tab": "tab",
    "sot": "tab",
}
_END_ALIASES = {
    "end_of_verse",
    "eov",
    "end_of_chorus",
    "eoc",
    "end_of_bridge",
    "eob",
    "end_of_intro",
    "end_of_outro",
    "end_of_pre_chorus",
    "end_of_solo",
    "end_of_instrumental",
    "end_of_tab",
    "eot",
}
_DEFAULT_LABELS = {
    "verse": "Estrofa",
    "chorus": "Estribillo",
    "bridge": "Puente",
    "intro": "Intro",
    "outro": "Outro",
    "pre_chorus": "Pre-coro",
    "solo": "Solo",
    "instrumental": "Instrumental",
    "tab": "Tablatura",
}


def _char_pos_to_anchor(char_pos: int, token_spans: list[tuple[str, int, int]]) -> tuple[int, int, str]:
    best = (0, 0, token_spans[0][0])
    best_dist = float("inf")
    for tok_idx, (token, start, end) in enumerate(token_spans):
        if start <= char_pos <= end:
            return tok_idx, char_pos - start, token
        for edge_pos, offset in ((start, 0), (end, len(token))):
            dist = abs(char_pos - edge_pos)
            if dist < best_dist:
                best_dist = dist
                best = (tok_idx, offset, token)
    return best


def _parse_inline_line(
    raw: str, line_no: int, where: str, issues: list[IngestIssue]
) -> LineDraft | None:
    plain_chars: list[str] = []
    raw_chords: list[tuple[str, int]] = []
    idx = 0
    while idx < len(raw):
        if raw[idx] == "[":
            end = raw.find("]", idx + 1)
            if end == -1:
                issues.append(
                    IngestIssue("warning", "chordpro-unclosed-bracket", f"línea {line_no}: '[' sin cerrar", where)
                )
                plain_chars.append(raw[idx])
                idx += 1
                continue
            token = raw[idx + 1 : end].strip()
            if token.startswith("*"):
                # ChordPro annotation, ignore as chord.
                idx = end + 1
                continue
            chord = token if is_chord(token) else normalize_latin_chord(token)
            if chord is not None:
                raw_chords.append((chord, len(plain_chars)))
            elif token:
                issues.append(
                    IngestIssue("warning", "chordpro-invalid-chord", f"línea {line_no}: acorde no reconocido '{token}'", where)
                )
            idx = end + 1
            continue
        plain_chars.append(raw[idx])
        idx += 1

    plain = "".join(plain_chars).rstrip()
    if not plain.strip() and not raw_chords:
        return None
    if not plain.strip() and raw_chords:
        placements = tuple(
            ChordPlacement(chord=chord, column=pos, before=0, offset=0, token="")
            for pos, (chord, _) in enumerate(raw_chords)
        )
        return LineDraft(text="", chords=placements, source_line=line_no)

    token_spans = [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(plain)]
    placements_list: list[ChordPlacement] = []
    for chord, char_pos in raw_chords:
        before, offset, tok = _char_pos_to_anchor(char_pos, token_spans)
        placements_list.append(
            ChordPlacement(chord=chord, column=char_pos, before=before, offset=offset, token=tok)
        )
    return LineDraft(text=plain, chords=tuple(placements_list), source_line=line_no)


def extract_chordpro(
    text: str,
    *,
    where: str = "",
    fallback_title: str | None = None,
) -> ExtractionResult:
    title: str | None = None
    artist: str | None = None
    composer: str | None = None
    key: str | None = None
    time: str | None = None
    tempo: str | None = None
    capo: int | None = None
    notes: list[str] = []
    metadata: dict[str, str] = {}
    issues: list[IngestIssue] = []

    sections: list[SectionDraft] = []
    cur_kind = "verse"
    cur_label: str | None = None
    cur_lines: list[LineDraft] = []
    cur_tab: list[str] = []
    in_explicit = False
    in_tab = False
    auto_section = 0

    def flush() -> None:
        nonlocal cur_kind, cur_label, cur_lines, cur_tab, auto_section
        if cur_tab:
            sections.append(SectionDraft(label=cur_label or "Tablatura", kind="tab", tab=tuple(cur_tab)))
            cur_tab = []
            cur_label = None
            return
        if not cur_lines:
            return
        all_empty_text = all(not line.text.strip() for line in cur_lines)
        kind = cur_kind
        if all_empty_text and kind not in INSTRUMENTAL_SECTION_KINDS:
            kind = "instrumental"
        label = cur_label
        if not label:
            auto_section += 1
            label = f"{_DEFAULT_LABELS.get(kind, 'Sección')} {auto_section}"
        sections.append(
            SectionDraft(
                label=label,
                kind=kind,
                lines=tuple(cur_lines),
                instrumental=all_empty_text,
            )
        )
        cur_lines = []
        cur_label = None

    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if stripped.startswith("#"):
            continue
        if not stripped:
            if not in_explicit and not in_tab and cur_lines:
                flush()
                cur_kind = "verse"
            continue

        if stripped.startswith("{") and stripped.endswith("}"):
            match = _DIRECTIVE_RE.match(stripped)
            if match:
                name = match.group(1).lower()
                val = (match.group(2) if match.group(2) is not None else match.group(3) or "").strip()
                if name in {"title", "t"} and val:
                    title = val
                elif name in {"subtitle", "st"} and val:
                    metadata["subtitle"] = val
                elif name == "artist" and val:
                    artist = val
                elif name == "composer" and val:
                    composer = val
                elif name == "key" and val:
                    key = val
                elif name == "time" and val:
                    time = val
                elif name == "tempo" and val:
                    tempo = val
                elif name == "capo" and val.isdigit():
                    capo = int(val)
                elif name in {"comment", "c", "ci", "cb"} and val:
                    notes.append(val)
                elif name in _START_ALIASES:
                    flush()
                    cur_kind = _START_ALIASES[name]
                    cur_label = val or _DEFAULT_LABELS.get(cur_kind, "Sección")
                    in_explicit = True
                    in_tab = cur_kind == "tab"
                elif name in _END_ALIASES:
                    flush()
                    in_explicit = False
                    in_tab = False
                    cur_kind = "verse"
                elif val:
                    metadata[name] = val
                continue

        if in_tab:
            cur_tab.append(raw.rstrip())
            continue

        draft = _parse_inline_line(raw, line_no, where, issues)
        if draft is not None:
            cur_lines.append(draft)

    flush()
    doc = ExtractedDocument(
        title=title or fallback_title,
        artist=artist,
        composer=composer,
        key=key,
        time=time,
        tempo=tempo,
        capo=capo,
        sections=tuple(sections),
        notes=tuple(dict.fromkeys(notes)),
        metadata=metadata,
    )
    return ExtractionResult(
        adapter="chordpro",
        document=doc,
        issues=tuple(issues),
        layout=None,
        title=doc.title,
        notes=doc.notes,
        extracted_text=text,
    )


def ingest_chordpro_file(path: Path) -> ExtractionResult:
    text = path.read_text(encoding="utf-8", errors="replace")
    fallback_title = path.stem.replace("_", " ").replace("--", " - ").strip()
    return extract_chordpro(text, where=path.name, fallback_title=fallback_title or None)
