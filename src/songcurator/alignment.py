"""Cross-check canonical chord anchors against their chord sources.

A human (or an agent) can write anchors that look valid but drift from where
the source document actually places each chord. This module re-parses every
declared chord source according to its format (plain text, Markdown, ChordPro,
DOCX, PDF or companion extracted evidence) and compares the resulting
(token, offset) anchors with the canonical chart for the default chord variant.

If a source declares ``language``, every vocal line of that lyric track must
also appear literally in the source (accents and spelling included). Without
that declaration, only lines whose text matches a source line are compared.
"""

from __future__ import annotations

import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from .metrics import LayoutError, get_layout
from .model import Song, Source, Version
from .sheet import ChordPlacement, ParsedBlock, is_chord, parse_sheet
from .validate import Issue

_TOKEN_RE = re.compile(r"\S+")
_CHORDPRO_EXTS = {".cho", ".chopro", ".crd", ".chordpro"}
_BINARY_MEDIA_EXTS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi",
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus",
    ".gp", ".gp7", ".gp8", ".gpif",
}
_STRICT_CODES = {
    "source-missing",
    "source-parse-warning",
    "alignment-no-track",
    "alignment-no-match",
    "alignment-missing-line",
    "alignment-drift",
    "alignment-chords",
}


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def _anchor_text(token: str, offset: int) -> str:
    return f"{token[:offset]}|{token[offset:]}"


def _short(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _parse_chordpro_blocks(text: str) -> list[ParsedBlock]:
    """Convert inline ChordPro lines ``[Em]Ódiame`` into ``ParsedBlock`` instances."""

    blocks: list[ParsedBlock] = []
    in_tab = False
    for line_number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("{"):
            lower = stripped.lower()
            if lower.startswith("{start_of_tab"):
                in_tab = True
            elif lower.startswith("{end_of_tab"):
                in_tab = False
            continue
        if in_tab or "[" not in raw:
            continue
        plain_chars: list[str] = []
        raw_chords: list[tuple[str, int]] = []
        idx = 0
        while idx < len(raw):
            if raw[idx] == "[":
                end = raw.find("]", idx + 1)
                if end != -1:
                    chord = raw[idx + 1 : end].strip()
                    if is_chord(chord):
                        raw_chords.append((chord, len(plain_chars)))
                    idx = end + 1
                    continue
            plain_chars.append(raw[idx])
            idx += 1
        plain = "".join(plain_chars).rstrip()
        if not plain.strip() or not raw_chords:
            continue
        token_spans = [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(plain)]
        if not token_spans:
            continue
        placements: list[ChordPlacement] = []
        for chord, char_pos in raw_chords:
            before, offset, token = _char_pos_to_anchor(char_pos, token_spans)
            placements.append(
                ChordPlacement(chord=chord, column=char_pos, before=before, offset=offset, token=token)
            )
        blocks.append(
            ParsedBlock(
                index=len(blocks),
                chord_line_number=line_number,
                lyric_line_number=line_number,
                text=plain,
                tokens=[tok for tok, _, _ in token_spans],
                chords=placements,
            )
        )
    return blocks


def _char_pos_to_anchor(
    char_pos: int, token_spans: list[tuple[str, int, int]]
) -> tuple[int, int, str]:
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


def _extract_docx_text(path: Path) -> str:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        xml_bytes = archive.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    lines: list[str] = []
    for para in root.findall(".//w:body/w:p", ns):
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


def _blocks_from_extracted_json(extracted_path: Path) -> list[ParsedBlock]:
    data = json.loads(extracted_path.read_text(encoding="utf-8"))
    doc = data.get("document", {})
    blocks: list[ParsedBlock] = []
    for section in doc.get("sections", []):
        for line in section.get("lines", []):
            text = str(line.get("text", "")).rstrip()
            chords_raw = line.get("chords", [])
            if not text.strip() or not chords_raw:
                continue
            tokens = [m.group(0) for m in _TOKEN_RE.finditer(text)]
            placements = [
                ChordPlacement(
                    chord=str(c["chord"]),
                    column=int(c.get("column", 0)),
                    before=int(c["before"]),
                    offset=int(c["offset"]),
                    token=str(c.get("token", tokens[int(c["before"])] if int(c["before"]) < len(tokens) else "")),
                    x=float(c.get("x", 0.0)),
                    distance=float(c.get("distance", 0.0)),
                )
                for c in chords_raw
            ]
            line_num = int(line.get("source_line") or len(blocks) + 1)
            blocks.append(
                ParsedBlock(
                    index=len(blocks),
                    chord_line_number=line_num,
                    lyric_line_number=line_num,
                    text=text,
                    tokens=tokens,
                    chords=placements,
                )
            )
    return blocks


def _load_source_blocks(song_dir: Path, source: Source) -> tuple[list[ParsedBlock], list[Issue]]:
    issues: list[Issue] = []
    where = f"sources.{source.id}"
    assert source.path is not None
    path = song_dir / source.path
    if not path.is_file():
        return [], [Issue("warning", "source-missing", f"no existe el archivo fuente '{source.path}'", where)]

    suffix = path.suffix.lower()
    kind = source.kind.lower()

    # Companion extracted JSON evidence (e.g. from video OCR, PDF or web ingest).
    extracted_json = song_dir / "extracted" / f"{source.id}.json"
    if (
        kind in {"video", "video-youtube", "audio", "pdf", "web", "guitar-pro"}
        or suffix in _BINARY_MEDIA_EXTS
        or suffix == ".pdf"
    ):
        if extracted_json.is_file():
            try:
                return _blocks_from_extracted_json(extracted_json), issues
            except (OSError, ValueError, KeyError) as exc:
                return [], [
                    Issue("warning", "source-parse-warning", f"no se pudo leer {extracted_json.name}: {exc}", where)
                ]
        # Binary media or PDF without companion extraction cannot be parsed as UTF-8 text.
        return [], issues

    if kind == "chordpro" or suffix in _CHORDPRO_EXTS:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            return [], [Issue("warning", "source-parse-warning", f"archivo no legible en UTF-8: {exc}", where)]
        return _parse_chordpro_blocks(text), issues

    try:
        layout = get_layout(source.layout)
    except LayoutError:
        # validate_song already reports invalid layouts as an error.
        return [], []

    if kind == "docx" or suffix == ".docx":
        try:
            text = _extract_docx_text(path)
        except (OSError, zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
            return [], [Issue("warning", "source-parse-warning", f"no se pudo leer DOCX: {exc}", where)]
    else:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # Unknown binary file declared as chords without companion extraction.
            return [], [
                Issue(
                    "warning",
                    "source-parse-warning",
                    f"la fuente '{source.path}' no es texto UTF-8; usá un extractor o `extracted/{source.id}.json`",
                    where,
                )
            ]

    sheet = parse_sheet(text, layout)
    for block in sheet.blocks:
        for warning in block.warnings:
            issues.append(
                Issue("warning", "source-parse-warning", f"línea {block.lyric_line_number}: {warning}", where)
            )
    return sheet.blocks, issues


def _check_version_source(version: Version, source: Source, blocks: list[ParsedBlock]) -> list[Issue]:
    issues: list[Issue] = []
    if source.language is not None and source.language not in version.lyric_tracks:
        issues.append(
            Issue(
                "warning",
                "alignment-no-track",
                f"la fuente '{source.id}' está en '{source.language}', pero la versión no tiene esa pista de letra",
                f"versions/{version.id}.yaml",
            )
        )
        return issues

    by_lyric: dict[str, list[ParsedBlock]] = defaultdict(list)
    for block in blocks:
        by_lyric[_normalize(block.text)].append(block)

    seen_sections: set[str] = set()
    found_lines = 0
    for entry in version.order:
        if entry.section in seen_sections:
            continue
        seen_sections.add(entry.section)
        section = version.sections.get(entry.section)
        if section is None or section.kind == "tab" or section.is_instrumental:
            continue
        section_events = {event.id: event for event in section.chords}
        if source.language is not None:
            languages = [source.language] if source.language in section.lyrics else []
        else:
            languages = sorted(section.lyrics)
        for language in languages:
            for line_index, line in enumerate(section.lyrics[language]):
                where = (
                    f"versions/{version.id}.yaml sections.{section.id}.lyrics.{language}[{line_index}]"
                )
                candidates = by_lyric.get(_normalize(line.text))
                if not candidates:
                    if source.language is not None:
                        issues.append(
                            Issue(
                                "warning",
                                "alignment-missing-line",
                                f"la línea '{_short(line.text)}' no aparece literal en la fuente "
                                f"'{source.id}' (¿ortografía, tilde o espaciado distinto?)",
                                where,
                            )
                        )
                    continue
                found_lines += 1

                tokens = [match.group(0) for match in _TOKEN_RE.finditer(line.text)]
                anchors = sorted(line.anchors, key=lambda anchor: (anchor.before, anchor.offset))
                actual: list[tuple[str, int, int, str]] = []
                for anchor in anchors:
                    event = section_events.get(anchor.event)
                    if event is None or not 0 <= anchor.before < len(tokens):
                        break
                    if token_offset_out_of_range(tokens[anchor.before], anchor.offset):
                        break
                    actual.append(
                        (event.chords[version.default_variant], anchor.before, anchor.offset, tokens[anchor.before])
                    )
                else:
                    actual_signature = [(chord, before, offset) for chord, before, offset, _ in actual]
                    if any(
                        [(p.chord, p.before, p.offset) for p in candidate.chords] == actual_signature
                        for candidate in candidates
                    ):
                        continue

                    actual_chords = [chord for chord, _, _, _ in actual]
                    same_chords = [
                        candidate
                        for candidate in candidates
                        if [placement.chord for placement in candidate.chords] == actual_chords
                    ]
                    if same_chords:
                        expected = same_chords[0]
                        differences: list[str] = []
                        for (chord, before, offset, token), placement in zip(actual, expected.chords):
                            if (before, offset) != (placement.before, placement.offset):
                                differences.append(
                                    f"{chord}: fuente '{_anchor_text(placement.token, placement.offset)}', "
                                    f"chart '{_anchor_text(token, offset)}'"
                                )
                        issues.append(
                            Issue(
                                "warning",
                                "alignment-drift",
                                f"los anclajes no coinciden con la fuente '{source.id}' "
                                f"({'; '.join(differences)})",
                                where,
                            )
                        )
                    else:
                        source_chords = " ".join(placement.chord for placement in candidates[0].chords)
                        issues.append(
                            Issue(
                                "warning",
                                "alignment-chords",
                                f"los acordes de la línea no coinciden con la fuente '{source.id}' "
                                f"(chart: {' '.join(actual_chords)}; fuente: {source_chords})",
                                where,
                            )
                        )

    if source.language is None and found_lines == 0:
        issues.append(
            Issue(
                "warning",
                "alignment-no-match",
                f"ninguna línea de la versión coincide con la fuente '{source.id}'",
                f"versions/{version.id}.yaml",
            )
        )
    return issues


def token_offset_out_of_range(token: str, offset: int) -> bool:
    return not 0 <= offset <= len(token)


def _apply_policy(issues: list[Issue], strict: bool) -> list[Issue]:
    if not strict:
        return issues
    return [
        replace(issue, severity="error") if issue.code in _STRICT_CODES else issue
        for issue in issues
    ]


def check_alignment(song: Song, song_dir: Path) -> list[Issue]:
    """Compare every version with its chord sources that have a file path.

    In the default ``strict`` mode, any mismatch with the declared chord source
    is an error and blocks the build. A version that deliberately departs from
    its source can set ``alignment: advisory`` and justify it in ``notes``.
    """

    song_dir = Path(song_dir)
    sources = song.sources_by_id
    issues: list[Issue] = []
    cache: dict[str, tuple[list[ParsedBlock], list[Issue]]] = {}
    seen: set[tuple[str, str, str, str]] = set()

    for version in song.versions:
        strict = version.alignment == "strict"
        for source_id in version.sources:
            source = sources.get(source_id)
            if source is None or source.path is None or "chords" not in source.roles:
                continue
            if source_id not in cache:
                cache[source_id] = _load_source_blocks(song_dir, source)
            blocks, load_issues = cache[source_id]
            raw: list[Issue] = list(load_issues)
            if blocks:
                raw.extend(_check_version_source(version, source, blocks))
            for issue in _apply_policy(raw, strict):
                key = (issue.severity, issue.code, issue.where, issue.message)
                if key in seen:
                    continue
                seen.add(key)
                issues.append(issue)
    return issues
