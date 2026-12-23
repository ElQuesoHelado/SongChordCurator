"""Validation rules for canonical songs and generated ChordPro exports."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .chordpro import INSTRUMENTAL_SECTION_KINDS, SECTION_DIRECTIVES
from .metrics import LayoutError, get_layout
from .model import Section, Song, Version
from .sheet import is_chord

Severity = Literal["error", "warning"]

_SECTION_DIRECTIVES = {start: end for start, end in SECTION_DIRECTIVES.values()}
_ALLOWED_DIRECTIVES = {
    "title",
    "subtitle",
    "artist",
    "composer",
    "lyricist",
    "arranger",
    "album",
    "year",
    "key",
    "capo",
    "time",
    "tempo",
    "duration",
    "language",
    "comment",
    *_SECTION_DIRECTIVES.keys(),
    *_SECTION_DIRECTIVES.values(),
}
_DIRECTIVE_RE = re.compile(r"^\{([a-z_]+)(?::\s*(.*?))?\}$")


@dataclass(frozen=True)
class Issue:
    severity: Severity
    code: str
    message: str
    where: str = ""

    def __str__(self) -> str:
        location = f"{self.where}: " if self.where else ""
        return f"[{self.severity}] {location}{self.message} ({self.code})"


def _error(code: str, message: str, where: str = "") -> Issue:
    return Issue("error", code, message, where)


def _warning(code: str, message: str, where: str = "") -> Issue:
    return Issue("warning", code, message, where)


def _token_spans(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(0), match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def _validate_section(section: Section, version: Version, where: str) -> list[Issue]:
    issues: list[Issue] = []
    if section.kind not in SECTION_DIRECTIVES:
        issues.append(
            _error("invalid-section-kind", f"tipo de sección no soportado: '{section.kind}'", where)
        )

    event_ids: list[str] = []
    for index, event in enumerate(section.chords):
        if event.id in event_ids:
            issues.append(_error("duplicate-event", f"id de acorde duplicado: '{event.id}'", f"{where}.chords[{index}]"))
        event_ids.append(event.id)
        for variant_id, chord in event.chords.items():
            if not is_chord(chord):
                issues.append(
                    _error(
                        "invalid-chord",
                        f"acorde inválido '{chord}' para la variante '{variant_id}'",
                        f"{where}.chords[{index}]",
                    )
                )

    if section.kind == "tab":
        if not section.tab:
            issues.append(_error("empty-tab", "la sección de tablatura no tiene líneas", where))
        return issues

    if not section.chords:
        issues.append(_error("empty-section", "la sección no tiene eventos de acorde", where))

    # Purely instrumental sections (intro/outro/solo/instrumental with no lyrics)
    # render their chord sequence directly and do not require lyric anchors.
    if section.is_instrumental and section.kind in INSTRUMENTAL_SECTION_KINDS:
        return issues

    events_by_id = {event.id: event for event in section.chords}
    for language in sorted(version.lyric_tracks):
        lines = section.lyrics.get(language)
        if not lines:
            issues.append(_error("missing-lyrics", f"falta la pista de letra '{language}'", where))
            continue
        used_events: set[str] = set()
        for line_index, line in enumerate(lines):
            line_where = f"{where}.lyrics.{language}[{line_index}]"
            tokens = _token_spans(line.text)
            if not tokens:
                issues.append(_error("empty-line", "la línea de letra está vacía", line_where))
                continue
            if "[" in line.text or "]" in line.text or line.text.lstrip().startswith("{"):
                issues.append(
                    _error(
                        "invalid-lyric-markup",
                        "la línea de letra contiene corchetes o directivas sin escapar",
                        line_where,
                    )
                )
            last_pos: tuple[int, int] | None = None
            used_positions: dict[tuple[int, int], str] = {}
            for anchor in line.anchors:
                anchor_where = f"{line_where}.anchors"
                if anchor.event not in events_by_id:
                    issues.append(
                        _error("unknown-event", f"el anclaje referencia un evento inexistente: '{anchor.event}'", anchor_where)
                    )
                    continue
                used_events.add(anchor.event)
                if anchor.before >= len(tokens):
                    issues.append(
                        _error(
                            "anchor-out-of-range",
                            f"before={anchor.before} pero la línea tiene {len(tokens)} tokens",
                            anchor_where,
                        )
                    )
                    continue
                token, _, _ = tokens[anchor.before]
                if anchor.offset > len(token):
                    issues.append(
                        _error(
                            "offset-out-of-range",
                            f"offset={anchor.offset} excede '{token}' ({len(token)} caracteres)",
                            anchor_where,
                        )
                    )
                    continue
                position = (anchor.before, anchor.offset)
                if position in used_positions:
                    issues.append(
                        _error(
                            "duplicate-anchor-position",
                            f"'{anchor.event}' y '{used_positions[position]}' comparten la misma posición",
                            anchor_where,
                        )
                    )
                used_positions[position] = anchor.event
                if last_pos is not None and position < last_pos:
                    issues.append(
                        _error("anchor-order", f"el anclaje '{anchor.event}' está fuera de orden", anchor_where)
                    )
                last_pos = position
        missing_events = sorted(set(events_by_id) - used_events)
        if missing_events:
            issues.append(
                _error(
                    "unused-event",
                    f"eventos sin anclaje en la letra '{language}': {', '.join(missing_events)}",
                    where,
                )
            )
    return issues


def validate_version(version: Version, source_ids: set[str] | None = None) -> list[Issue]:
    issues: list[Issue] = []
    where = f"versions/{version.id}"
    if not version.variants:
        issues.append(_error("no-variants", "la versión no declara variantes", where))
    if version.default_variant not in version.variants:
        issues.append(_error("default-variant", "default_variant no existe", where))
    if not version.lyric_tracks:
        issues.append(_error("no-lyrics", "la versión no declara pistas de letra", where))
    if not version.order:
        issues.append(_error("empty-order", "la versión no tiene orden de secciones", where))
    if not version.sources:
        issues.append(_warning("no-sources", "la versión no declara fuentes", where))
    if version.alignment not in {"strict", "advisory"}:
        issues.append(
            _error(
                "invalid-alignment",
                f"alignment debe ser 'strict' o 'advisory', no '{version.alignment}'",
                where,
            )
        )

    referenced_sections: set[str] = set()
    for entry_index, entry in enumerate(version.order):
        if entry.section not in version.sections:
            issues.append(
                _error("unknown-section", f"la sección '{entry.section}' no existe", f"{where}.order[{entry_index}]")
            )
        else:
            referenced_sections.add(entry.section)
    for section_id in sorted(set(version.sections) - referenced_sections):
        issues.append(
            _warning("unused-section", f"la sección '{section_id}' no aparece en order", f"{where}.sections.{section_id}")
        )

    seen_events: dict[str, str] = {}
    for section in version.sections.values():
        for event in section.chords:
            if event.id in seen_events:
                issues.append(
                    _error(
                        "duplicate-event-id",
                        f"id de acorde '{event.id}' ya existe en la sección '{seen_events[event.id]}'",
                        f"{where}.sections.{section.id}",
                    )
                )
            else:
                seen_events[event.id] = section.id
        issues.extend(_validate_section(section, version, f"{where}.sections.{section.id}"))
    if source_ids is not None:
        for source_id in version.sources:
            if source_id not in source_ids:
                issues.append(_error("unknown-source", f"fuente inexistente: '{source_id}'", where))
    return issues


def validate_song(song: Song) -> list[Issue]:
    issues: list[Issue] = []
    source_ids: list[str] = []
    for index, source in enumerate(song.sources):
        where = f"song.yaml.sources[{index}]"
        if source.id in source_ids:
            issues.append(_error("duplicate-source", f"id de fuente duplicado: '{source.id}'", where))
        source_ids.append(source.id)
        if not source.roles:
            issues.append(_error("source-roles", "la fuente no declara roles", where))
        if not source.path and not source.url:
            issues.append(_warning("source-no-location", "la fuente no tiene path ni url", where))
        if source.layout is not None:
            try:
                get_layout(source.layout)
            except LayoutError as exc:
                issues.append(_error("invalid-layout", str(exc), where))
    if not song.versions:
        issues.append(_error("no-versions", "la canción no tiene versiones", "song.yaml"))
    version_ids = [version.id for version in song.versions]
    if len(version_ids) != len(set(version_ids)):
        issues.append(_error("duplicate-version", "hay ids de versión duplicados", "song.yaml"))
    for version in song.versions:
        issues.extend(validate_version(version, set(source_ids)))
    return issues


def validate_chordpro(text: str) -> list[Issue]:
    """Validate the subset of ChordPro emitted by songcurator.

    This is a fast, offline gate. It does not replace opening the result in
    Campfire: Campfire's own parser is the final compatibility check.
    """

    issues: list[Issue] = []
    stack: list[tuple[str, int]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        where = f"línea {line_number}"
        if stripped.startswith("{"):
            match = _DIRECTIVE_RE.match(stripped)
            if not match:
                issues.append(_error("bad-directive", f"directiva mal formada: {stripped}", where))
                continue
            name = match.group(1)
            if name not in _ALLOWED_DIRECTIVES:
                issues.append(_error("unknown-directive", f"directiva no permitida en la salida: '{name}'", where))
                continue
            if name.startswith("start_of_"):
                stack.append((name, line_number))
            elif name.startswith("end_of_"):
                if not stack:
                    issues.append(_error("unexpected-end", f"'{name}' sin sección abierta", where))
                    continue
                start_name, start_line = stack.pop()
                expected = _SECTION_DIRECTIVES.get(start_name)
                if expected != name:
                    issues.append(
                        _error(
                            "mismatched-section",
                            f"'{start_name}' (línea {start_line}) se cierra con '{name}'",
                            where,
                        )
                    )
            continue

        if stack and stack[-1][0] == "start_of_tab":
            # Tab environments contain monospace ASCII guitar tab, not inline chords.
            continue

        if stripped.startswith("}") or stripped.endswith("{"):
            issues.append(_error("bad-directive", "llave de directiva suelta", where))

        in_chord = False
        chord_chars: list[str] = []
        for character in line:
            if character == "[":
                if in_chord:
                    issues.append(_error("nested-bracket", "corchete '[' dentro de otro acorde", where))
                    break
                in_chord = True
                chord_chars = []
            elif character == "]":
                if not in_chord:
                    issues.append(_error("stray-bracket", "corchete ']' sin apertura", where))
                    break
                in_chord = False
                chord = "".join(chord_chars)
                if not is_chord(chord):
                    issues.append(_error("invalid-chord", f"acorde inválido en la salida: '{chord}'", where))
            elif in_chord:
                chord_chars.append(character)
        if in_chord:
            issues.append(_error("unclosed-bracket", "acorde '[' sin cerrar", where))

    for start_name, start_line in stack:
        issues.append(
            _error("unclosed-section", f"'{start_name}' abierto en la línea {start_line} no se cierra", f"línea {start_line}")
        )
    return issues
