"""Validation rules for canonical songs and generated ChordPro exports."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .chordpro import INSTRUMENTAL_SECTION_KINDS, SECTION_DIRECTIVES, is_http_url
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
    "define",
    "meta",
    *_SECTION_DIRECTIVES.keys(),
    *_SECTION_DIRECTIVES.values(),
}
_DIRECTIVE_RE = re.compile(r"^\{([a-z_]+)(?::\s*(.*?))?\}$")
_FRET_NUM_RE = re.compile(r"^\d+$")
_FINGER_RE = re.compile(r"^[0-4x-]$")


def _validate_define_spec(spec: str) -> str | None:
    """Validate a Campfire 6.2.0 ``{define: ...}`` body and return an error message if invalid."""

    tokens = spec.split()
    if not tokens:
        return "definición vacía en define"
    chord = tokens[0]
    if not is_chord(chord):
        return f"acorde inválido en define: '{chord}'"
    idx = 1
    if idx < len(tokens) and tokens[idx].lower() == "base-fret":
        idx += 1
        if idx >= len(tokens) or not _FRET_NUM_RE.match(tokens[idx]):
            return f"base-fret inválido en define '{chord}'"
        base_fret = int(tokens[idx])
        if not (0 <= base_fret <= 24):
            return f"base-fret fuera de rango (0..24) en define '{chord}': {base_fret}"
        idx += 1
    if idx >= len(tokens) or tokens[idx].lower() != "frets":
        return f"falta la cláusula 'frets' en define '{chord}'"
    idx += 1
    frets: list[str] = []
    while idx < len(tokens) and tokens[idx].lower() != "fingers":
        token = tokens[idx]
        if token in {"x", "X", "-", "N", "-1"} or (_FRET_NUM_RE.match(token) and 0 <= int(token) <= 24):
            frets.append(token)
        else:
            return f"valor de traste inválido en define '{chord}': '{token}'"
        idx += 1
    if not (4 <= len(frets) <= 6):
        return f"'frets' debe tener entre 4 y 6 valores en define '{chord}', tiene {len(frets)}"
    if idx < len(tokens):
        # Current token is "fingers"
        idx += 1
        fingers = tokens[idx:]
        if len(fingers) != len(frets):
            return (
                f"'fingers' debe tener {len(frets)} valores (igual que 'frets') "
                f"en define '{chord}', tiene {len(fingers)}"
            )
        for token in fingers:
            if not _FINGER_RE.match(token):
                return f"valor de dedo inválido en define '{chord}': '{token}'"
    return None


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


def _has_ordered_lyrics(version: Version, language: str) -> bool:
    for entry in version.order:
        section = version.sections.get(entry.section)
        if section is None:
            continue
        lines = section.lyrics.get(language)
        if lines and any(line.text.strip() for line in lines):
            return True
    return False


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
    for index, define_spec in enumerate(version.defines):
        err = _validate_define_spec(define_spec)
        if err is not None:
            issues.append(_error("invalid-define", err, f"{where}.defines[{index}]"))
    for variant_id, variant in version.variants.items():
        for index, define_spec in enumerate(variant.defines):
            err = _validate_define_spec(define_spec)
            if err is not None:
                issues.append(_error("invalid-define", err, f"{where}.variants.{variant_id}.defines[{index}]"))

    if source_ids is not None:
        for source_id in version.sources:
            if source_id not in source_ids:
                issues.append(_error("unknown-source", f"fuente inexistente: '{source_id}'", where))

    if not version.instrumental:
        for language in sorted(version.lyric_tracks):
            if not _has_ordered_lyrics(version, language):
                msg = (
                    f"la versión no tiene letra para la pista '{language}'; "
                    "añadí la letra o marcá 'instrumental: true' si es solo instrumental"
                )
                if version.alignment == "strict":
                    issues.append(_error("missing-vocal-lyrics", msg, where))
                else:
                    issues.append(_warning("missing-vocal-lyrics", msg, where))
    return issues


def campfire_readiness(song: Song, issues: list[Issue]) -> tuple[bool, list[str]]:
    """Return whether a song is ready for Campfire export and any blocking reasons.

    Returns ``(True, [])`` only when the song has at least one version, zero
    errors and zero warnings, ``alignment == "strict"`` and no open ``review``
    items on every version, and lyric lines in at least one ordered section on
    every non-instrumental version.
    """

    reasons: list[str] = []
    if not song.versions:
        reasons.append("sin versiones")

    errors = sum(1 for issue in issues if issue.severity == "error")
    warnings = sum(1 for issue in issues if issue.severity == "warning")
    if errors:
        reasons.append(f"{errors} error(es)")
    if warnings:
        reasons.append(f"{warnings} advertencia(s)")

    has_advisory = False
    has_review = False
    has_missing_lyrics = False
    for version in song.versions:
        if version.alignment != "strict":
            has_advisory = True
        if version.review:
            has_review = True
        if not version.instrumental:
            if not version.lyric_tracks:
                has_missing_lyrics = True
            else:
                for language in sorted(version.lyric_tracks):
                    if not _has_ordered_lyrics(version, language):
                        has_missing_lyrics = True
                        break

    if has_advisory:
        reasons.append("alignment en advisory")
    if has_review:
        reasons.append("items pendientes en review")
    if has_missing_lyrics:
        reasons.append("sin letra vocal")

    return (not reasons, reasons)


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
            if name == "define":
                err = _validate_define_spec(match.group(2) or "")
                if err is not None:
                    issues.append(_error("invalid-define", err, where))
                continue
            if name == "meta":
                value = (match.group(2) or "").strip()
                if not value:
                    issues.append(_error("invalid-meta", "directiva 'meta' vacía", where))
                elif value.lower() == "link" or value.lower().startswith("link "):
                    parts = value.split(None, 2)
                    if len(parts) < 2 or not is_http_url(parts[1]):
                        issues.append(
                            _error(
                                "invalid-meta",
                                f"directiva 'meta link' debe incluir una URL http:// o https://: '{value}'",
                                where,
                            )
                        )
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
