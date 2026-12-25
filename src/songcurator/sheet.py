"""Layout-aware parser for chord-over-lyrics sheets.

It turns a plain text or Markdown chord sheet into draft blocks with token and
character anchors. Chords are matched to the lyric character underneath them
using the font metrics of the source document (``Layout``): a Google Doc in
Arial is proportional, so counting columns as if it were monospace places
chords in the wrong syllable.

It also recognizes section headings (``[Verse]``, ``[Chorus]``, ``Estrofa 1:``,
etc.), blank-line-separated chord/lyric pairs (common in pasted Markdown),
instrumental chord-only lines, ASCII tablature blocks, and Latin/Spanish chord
notation (``Do``, ``Re``, ``Mim``, ``Si7``, ...).

The result is a draft. When two chords land on the same position or a chord is
far from the lyric, the parser reports it instead of inventing a musical
decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .metrics import Layout, MONOSPACE, get_layout

# A deliberately permissive yet strict chord vocabulary: roots, common
# qualities, tensions, parenthesized alterations, slash chords, 6/9 and N.C.
# Used by both the sheet parser and the validator.
_PAREN_MOD = (
    r"\((?:"
    r"(?:b|#|♯|♭|\+|-)?(?:2|4|5|6|7|9|11|13)"
    r"|(?:maj|min|add|sus|dim|aug|no|omit)\d+"
    r"|maj7|alt"
    r")\)"
)
CHORD_RE = re.compile(
    r"^(?:N\.?C\.?|"
    r"[A-G](?:#|b|♯|♭)?"
    r"(?:maj|min|m|dim|aug|sus|add|M|°|ø|\+|Δ)?"
    r"(?:6/9|\d{1,2})?"
    r"(?:(?:sus|add|maj|min|dim|aug|alt|no|omit|b|#|♯|♭)\d*|\+)*"
    r"(?:" + _PAREN_MOD + r")*"
    r"(?:/[A-G](?:#|b|♯|♭)?)?"
    r")$"
)

_LATIN_ROOTS = {
    "do": "C",
    "re": "D",
    "mi": "E",
    "fa": "F",
    "sol": "G",
    "la": "A",
    "si": "B",
}
_LATIN_CHORD_RE = re.compile(
    r"^(Do|Re|Mi|Fa|Sol|La|Si)"
    r"(#|b|♯|♭)?"
    r"(maj|min|m|dim|aug|sus|add|M|°|ø|\+|Δ)?"
    r"(6/9|\d{1,2})?"
    r"((?:(?:sus|add|maj|min|dim|aug|alt|no|omit|b|#|♯|♭)\d*|\+)*)"
    r"(?:/(Do|Re|Mi|Fa|Sol|La|Si)(#|b|♯|♭)?)?$",
    re.IGNORECASE,
)
# Bare Spanish words that collide with Latin roots when appearing alone.
_AMBIGUOUS_LATIN_WORDS = {"do", "re", "mi", "fa", "la", "si"}

_TOKEN_RE = re.compile(r"\S+")
_PAREN_NOTE_RE = re.compile(r"^\s*\(.*\)\s*$")
_TRAILING_CHORD_NOTE_RE = re.compile(r"\s+\([^()]{1,48}\)\s*$")
_REPEAT_TOKEN_RE = re.compile(r"^(?:x\d+|\d+x|\(x\d+\)|\(\d+x\)|\(to\s+fade\)|to\s+fade)$", re.IGNORECASE)
_BAR_TOKENS = {"|", "||", "|:", ":|", "-", "–", "—", "/", "//", "%"}
_TAB_LINE_RE = re.compile(r"^\s*[eBGDAEabgd]?\s*\|[-0-9hHpPbBrR/\\~^xX*()|.\s]{4,}\|\s*$")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")

_SECTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:intro(?:ducci[oó]n)?)\b", re.IGNORECASE), "intro"),
    (re.compile(r"^(?:pre[\s-]*coro|pre[\s-]*estribillo|pre[\s-]*chorus)\b", re.IGNORECASE), "pre_chorus"),
    (re.compile(r"^(?:coro|estribillo|chorus|refrain)\b", re.IGNORECASE), "chorus"),
    (re.compile(r"^(?:estrofa|verso|verse)\b", re.IGNORECASE), "verse"),
    (re.compile(r"^(?:puente|bridge)\b", re.IGNORECASE), "bridge"),
    (re.compile(r"^(?:solo|punteo|requinto)\b", re.IGNORECASE), "solo"),
    (re.compile(r"^(?:instrumental|interludio|interlude)\b", re.IGNORECASE), "instrumental"),
    (re.compile(r"^(?:outro|final|coda|ending)\b", re.IGNORECASE), "outro"),
)
_BRACKET_HEADER_RE = re.compile(r"^\s*\[([^\[\]]{1,40})\]\s*$")
_COLON_HEADER_RE = re.compile(
    r"^\s*((?:intro(?:ducci[oó]n)?|pre[\s-]*(?:coro|estribillo|chorus)|"
    r"coro|estribillo|chorus|estrofa|verso|verse|puente|bridge|"
    r"solo|punteo|requinto|instrumental|interludio|interlude|outro|final|coda)"
    r"(?:\s+\d+|\s+[A-Z])?)\s*:?\s*$",
    re.IGNORECASE,
)

_TAB_SIZE = 8
# If the nearest character boundary is farther than this (in em units), the
# chord was probably typed away from the lyric; keep the anchor but warn.
_MAX_ANCHOR_DISTANCE = 0.75


def is_chord(token: str) -> bool:
    if not token:
        return False
    # Guard against bare "N" or "C" edge cases; CHORD_RE requires N.C. / NC or A-G.
    return bool(CHORD_RE.match(token))


def normalize_latin_chord(token: str) -> str | None:
    """Convert a Spanish/Latin chord name (e.g. ``Mim``, ``Si7``, ``Re/Fa#``) to international notation."""

    match = _LATIN_CHORD_RE.match(token)
    if not match:
        return None
    root = _LATIN_ROOTS[match.group(1).lower()]
    acc = (match.group(2) or "").replace("♯", "#").replace("♭", "b")
    qual = match.group(3) or ""
    ext = match.group(4) or ""
    mods = match.group(5) or ""
    bass = ""
    if match.group(6):
        bass_root = _LATIN_ROOTS[match.group(6).lower()]
        bass_acc = (match.group(7) or "").replace("♯", "#").replace("♭", "b")
        bass = f"/{bass_root}{bass_acc}"
    converted = f"{root}{acc}{qual}{ext}{mods}{bass}"
    return converted if is_chord(converted) else None


def is_tab_line(line: str) -> bool:
    return bool(_TAB_LINE_RE.match(line))


def parse_section_header(line: str) -> tuple[str, str] | None:
    """Return ``(label, kind)`` if ``line`` looks like a section header, else ``None``."""

    stripped = line.strip()
    if not stripped:
        return None
    bracket = _BRACKET_HEADER_RE.match(stripped)
    if bracket:
        inner = bracket.group(1).strip()
        if is_chord(inner):
            return None
        for pattern, kind in _SECTION_PATTERNS:
            if pattern.match(inner):
                return inner, kind
        return None
    md = _MD_HEADING_RE.match(stripped)
    if md:
        inner = md.group(1).strip()
        for pattern, kind in _SECTION_PATTERNS:
            if pattern.match(inner):
                return inner, kind
        return None
    colon = _COLON_HEADER_RE.match(stripped)
    if colon:
        inner = colon.group(1).strip()
        for pattern, kind in _SECTION_PATTERNS:
            if pattern.match(inner):
                return inner, kind
    return None


@dataclass(frozen=True)
class ChordPlacement:
    chord: str
    column: int
    before: int
    offset: int
    token: str
    x: float = 0.0  # x position in em units according to the sheet layout
    distance: float = 0.0  # distance from x to the chosen anchor boundary, in em


@dataclass(frozen=True)
class ParsedBlock:
    index: int
    chord_line_number: int
    lyric_line_number: int
    text: str
    tokens: list[str]
    chords: list[ChordPlacement]
    warnings: list[str] = field(default_factory=list)
    section_label: str | None = None
    section_kind: str | None = None


@dataclass(frozen=True)
class InstrumentalLine:
    line_number: int
    chords: list[str]
    repeat: int = 1
    note: str | None = None
    section_label: str | None = None
    section_kind: str | None = None


@dataclass(frozen=True)
class TabBlock:
    start_line: int
    lines: list[str]
    section_label: str | None = None


@dataclass(frozen=True)
class ParsedSheet:
    blocks: list[ParsedBlock]
    notes: list[str]
    layout: Layout = MONOSPACE
    instrumental_lines: list[InstrumentalLine] = field(default_factory=list)
    tabs: list[TabBlock] = field(default_factory=list)


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(0), match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]


def _strip_trailing_chord_note(line: str) -> str:
    """Strip a trailing parenthetical performance note (e.g. '  (rasgueo lento)') without shifting chord columns."""

    return _TRAILING_CHORD_NOTE_RE.sub("", line)


def _chord_tokens(line: str, *, allow_latin: bool = False) -> list[tuple[str, int]]:
    clean_line = _strip_trailing_chord_note(line)
    raw = [(match.group(0), match.start()) for match in _TOKEN_RE.finditer(clean_line)]
    result: list[tuple[str, int]] = []
    for token, pos in raw:
        if token in _BAR_TOKENS:
            continue
        if allow_latin and not is_chord(token):
            converted = normalize_latin_chord(token)
            if converted is not None:
                result.append((converted, pos))
                continue
        result.append((token, pos))
    return result


def _is_chord_line(line: str, *, allow_repeat_suffix: bool = False) -> bool:
    if not line.strip():
        return False
    clean_line = _strip_trailing_chord_note(line)
    raw_tokens = [match.group(0) for match in _TOKEN_RE.finditer(clean_line)]
    if not raw_tokens:
        return False

    # Strip trailing repeat/fade markers if requested (for instrumental lines).
    check_tokens = list(raw_tokens)
    if allow_repeat_suffix:
        while check_tokens and (
            _REPEAT_TOKEN_RE.match(check_tokens[-1])
            or check_tokens[-1].lower() in {"(to", "fade)"}
        ):
            check_tokens.pop()

    filtered = [token for token in check_tokens if token not in _BAR_TOKENS]
    if not filtered:
        return False
    if all(is_chord(token) for token in filtered):
        return True

    # Latin/Spanish chord line: require every token to be either a standard or
    # Latin chord, and avoid false positives on Spanish lyrics like "La" or "Mi".
    latin_matches = [normalize_latin_chord(token) for token in filtered]
    if all(is_chord(token) or converted is not None for token, converted in zip(filtered, latin_matches)):
        has_latin = any(converted is not None and not is_chord(token) for token, converted in zip(filtered, latin_matches))
        if has_latin:
            # At least 2 chords OR a single unambiguous Latin chord (e.g. Mim, Sol, Si7).
            if len(filtered) >= 2:
                # Reject lines made solely of common Spanish articles/prepositions like "mi la"
                if all(token.lower() in _AMBIGUOUS_LATIN_WORDS for token in filtered):
                    return False
                return True
            return filtered[0].lower() not in _AMBIGUOUS_LATIN_WORDS
    return False


def _extract_repeat_count(line: str) -> tuple[int, str | None]:
    repeat = 1
    note = None
    match = re.search(r"\b(?:x(\d+)|(\d+)x)\b", line, re.IGNORECASE)
    if match:
        repeat = int(match.group(1) or match.group(2))
    fade = re.search(r"\(([^)]*fade[^)]*)\)", line, re.IGNORECASE)
    if fade:
        note = fade.group(1).strip()
    return max(repeat, 1), note


def _is_lyric_candidate(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _is_chord_line(line) or _PAREN_NOTE_RE.match(line):
        return False
    if parse_section_header(line) is not None or _MD_HEADING_RE.match(line):
        return False
    if is_tab_line(line):
        return False
    return True


def _anchor_for_x(
    x: float,
    tokens: list[tuple[str, int, int]],
    positions: list[float],
) -> tuple[int, int, float]:
    """Map a chord's x position to (token index, character offset in token).

    A ChordPro bracket sits before the character it is written before, so every
    character boundary inside a word (and both edges of a word) is a candidate
    anchor. The chosen anchor is the boundary closest to where the chord starts
    in the source sheet. This preserves mid-word placements such as
    ``ren[B7]cor`` and snaps chords typed in a gap to the nearest word edge.
    """

    best_distance = float("inf")
    best_index = 0
    best_offset = 0
    for index, (token, start, end) in enumerate(tokens):
        for offset in range(len(token) + 1):
            boundary = positions[end] if offset == len(token) else positions[start + offset]
            distance = abs(x - boundary)
            if distance < best_distance - 1e-12:
                best_distance = distance
                best_index = index
                best_offset = offset
    return best_index, best_offset, best_distance


def parse_sheet(text: str, font: str | Layout | None = None) -> ParsedSheet:
    """Parse a chord-over-lyrics text sheet into draft blocks.

    ``font`` names the layout used to type the sheet (``"Arial"``, or any alias
    accepted by :func:`songcurator.metrics.get_layout`). Defaults to monospace.
    """

    layout = font if isinstance(font, Layout) else get_layout(font)
    lines = text.splitlines()
    blocks: list[ParsedBlock] = []
    instrumental_lines: list[InstrumentalLine] = []
    tabs: list[TabBlock] = []
    notes: list[str] = []
    current_section_label: str | None = None
    current_section_kind: str | None = None
    index = 0

    while index < len(lines):
        raw_line = lines[index]
        line = raw_line.expandtabs(_TAB_SIZE)
        stripped = line.strip()
        if not stripped:
            index += 1
            continue

        # ASCII tablature block (2+ consecutive tab lines).
        if is_tab_line(line):
            tab_start = index + 1
            tab_buf: list[str] = []
            while index < len(lines) and is_tab_line(lines[index].expandtabs(_TAB_SIZE)):
                tab_buf.append(lines[index].rstrip())
                index += 1
            if len(tab_buf) >= 2:
                tabs.append(TabBlock(start_line=tab_start, lines=tab_buf, section_label=current_section_label))
            continue

        header = parse_section_header(line)
        if header is not None:
            current_section_label, current_section_kind = header
            index += 1
            continue

        if _MD_HEADING_RE.match(line):
            index += 1
            continue

        if _is_chord_line(line):
            next_index = index + 1
            # Support single blank line between chord line and lyric line (common in Markdown).
            if (
                next_index < len(lines)
                and not lines[next_index].strip()
                and next_index + 1 < len(lines)
                and _is_lyric_candidate(lines[next_index + 1].expandtabs(_TAB_SIZE))
            ):
                next_index = index + 2

            if next_index >= len(lines) or not _is_lyric_candidate(lines[next_index].expandtabs(_TAB_SIZE)):
                # Instrumental / chord-only line!
                chords_only = [chord for chord, _ in _chord_tokens(line, allow_latin=True) if is_chord(chord)]
                if chords_only:
                    instrumental_lines.append(
                        InstrumentalLine(
                            line_number=index + 1,
                            chords=chords_only,
                            section_label=current_section_label,
                            section_kind=current_section_kind,
                        )
                    )
                index += 1
                continue

            raw_chord_line = raw_line
            raw_lyric_line = lines[next_index]
            lyric = raw_lyric_line.expandtabs(_TAB_SIZE)
            tokens = _tokens(lyric)
            if not tokens:
                index = next_index + 1
                continue

            positions = layout.positions(lyric)
            placements: list[ChordPlacement] = []
            warnings: list[str] = []
            if "\t" in raw_chord_line or "\t" in raw_lyric_line:
                warnings.append(
                    "la fuente usa tabuladores; se expandieron a 8 columnas y el anclaje puede ser impreciso."
                )
            missing = layout.unsupported_characters(lyric)
            if missing:
                shown = "".join(sorted(missing))
                warnings.append(
                    f"la letra tiene caracteres sin métrica para {layout.name} ('{shown}'); "
                    "el anclaje puede ser impreciso."
                )
            used: dict[tuple[int, int], str] = {}
            for chord, column in _chord_tokens(line, allow_latin=True):
                x = layout.prefix_width(line[:column])
                before, offset, distance = _anchor_for_x(x, tokens, positions)
                if distance > _MAX_ANCHOR_DISTANCE:
                    warnings.append(
                        f"'{chord}' queda a {distance:.2f}em del carácter más cercano; "
                        "revisar si la cifra está alineada."
                    )
                position = (before, offset)
                if position in used:
                    prior = used[position]
                    warnings.append(
                        f"'{chord}' compite por la misma posición que '{prior}' "
                        "(antes de "
                        f"'{tokens[before][0]}'); hay que resolver el anclaje manualmente."
                    )
                used.setdefault(position, chord)
                placements.append(
                    ChordPlacement(
                        chord=chord,
                        column=column,
                        before=before,
                        offset=offset,
                        token=tokens[before][0],
                        x=x,
                        distance=distance,
                    )
                )

            blocks.append(
                ParsedBlock(
                    index=len(blocks),
                    chord_line_number=index + 1,
                    lyric_line_number=next_index + 1,
                    text=lyric.rstrip(),
                    tokens=[token for token, _, _ in tokens],
                    chords=placements,
                    warnings=warnings,
                    section_label=current_section_label,
                    section_kind=current_section_kind,
                )
            )
            index = next_index + 1
            continue

        # Instrumental chord line with repeat marker (e.g. "G6 Em Am7 X2" or "A#maj7 Em Am7 (To Fade)").
        if _is_chord_line(line, allow_repeat_suffix=True):
            repeat, note = _extract_repeat_count(line)
            chords_only = [chord for chord, _ in _chord_tokens(line, allow_latin=True) if is_chord(chord)]
            if chords_only:
                instrumental_lines.append(
                    InstrumentalLine(
                        line_number=index + 1,
                        chords=chords_only,
                        repeat=repeat,
                        note=note,
                        section_label=current_section_label,
                        section_kind=current_section_kind,
                    )
                )
            index += 1
            continue

        if _PAREN_NOTE_RE.match(line):
            notes.append(stripped)
        index += 1

    return ParsedSheet(
        blocks=blocks,
        notes=notes,
        layout=layout,
        instrumental_lines=instrumental_lines,
        tabs=tabs,
    )
