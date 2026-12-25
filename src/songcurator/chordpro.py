"""ChordPro rendering for curated versions, variants and lyric tracks."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from .model import ChordEvent, LyricLine, ModelError, Song, Source, Version

_TOKEN_RE = re.compile(r"\S+")
_VIDEO_HOSTS = ("youtube.com", "youtu.be", "vimeo.com")
SECTION_DIRECTIVES = {
    "verse": ("start_of_verse", "end_of_verse"),
    "chorus": ("start_of_chorus", "end_of_chorus"),
    "bridge": ("start_of_bridge", "end_of_bridge"),
    "intro": ("start_of_intro", "end_of_intro"),
    "outro": ("start_of_outro", "end_of_outro"),
    "pre_chorus": ("start_of_pre_chorus", "end_of_pre_chorus"),
    "solo": ("start_of_solo", "end_of_solo"),
    "instrumental": ("start_of_instrumental", "end_of_instrumental"),
    "tab": ("start_of_tab", "end_of_tab"),
}
INSTRUMENTAL_SECTION_KINDS = {"intro", "outro", "solo", "instrumental"}
_CHORDS_PER_INSTRUMENTAL_LINE = 8


def export_filename(song_id: str, version_id: str, language: str, variant_id: str) -> str:
    return f"{song_id}--{version_id}--{language}--{variant_id}.cho"


def _render_line(line: LyricLine, events: dict[str, ChordEvent], variant_id: str) -> str:
    tokens = list(_TOKEN_RE.finditer(line.text))
    if not tokens:
        return line.text
    insertions: dict[int, list[str]] = {}
    for anchor in sorted(line.anchors, key=lambda item: (item.before, item.offset)):
        if anchor.before >= len(tokens):
            raise ModelError(f"anclaje fuera de rango en '{line.text}': before={anchor.before}")
        token = tokens[anchor.before]
        if anchor.offset > len(token.group(0)):
            raise ModelError(f"anclaje fuera de rango en '{line.text}': offset={anchor.offset}")
        event = events.get(anchor.event)
        if event is None:
            raise ModelError(f"evento inexistente: {anchor.event}")
        position = token.start() + anchor.offset
        insertions.setdefault(position, []).append(event.chords[variant_id])

    rendered: list[str] = []
    for position, character in enumerate(line.text):
        for chord in insertions.get(position, []):
            rendered.append(f"[{chord}]")
        rendered.append(character)
    # A chord anchored after the last character (offset == len(last token)).
    for chord in insertions.get(len(line.text), []):
        rendered.append(f"[{chord}]")
    return "".join(rendered)


def is_http_url(url: str) -> bool:
    """Return True if ``url`` is a syntactically valid http(s) URL."""

    parsed = urlparse(url.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _is_video_source(source: Source) -> bool:
    if not source.url or not is_http_url(source.url):
        return False
    if source.kind.lower().startswith("video"):
        return True
    host = (urlparse(source.url.strip()).hostname or "").lower()
    return any(host == domain or host.endswith(f".{domain}") for domain in _VIDEO_HOSTS)


def _collect_video_links(song: Song, version: Version) -> list[tuple[str, str]]:
    """Return deduplicated ``(url, cleaned_title)`` pairs prioritizing ``version.sources``."""

    by_id = song.sources_by_id
    ordered_sources: list[Source] = []
    for source_id in version.sources:
        source = by_id.get(source_id)
        if source is not None:
            ordered_sources.append(source)
    ordered_sources.extend(song.sources)

    seen_urls: set[str] = set()
    links: list[tuple[str, str]] = []
    for source in ordered_sources:
        if not source.url or not _is_video_source(source):
            continue
        url = source.url.strip()
        if url in seen_urls:
            continue
        seen_urls.add(url)
        # Campfire ChordProLinks.kt: strip braces and collapse whitespace/newlines.
        cleaned_title = " ".join(source.title.replace("{", "").replace("}", "").split())
        links.append((url, cleaned_title))
    return links


def _merge_defines(version_defines: list[str], variant_defines: list[str]) -> list[str]:
    """Merge version- and variant-level ``define`` specs, variant winning per chord."""

    merged: dict[str, str] = {}
    for raw in (*version_defines, *variant_defines):
        cleaned = " ".join(raw.split())
        if not cleaned:
            continue
        chord_name = cleaned.split(None, 1)[0]
        merged[chord_name] = cleaned
    return list(merged.values())


def _render_instrumental_chords(chords: list[ChordEvent], variant_id: str) -> list[str]:
    names = [f"[{event.chords[variant_id]}]" for event in chords]
    lines: list[str] = []
    for start in range(0, len(names), _CHORDS_PER_INSTRUMENTAL_LINE):
        lines.append(" ".join(names[start : start + _CHORDS_PER_INSTRUMENTAL_LINE]))
    return lines


def render_chordpro(song: Song, version: Version, variant_id: str, language: str) -> str:
    """Render one (version, variant, language) combination as ChordPro."""

    if variant_id not in version.variants:
        raise ModelError(f"variante inexistente '{variant_id}' en la versión '{version.id}'")
    if language not in version.lyric_tracks:
        raise ModelError(f"pista de letra inexistente '{language}' en la versión '{version.id}'")

    variant = version.variants[variant_id]
    # Campfire shows ``{subtitle}`` after the title in lists and on the song
    # screen, so two exports of the same song stay distinguishable there.
    subtitle_parts: list[str] = []
    if len(song.versions) > 1:
        subtitle_parts.append(version.label)
    subtitle_parts.append(variant.label)
    if len(version.lyric_tracks) > 1:
        subtitle_parts.append(version.lyric_tracks[language].label)
    subtitle = " · ".join(" ".join(part.split()) for part in subtitle_parts if part.strip())
    lines: list[str] = [
        f"{{title: {song.title}}}",
        f"{{subtitle: {subtitle}}}",
    ]
    if song.artist:
        lines.append(f"{{artist: {song.artist}}}")
    if song.composer:
        lines.append(f"{{composer: {song.composer}}}")
    if version.key:
        lines.append(f"{{key: {version.key}}}")
    if version.time:
        lines.append(f"{{time: {version.time}}}")
    if version.tempo:
        lines.append(f"{{tempo: {version.tempo}}}")
    if version.capo:
        lines.append(f"{{capo: {version.capo}}}")
    for url, title in _collect_video_links(song, version):
        if title:
            lines.append(f"{{meta: link {url} {title}}}")
        else:
            lines.append(f"{{meta: link {url}}}")
    for define_spec in _merge_defines(version.defines, variant.defines):
        lines.append(f"{{define: {define_spec}}}")
    comment = variant.label if not variant.description else f"{variant.label}: {variant.description}"
    comment = " ".join(comment.split())
    lines.append(f"{{comment: {comment}}}")
    lines.append("")
    lines.append(f"{{comment: Letra: {version.lyric_tracks[language].label}}}")

    for order_entry in version.order:
        section = version.sections[order_entry.section]
        if section.kind not in SECTION_DIRECTIVES:
            raise ModelError(
                f"tipo de sección no soportado '{section.kind}' en '{version.id}.{section.id}'"
            )
        start_name, end_name = SECTION_DIRECTIVES[section.kind]
        section_events = {event.id: event for event in section.chords}
        lyric_lines = section.lyrics.get(language, [])
        for _ in range(order_entry.repeat):
            lines.append("")
            lines.append(f"{{{start_name}: {section.label}}}")
            if section.kind == "tab" and section.tab:
                lines.extend(section.tab)
            elif section.is_instrumental:
                lines.extend(_render_instrumental_chords(section.chords, variant_id))
            else:
                for lyric_line in lyric_lines:
                    lines.append(_render_line(lyric_line, section_events, variant_id))
            lines.append(f"{{{end_name}}}")
    return "\n".join(lines) + "\n"


def strip_chords_and_directives(text: str) -> list[str]:
    """Return the sung lyric lines of a generated ChordPro file, without markup."""

    result: list[str] = []
    in_tab = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("{"):
            lower = stripped.lower()
            if lower.startswith("{start_of_tab"):
                in_tab = True
            elif lower.startswith("{end_of_tab"):
                in_tab = False
            continue
        if in_tab:
            continue
        plain = re.sub(r"\[[^\]]*\]", "", line).rstrip()
        if not plain.strip():
            # Chord-only instrumental line (e.g. "[G6] [Em] [Am7]").
            continue
        result.append(plain)
    return result


def expected_plain_lines(version: Version, language: str) -> list[str]:
    lines: list[str] = []
    for order_entry in version.order:
        section = version.sections[order_entry.section]
        if section.kind == "tab" or section.is_instrumental:
            continue
        for _ in range(order_entry.repeat):
            lines.extend(line.text.rstrip() for line in section.lyrics.get(language, []))
    return lines
