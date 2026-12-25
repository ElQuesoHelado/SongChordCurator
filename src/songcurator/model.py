"""Canonical data model for curated songs.

The model is intentionally small: a song points to sources and versions; a
version holds a harmonic grid (sections with chord events) and one or more
aligned lyric tracks. Text placement is stored on lyric anchors, while the
chords themselves belong to the section, so a second language can reuse the
same harmony without duplicating the chart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ModelError(ValueError):
    """Raised when a canonical file cannot be loaded or has an invalid shape."""


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ModelError(f"{where}: se esperaba un objeto YAML")
    return value


def _list(value: Any, where: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ModelError(f"{where}: se esperaba una lista")
    return value


def _text(value: Any, where: str, *, allow_empty: bool = False) -> str:
    if value is None and allow_empty:
        return ""
    if not isinstance(value, str) or (not value.strip() and not allow_empty):
        raise ModelError(f"{where}: se esperaba texto no vacío")
    return value


def _optional_text(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ModelError(f"{where}: se esperaba texto")
    return value


def _int(value: Any, where: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ModelError(f"{where}: se esperaba un entero >= {minimum}")
    return value


@dataclass(frozen=True)
class Source:
    id: str
    kind: str
    title: str
    roles: list[str]
    path: str | None = None
    url: str | None = None
    notes: str | None = None
    layout: str | None = None
    language: str | None = None
    sha256: str | None = None
    retrieved_at: str | None = None

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Source":
        data = _mapping(raw, where)
        layout_raw = data.get("layout")
        if layout_raw is None:
            layout = None
        elif isinstance(layout_raw, str):
            layout = _text(layout_raw, f"{where}.layout")
        else:
            layout_data = _mapping(layout_raw, f"{where}.layout")
            layout = _text(layout_data.get("font"), f"{where}.layout.font")
        language = data.get("language")
        if language is not None:
            language = _text(language, f"{where}.language")
        return cls(
            id=_text(data.get("id"), f"{where}.id"),
            kind=_text(data.get("kind"), f"{where}.kind"),
            title=_text(data.get("title"), f"{where}.title"),
            roles=[_text(role, f"{where}.roles") for role in _list(data.get("roles"), f"{where}.roles")],
            path=_optional_text(data.get("path"), f"{where}.path"),
            url=_optional_text(data.get("url"), f"{where}.url"),
            notes=_optional_text(data.get("notes"), f"{where}.notes"),
            layout=layout,
            language=language,
            sha256=_optional_text(data.get("sha256"), f"{where}.sha256"),
            retrieved_at=_optional_text(data.get("retrieved_at"), f"{where}.retrieved_at"),
        )


@dataclass(frozen=True)
class Anchor:
    event: str
    before: int
    offset: int = 0

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Anchor":
        data = _mapping(raw, where)
        before = _int(data.get("before"), f"{where}.before", minimum=0)
        offset = _int(data.get("offset", 0), f"{where}.offset", minimum=0)
        return cls(
            event=_text(data.get("event"), f"{where}.event"),
            before=before,
            offset=offset,
        )


@dataclass(frozen=True)
class LyricLine:
    text: str
    anchors: list[Anchor] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "LyricLine":
        data = _mapping(raw, where)
        return cls(
            text=_text(data.get("text"), f"{where}.text"),
            anchors=[
                Anchor.from_dict(anchor, f"{where}.anchors[{index}]")
                for index, anchor in enumerate(_list(data.get("anchors"), f"{where}.anchors"))
            ],
        )


@dataclass(frozen=True)
class ChordEvent:
    id: str
    chords: dict[str, str]
    note: str | None = None

    @classmethod
    def from_dict(cls, raw: Any, where: str, variant_ids: set[str]) -> "ChordEvent":
        data = _mapping(raw, where)
        event_id = _text(data.get("id"), f"{where}.id")
        chords_raw = _mapping(data.get("chords"), f"{where}.chords")
        unknown = sorted(set(chords_raw) - variant_ids)
        if unknown:
            raise ModelError(f"{where}.chords: variante(s) desconocida(s): {', '.join(unknown)}")
        chords = {
            variant: _text(chords_raw.get(variant), f"{where}.chords.{variant}")
            for variant in sorted(variant_ids)
        }
        return cls(id=event_id, chords=chords, note=_optional_text(data.get("note"), f"{where}.note"))


@dataclass(frozen=True)
class Section:
    id: str
    label: str
    kind: str
    chords: list[ChordEvent]
    lyrics: dict[str, list[LyricLine]]
    tab: list[str] = field(default_factory=list)

    @property
    def is_instrumental(self) -> bool:
        return not self.lyrics and not self.tab and bool(self.chords)

    @classmethod
    def from_dict(cls, section_id: str, raw: Any, where: str, variant_ids: set[str]) -> "Section":
        data = _mapping(raw, where)
        lyrics_raw = _mapping(data.get("lyrics") or {}, f"{where}.lyrics")
        lyrics = {
            str(language): [
                LyricLine.from_dict(line, f"{where}.lyrics.{language}[{index}]")
                for index, line in enumerate(_list(lines, f"{where}.lyrics.{language}"))
            ]
            for language, lines in lyrics_raw.items()
        }
        tab_lines = [
            _text(tab_line, f"{where}.tab[{index}]", allow_empty=True)
            for index, tab_line in enumerate(_list(data.get("tab"), f"{where}.tab"))
        ]
        return cls(
            id=_text(section_id, f"{where}.id"),
            label=_text(data.get("label"), f"{where}.label"),
            kind=_text(data.get("kind"), f"{where}.kind"),
            chords=[
                ChordEvent.from_dict(chord, f"{where}.chords[{index}]", variant_ids)
                for index, chord in enumerate(_list(data.get("chords"), f"{where}.chords"))
            ],
            lyrics=lyrics,
            tab=tab_lines,
        )


@dataclass(frozen=True)
class OrderEntry:
    section: str
    repeat: int = 1

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "OrderEntry":
        data = _mapping(raw, where)
        repeat = _int(data.get("repeat", 1), f"{where}.repeat", minimum=1)
        return cls(section=_text(data.get("section"), f"{where}.section"), repeat=repeat)


@dataclass(frozen=True)
class LyricTrack:
    language: str
    label: str

    @classmethod
    def from_dict(cls, language: str, raw: Any, where: str) -> "LyricTrack":
        data = _mapping(raw, where)
        return cls(language=_text(language, f"{where}.language"), label=_text(data.get("label"), f"{where}.label"))


@dataclass(frozen=True)
class Variant:
    id: str
    label: str
    description: str | None = None
    defines: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, variant_id: str, raw: Any, where: str) -> "Variant":
        data = _mapping(raw, where)
        return cls(
            id=_text(variant_id, f"{where}.id"),
            label=_text(data.get("label"), f"{where}.label"),
            description=_optional_text(data.get("description"), f"{where}.description"),
            defines=[
                _text(item, f"{where}.defines[{index}]")
                for index, item in enumerate(_list(data.get("defines"), f"{where}.defines"))
            ],
        )


@dataclass(frozen=True)
class Version:
    song_id: str
    id: str
    label: str
    key: str | None
    time: str | None
    capo: int | None
    default_variant: str
    variants: dict[str, Variant]
    lyric_tracks: dict[str, LyricTrack]
    sections: dict[str, Section]
    order: list[OrderEntry]
    sources: list[str]
    notes: list[str]
    review: list[str]
    alignment: str = "strict"
    tempo: str | None = None
    instrumental: bool = False
    defines: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Version":
        data = _mapping(raw, where)
        variants_raw = _mapping(data.get("variants"), f"{where}.variants")
        variants = {
            _text(variant_id, f"{where}.variants"): Variant.from_dict(variant_id, value, f"{where}.variants.{variant_id}")
            for variant_id, value in variants_raw.items()
        }
        variant_ids = set(variants)
        default_variant = _text(data.get("default_variant"), f"{where}.default_variant")
        if default_variant not in variants:
            raise ModelError(f"{where}.default_variant: '{default_variant}' no existe en variants")

        tracks_raw = _mapping(data.get("lyric_tracks"), f"{where}.lyric_tracks")
        lyric_tracks = {
            language: LyricTrack.from_dict(language, value, f"{where}.lyric_tracks.{language}")
            for language, value in tracks_raw.items()
        }

        sections_raw = _mapping(data.get("sections"), f"{where}.sections")
        sections = {
            _text(section_id, f"{where}.sections"): Section.from_dict(
                section_id, value, f"{where}.sections.{section_id}", variant_ids
            )
            for section_id, value in sections_raw.items()
        }

        capo_raw = data.get("capo")
        capo = None if capo_raw is None else _int(capo_raw, f"{where}.capo", minimum=0)
        tempo_raw = data.get("tempo")
        if tempo_raw is not None and not isinstance(tempo_raw, bool) and isinstance(tempo_raw, int):
            tempo = str(tempo_raw)
        else:
            tempo = _optional_text(tempo_raw, f"{where}.tempo")
        if "instrumental" in data:
            instrumental_raw = data["instrumental"]
            if not isinstance(instrumental_raw, bool):
                raise ModelError(f"{where}.instrumental: se esperaba un booleano (true/false)")
            instrumental = instrumental_raw
        else:
            instrumental = False

        return cls(
            song_id=_text(data.get("song_id"), f"{where}.song_id"),
            id=_text(data.get("id"), f"{where}.id"),
            label=_text(data.get("label"), f"{where}.label"),
            key=_optional_text(data.get("key"), f"{where}.key"),
            time=_optional_text(data.get("time"), f"{where}.time"),
            capo=capo,
            default_variant=default_variant,
            variants=variants,
            lyric_tracks=lyric_tracks,
            sections=sections,
            order=[
                OrderEntry.from_dict(entry, f"{where}.order[{index}]")
                for index, entry in enumerate(_list(data.get("order"), f"{where}.order"))
            ],
            sources=[_text(source, f"{where}.sources") for source in _list(data.get("sources"), f"{where}.sources")],
            notes=[_text(note, f"{where}.notes") for note in _list(data.get("notes"), f"{where}.notes")],
            review=[_text(item, f"{where}.review") for item in _list(data.get("review"), f"{where}.review")],
            alignment=_text(data.get("alignment", "strict"), f"{where}.alignment"),
            tempo=tempo,
            instrumental=instrumental,
            defines=[
                _text(item, f"{where}.defines[{index}]")
                for index, item in enumerate(_list(data.get("defines"), f"{where}.defines"))
            ],
        )


@dataclass(frozen=True)
class VersionRef:
    id: str
    file: str

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "VersionRef":
        data = _mapping(raw, where)
        return cls(id=_text(data.get("id"), f"{where}.id"), file=_text(data.get("file"), f"{where}.file"))


@dataclass(frozen=True)
class Song:
    schema: int
    id: str
    title: str
    composer: str | None
    year: int | None
    rhythm: str | None
    tags: list[str]
    notes: list[str]
    sources: list[Source]
    versions: list[Version]
    artist: str | None = None

    @property
    def sources_by_id(self) -> dict[str, Source]:
        return {source.id: source for source in self.sources}


def load_yaml(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise ModelError(f"No existe el archivo: {path}") from exc
    except yaml.YAMLError as exc:
        raise ModelError(f"YAML inválido en {path}: {exc}") from exc


def load_song(song_dir: Path) -> Song:
    """Load ``song.yaml`` and every version file it references."""

    song_dir = Path(song_dir)
    song_path = song_dir / "song.yaml"
    data = _mapping(load_yaml(song_path), "song.yaml")
    version_refs = [
        VersionRef.from_dict(ref, f"song.yaml.versions[{index}]")
        for index, ref in enumerate(_list(data.get("versions"), "song.yaml.versions"))
    ]
    versions: list[Version] = []
    for ref in version_refs:
        version_data = load_yaml(song_dir / ref.file)
        version = Version.from_dict(version_data, ref.file)
        if version.id != ref.id:
            raise ModelError(f"{ref.file}: el id '{version.id}' no coincide con versions[{ref.id}]")
        versions.append(version)

    year_raw = data.get("year")
    year = None if year_raw is None else _int(year_raw, "song.yaml.year", minimum=0)
    schema_raw = data.get("schema")
    if isinstance(schema_raw, bool) or schema_raw != 1:
        raise ModelError(f"song.yaml.schema: versión no soportada: {schema_raw!r}")

    song = Song(
        schema=schema_raw,
        id=_text(data.get("id"), "song.yaml.id"),
        title=_text(data.get("title"), "song.yaml.title"),
        composer=_optional_text(data.get("composer"), "song.yaml.composer"),
        year=year,
        rhythm=_optional_text(data.get("rhythm"), "song.yaml.rhythm"),
        tags=[_text(tag, "song.yaml.tags") for tag in _list(data.get("tags"), "song.yaml.tags")],
        notes=[_text(note, "song.yaml.notes") for note in _list(data.get("notes"), "song.yaml.notes")],
        sources=[
            Source.from_dict(source, f"song.yaml.sources[{index}]")
            for index, source in enumerate(_list(data.get("sources"), "song.yaml.sources"))
        ],
        versions=versions,
        artist=_optional_text(data.get("artist"), "song.yaml.artist"),
    )
    for version in versions:
        if version.song_id != song.id:
            raise ModelError(f"{version.id}: song_id '{version.song_id}' no coincide con '{song.id}'")
    return song
