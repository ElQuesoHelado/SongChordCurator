"""Common data contract for every ingestion adapter.

Adapters turn heterogeneous song sources (plain text, Markdown, ChordPro, PDF,
web pages, YouTube videos, audio) into the same extracted document shape. The
pipeline can therefore preserve provenance, reconcile several sources and write
a canonical YAML draft without knowing anything about a particular song or file
format.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..sheet import ChordPlacement

Severity = Literal["error", "warning"]


class IngestError(RuntimeError):
    """Raised when an input cannot be ingested safely."""


@dataclass(frozen=True)
class IngestIssue:
    severity: Severity
    code: str
    message: str
    where: str = ""

    def __str__(self) -> str:
        location = f"{self.where}: " if self.where else ""
        return f"[{self.severity}] {location}{self.message} ({self.code})"


@dataclass(frozen=True)
class LineDraft:
    text: str
    chords: tuple[ChordPlacement, ...] = ()
    timestamp: float | None = None
    source_line: int | None = None


@dataclass(frozen=True)
class SectionDraft:
    label: str
    kind: str = "verse"
    lines: tuple[LineDraft, ...] = ()
    repeat: int = 1
    instrumental: bool = False
    tab: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedDocument:
    title: str | None = None
    artist: str | None = None
    composer: str | None = None
    key: str | None = None
    time: str | None = None
    tempo: str | None = None
    capo: int | None = None
    sections: tuple[SectionDraft, ...] = ()
    notes: tuple[str, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def lines(self) -> list[LineDraft]:
        return [line for section in self.sections for line in section.lines]

    @property
    def has_chords(self) -> bool:
        return any(line.chords for line in self.lines)

    @property
    def has_lyrics(self) -> bool:
        return any(line.text.strip() for section in self.sections if not section.instrumental for line in section.lines)

    @property
    def has_tabs(self) -> bool:
        return any(section.tab for section in self.sections)


@dataclass(frozen=True)
class SourceMeta:
    id: str
    kind: str
    title: str
    roles: tuple[str, ...]
    path: str
    sha256: str | None = None
    url: str | None = None
    layout: str | None = None
    language: str | None = None
    notes: str | None = None
    retrieved_at: str | None = None


@dataclass(frozen=True)
class ExtractionResult:
    adapter: str
    document: ExtractedDocument
    issues: tuple[IngestIssue, ...] = ()
    layout: str | None = None
    title: str | None = None
    notes: tuple[str, ...] = ()
    extracted_text: str | None = None


@dataclass(frozen=True)
class SourceExtraction:
    source: SourceMeta
    adapter: str
    document: ExtractedDocument
    issues: tuple[IngestIssue, ...] = ()
    extracted_text: str | None = None

    @property
    def playable(self) -> bool:
        return self.document.has_lyrics and self.document.has_chords

    @property
    def warnings(self) -> list[IngestIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def errors(self) -> list[IngestIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]


@dataclass(frozen=True)
class IngestOptions:
    language: str = "es"
    layout: str | None = None
    video_ocr: bool = True
    ocr_interval: float = 2.0
    ocr_crop: str | None = None
    ocr_engine: str = "auto"
    youtube_timeout: int = 900
    asr_timeout: int = 1800
    asr_model: str = "small"


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def slugify(value: str, *, fallback: str = "cancion", max_length: int = 60) -> str:
    """Turn a title or filename into a stable lowercase ASCII-ish identifier."""

    normalized = unicodedata.normalize("NFKD", value)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    ascii_text = ascii_text.lower()
    ascii_text = re.sub(r"[^a-z0-9]+", "-", ascii_text)
    ascii_text = re.sub(r"-{2,}", "-", ascii_text).strip("-")
    if not ascii_text:
        ascii_text = fallback
    return ascii_text[:max_length].rstrip("-") or fallback


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def normalize_match_key(text: str) -> str:
    """Accent- and punctuation-insensitive key for cross-source line matching.

    Used only when aligning/comparing separate sources (reconcile/review/OCR
    consensus), never to alter canonical lyrics or weaken strict alignment.
    """

    decomposed = unicodedata.normalize("NFKD", text)
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^\w\s]", " ", no_marks.casefold())
    return " ".join(cleaned.split())


def chord_placement_to_dict(placement: ChordPlacement) -> dict[str, Any]:
    return {
        "chord": placement.chord,
        "before": placement.before,
        "offset": placement.offset,
        "token": placement.token,
        "column": placement.column,
        "x": round(placement.x, 4),
        "distance": round(placement.distance, 4),
    }


def chord_placement_from_dict(data: dict[str, Any]) -> ChordPlacement:
    return ChordPlacement(
        chord=str(data["chord"]),
        column=int(data.get("column", 0)),
        before=int(data["before"]),
        offset=int(data["offset"]),
        token=str(data.get("token", "")),
        x=float(data.get("x", 0.0)),
        distance=float(data.get("distance", 0.0)),
    )


def line_to_dict(line: LineDraft) -> dict[str, Any]:
    result: dict[str, Any] = {
        "text": line.text,
        "chords": [chord_placement_to_dict(chord) for chord in line.chords],
    }
    if line.timestamp is not None:
        result["timestamp"] = line.timestamp
    if line.source_line is not None:
        result["source_line"] = line.source_line
    return result


def line_from_dict(data: dict[str, Any]) -> LineDraft:
    return LineDraft(
        text=str(data.get("text", "")),
        chords=tuple(chord_placement_from_dict(chord) for chord in data.get("chords", [])),
        timestamp=data.get("timestamp"),
        source_line=data.get("source_line"),
    )


def section_to_dict(section: SectionDraft) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": section.label,
        "kind": section.kind,
        "lines": [line_to_dict(line) for line in section.lines],
    }
    if section.repeat != 1:
        result["repeat"] = section.repeat
    if section.instrumental:
        result["instrumental"] = True
    if section.tab:
        result["tab"] = list(section.tab)
    return result


def section_from_dict(data: dict[str, Any]) -> SectionDraft:
    return SectionDraft(
        label=str(data.get("label", "Sección")),
        kind=str(data.get("kind", "verse")),
        lines=tuple(line_from_dict(line) for line in data.get("lines", [])),
        repeat=int(data.get("repeat", 1)),
        instrumental=bool(data.get("instrumental", False)),
        tab=tuple(str(t) for t in data.get("tab", [])),
    )


def document_to_dict(document: ExtractedDocument) -> dict[str, Any]:
    result: dict[str, Any] = {
        "title": document.title,
        "artist": document.artist,
        "composer": document.composer,
        "key": document.key,
        "time": document.time,
        "tempo": document.tempo,
        "capo": document.capo,
        "sections": [section_to_dict(section) for section in document.sections],
        "notes": list(document.notes),
        "metadata": dict(document.metadata),
    }
    return result


def document_from_dict(data: dict[str, Any]) -> ExtractedDocument:
    return ExtractedDocument(
        title=data.get("title"),
        artist=data.get("artist"),
        composer=data.get("composer"),
        key=data.get("key"),
        time=data.get("time"),
        tempo=data.get("tempo"),
        capo=data.get("capo"),
        sections=tuple(section_from_dict(section) for section in data.get("sections", [])),
        notes=tuple(data.get("notes", [])),
        metadata=dict(data.get("metadata", {})),
    )


def issue_to_dict(issue: IngestIssue) -> dict[str, str]:
    return asdict(issue)


def issue_from_dict(data: dict[str, Any]) -> IngestIssue:
    return IngestIssue(
        severity=data.get("severity", "warning"),
        code=str(data.get("code", "ingest")),
        message=str(data.get("message", "")),
        where=str(data.get("where", "")),
    )


def source_to_dict(source: SourceMeta) -> dict[str, Any]:
    return asdict(source)
