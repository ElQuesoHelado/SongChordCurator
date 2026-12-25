"""Format-agnostic ingestion orchestrator for Songcurator.

Accepts any combination of heterogeneous inputs (plain text, Markdown,
ChordPro, DOCX, PDF, HTML, Google Docs URL, generic Web URL, YouTube URL,
local video, local audio), stores every original immutably under
``songs/<id>/sources/`` with SHA-256 provenance, writes structured extracted
evidence under ``songs/<id>/extracted/<source-id>.json``, reconciles sources
into a canonical draft, and validates with ``check_song`` / ``build_song``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..builder import BuildResult, SongValidationError, build_song, check_song
from ..model import load_yaml
from ..validate import Issue
from .audio_in import ingest_audio_file
from .chordpro_in import ingest_chordpro_file
from .chords_text import ingest_text_file
from .contract import (
    ExtractionResult,
    IngestError,
    IngestOptions,
    SourceExtraction,
    SourceMeta,
    document_to_dict,
    issue_to_dict,
    sha256_file,
    slugify,
    source_to_dict,
    utc_now,
)
from .docx_in import ingest_docx_file
from .gp_in import ingest_gp_file
from .pdf_in import ingest_pdf_file
from .reconcile import ReconciledDraft, reconcile_extractions
from .tools import tool_path
from .video_in import download_and_ingest_youtube, ingest_local_video, is_youtube_url
from .web_in import download_and_ingest_url, extract_html_sheet, google_doc_id, is_url

_CHORDPRO_EXTS = {".cho", ".chopro", ".crd", ".chordpro"}
_MARKDOWN_EXTS = {".md", ".markdown"}
_TEXT_EXTS = {".txt", ".text", ".tab"}
_DOCX_EXTS = {".docx"}
_PDF_EXTS = {".pdf"}
_GP_EXTS = {".gp", ".gp7", ".gp8", ".gpif"}
_HTML_EXTS = {".html", ".htm"}
_VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus"}


@dataclass(frozen=True)
class IngestSummary:
    song_dir: Path
    song_id: str
    extractions: tuple[SourceExtraction, ...]
    draft: ReconciledDraft
    validation_issues: tuple[Issue, ...]
    build_result: BuildResult | None = None


def classify_input(raw_input: str) -> str:
    """Identify the adapter category for a local file path or URL."""

    if is_url(raw_input):
        if is_youtube_url(raw_input):
            return "youtube"
        if google_doc_id(raw_input) is not None:
            return "google-doc"
        return "web"

    path = Path(raw_input)
    suffix = path.suffix.lower()
    if suffix in _CHORDPRO_EXTS:
        return "chordpro"
    if suffix in _MARKDOWN_EXTS:
        return "markdown"
    if suffix in _TEXT_EXTS:
        return "text"
    if suffix in _DOCX_EXTS:
        return "docx"
    if suffix in _PDF_EXTS:
        return "pdf"
    if suffix in _GP_EXTS:
        return "guitar-pro"
    if suffix in _HTML_EXTS:
        return "html"
    if suffix in _VIDEO_EXTS:
        return "video"
    if suffix in _AUDIO_EXTS:
        return "audio"
    # Fallback: assume plain text if file exists and is readable UTF-8.
    return "text"


def _unique_source_id(base: str, used: set[str]) -> str:
    candidate = slugify(base, fallback="fuente", max_length=40)
    if candidate not in used:
        used.add(candidate)
        return candidate
    idx = 2
    while f"{candidate}-{idx}" in used:
        idx += 1
    unique = f"{candidate}-{idx}"
    used.add(unique)
    return unique


def _copy_immutable(src: Path, sources_dir: Path, source_id: str) -> Path:
    sources_dir.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower() or ".txt"
    target = sources_dir / f"{source_id}{ext}"
    if target.exists():
        idx = 2
        while (sources_dir / f"{source_id}-{idx}{ext}").exists():
            idx += 1
        target = sources_dir / f"{source_id}-{idx}{ext}"
    shutil.copy2(src, target)
    return target


def _roles_for_extraction(kind: str, result: ExtractionResult) -> tuple[str, ...]:
    roles: list[str] = []
    if result.document.has_lyrics:
        roles.append("lyrics")
    if result.document.has_chords:
        roles.append("chords")
    if result.document.has_tabs:
        roles.append("tablature")
    if result.document.sections:
        roles.append("structure")
    if any(
        getattr(result.document, field) is not None
        for field in ("title", "artist", "composer", "key", "time", "capo")
    ):
        roles.append("metadata")
    if kind in {"video", "video-youtube"}:
        roles.append("video-overlay")
    elif kind == "audio":
        roles.append("audio-reference")
    if not roles:
        roles.append("reference")
    return tuple(dict.fromkeys(roles))


def _ingest_single(
    raw_input: str,
    sources_dir: Path,
    used_ids: set[str],
    options: IngestOptions,
) -> SourceExtraction:
    category = classify_input(raw_input)
    retrieved_at = utc_now()
    url: str | None = raw_input if is_url(raw_input) else None

    if category == "youtube":
        source_id = _unique_source_id("youtube", used_ids)
        saved_path, kind, result = download_and_ingest_youtube(
            raw_input,
            sources_dir,
            source_id=source_id,
            video_ocr=options.video_ocr,
            ocr_interval=options.ocr_interval,
            ocr_crop=options.ocr_crop,
            ocr_engine=options.ocr_engine,
            language=options.language,
            timeout=options.youtube_timeout,
            asr_timeout=options.asr_timeout,
            asr_model=options.asr_model,
        )
    elif category in {"google-doc", "web"}:
        source_id = _unique_source_id("gdoc" if category == "google-doc" else "web", used_ids)
        saved_path, kind, result = download_and_ingest_url(
            raw_input,
            sources_dir,
            source_id=source_id,
            layout=options.layout,
        )
    else:
        src_path = Path(raw_input).expanduser().resolve()
        if not src_path.is_file():
            raise IngestError(f"no existe el archivo de entrada: '{raw_input}'")
        source_id = _unique_source_id(src_path.stem, used_ids)
        saved_path = _copy_immutable(src_path, sources_dir, source_id)
        if category == "chordpro":
            kind = "chordpro"
            result = ingest_chordpro_file(saved_path)
        elif category == "markdown":
            kind = "markdown"
            result = ingest_text_file(saved_path, is_markdown=True, layout=options.layout)
        elif category == "docx":
            kind = "docx"
            result = ingest_docx_file(saved_path, layout=options.layout)
        elif category == "pdf":
            kind = "pdf"
            result = ingest_pdf_file(saved_path, layout=options.layout, language=options.language)
        elif category == "guitar-pro":
            kind = "guitar-pro"
            result = ingest_gp_file(saved_path)
        elif category == "html":
            kind = "web"
            raw_html = saved_path.read_text(encoding="utf-8", errors="replace")
            result = extract_html_sheet(raw_html, layout=options.layout, where=saved_path.name)
        elif category == "video":
            kind = "video"
            result = ingest_local_video(
                saved_path,
                video_ocr=options.video_ocr,
                ocr_interval=options.ocr_interval,
                ocr_crop=options.ocr_crop,
                ocr_engine=options.ocr_engine,
                language=options.language,
                asr_timeout=options.asr_timeout,
                asr_model=options.asr_model,
            )
        elif category == "audio":
            kind = "audio"
            result = ingest_audio_file(
                saved_path,
                language=options.language,
                asr_timeout=options.asr_timeout,
                asr_model=options.asr_model,
            )
        else:
            kind = "text"
            result = ingest_text_file(saved_path, is_markdown=False, layout=options.layout)

    digest = sha256_file(saved_path)
    roles = _roles_for_extraction(kind, result)
    rel_path = f"sources/{saved_path.name}"
    lang_decl = options.language if result.document.has_lyrics else None
    source_meta = SourceMeta(
        id=source_id,
        kind=kind,
        title=result.title or saved_path.stem,
        roles=roles,
        path=rel_path,
        sha256=digest,
        url=url,
        layout=result.layout,
        language=lang_decl,
        notes="; ".join(result.notes[:3]) if result.notes else None,
        retrieved_at=retrieved_at,
    )
    return SourceExtraction(
        source=source_meta,
        adapter=result.adapter,
        document=result.document,
        issues=result.issues,
        extracted_text=result.extracted_text,
    )


def _write_extracted_evidence(song_dir: Path, extraction: SourceExtraction) -> Path:
    extracted_dir = song_dir / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "source": source_to_dict(extraction.source),
        "adapter": extraction.adapter,
        "document": document_to_dict(extraction.document),
        "issues": [issue_to_dict(issue) for issue in extraction.issues],
    }
    if extraction.extracted_text and extraction.adapter in {"audio", "video-spoken", "youtube-spoken", "youtube-video", "video-overlay"}:
        payload["transcript"] = extraction.extracted_text
        (extracted_dir / f"{extraction.source.id}.transcript.txt").write_text(
            extraction.extracted_text + "\n", encoding="utf-8"
        )
    out = extracted_dir / f"{extraction.source.id}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _dump_yaml(data: dict[str, Any]) -> str:
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100)


def ingest_song(
    inputs: list[str],
    out_root: Path,
    *,
    song_id: str | None = None,
    title: str | None = None,
    artist: str | None = None,
    composer: str | None = None,
    version_id: str = "principal",
    options: IngestOptions | None = None,
    build: bool = False,
    force: bool = False,
) -> IngestSummary:
    """Ingest 1..N heterogeneous inputs into a new curated song directory."""

    if not inputs:
        raise IngestError("indicá al menos un archivo o URL para ingestar.")
    opts = options or IngestOptions()
    out_root = Path(out_root)

    # Stage downloads/copies inside a temporary staging directory first if song_id
    # is not given, so we can infer the song slug from the extracted title!
    provisional_id = slugify(song_id, fallback="cancion") if song_id else None
    if provisional_id is not None:
        target_dir = out_root / provisional_id
        if target_dir.exists() and not force:
            raise IngestError(
                f"ya existe el directorio '{target_dir}'. Usá `songs add-source` para añadir fuentes "
                "o pasá --force para regenerar en un directorio nuevo."
            )

    import tempfile

    with tempfile.TemporaryDirectory(prefix="songs-ingest-stage-") as stage:
        stage_dir = Path(stage)
        stage_sources = stage_dir / "sources"
        used_ids: set[str] = set()
        extractions = [_ingest_single(raw, stage_sources, used_ids, opts) for raw in inputs]

        inferred_title = title or next((e.document.title for e in extractions if e.document.title), None)
        final_id = provisional_id or slugify(inferred_title or Path(inputs[0]).stem, fallback="cancion")
        song_dir = out_root / final_id
        if song_dir.exists():
            if not force:
                raise IngestError(
                    f"ya existe '{song_dir}'. Usá `songs add-source {song_dir} ...` para sumar fuentes "
                    "o pasá --id con otro nombre."
                )
            shutil.rmtree(song_dir)

        song_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stage_sources, song_dir / "sources")

    for ext in extractions:
        _write_extracted_evidence(song_dir, ext)

    draft = reconcile_extractions(
        extractions,
        song_id=final_id,
        title=title,
        artist=artist,
        composer=composer,
        version_id=version_id,
        version_label="Borrador inicial",
        language=opts.language,
    )

    (song_dir / "song.yaml").write_text(_dump_yaml(draft.song_dict), encoding="utf-8")
    if draft.version_dict is not None:
        versions_dir = song_dir / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        (versions_dir / f"{version_id}.yaml").write_text(_dump_yaml(draft.version_dict), encoding="utf-8")

    validation_issues: list[Issue] = []
    build_result: BuildResult | None = None
    if draft.version_dict is not None:
        _, validation_issues, _ = check_song(song_dir)
        errors = [issue for issue in validation_issues if issue.severity == "error"]
        if build and not errors:
            try:
                build_result = build_song(song_dir)
            except SongValidationError as exc:
                validation_issues = exc.issues

    return IngestSummary(
        song_dir=song_dir,
        song_id=final_id,
        extractions=tuple(extractions),
        draft=draft,
        validation_issues=tuple(validation_issues),
        build_result=build_result,
    )


def add_sources_to_song(
    song_dir: Path,
    inputs: list[str],
    *,
    options: IngestOptions | None = None,
) -> list[SourceExtraction]:
    """Attach new immutable sources and extracted evidence to an existing song.

    Never overwrites existing files in ``sources/`` or human-curated
    ``versions/*.yaml``.
    """

    if not inputs:
        raise IngestError("indicá al menos un archivo o URL para agregar.")
    song_dir = Path(song_dir)
    song_yaml_path = song_dir / "song.yaml"
    if not song_yaml_path.is_file():
        raise IngestError(f"no existe '{song_yaml_path}'.")

    raw_song = load_yaml(song_yaml_path)
    if not isinstance(raw_song, dict):
        raise IngestError("song.yaml no tiene formato de objeto YAML.")
    existing_sources = raw_song.get("sources") or []
    used_ids = {str(src.get("id")) for src in existing_sources if isinstance(src, dict) and src.get("id")}

    opts = options or IngestOptions()
    sources_dir = song_dir / "sources"
    added: list[SourceExtraction] = []
    for raw_input in inputs:
        ext = _ingest_single(raw_input, sources_dir, used_ids, opts)
        _write_extracted_evidence(song_dir, ext)
        src = ext.source
        entry: dict[str, Any] = {
            "id": src.id,
            "kind": src.kind,
            "title": src.title,
            "roles": list(src.roles),
        }
        if src.path:
            entry["path"] = src.path
        if src.url:
            entry["url"] = src.url
        if src.layout:
            entry["layout"] = {"font": src.layout}
        if src.language:
            entry["language"] = src.language
        if src.sha256:
            entry["sha256"] = src.sha256
        if src.retrieved_at:
            entry["retrieved_at"] = src.retrieved_at
        if src.notes:
            entry["notes"] = src.notes
        existing_sources.append(entry)
        added.append(ext)

    raw_song["sources"] = existing_sources
    song_yaml_path.write_text(_dump_yaml(raw_song), encoding="utf-8")
    return added


def doctor_status() -> list[tuple[str, str, str]]:
    """Return ``(tool, status, purpose)`` for every optional local tool."""

    checks = [
        ("pdftotext", "extracción de texto de PDF"),
        ("pdffonts", "detección de tipografía/partituras en PDF"),
        ("pdftoppm", "rasterización de PDF escaneado"),
        ("gs", "rasterización alternativa de PDF"),
        ("tesseract", "OCR de video overlay y PDF escaneado"),
        ("ffmpeg", "extracción de cuadros y audio de video"),
        ("ffprobe", "metadatos de audio/video"),
        ("yt-dlp", "descarga de videos, metadatos y subtítulos de YouTube"),
        ("whisper", "transcripción ASR local (OpenAI whisper CLI)"),
        ("whisper-cli", "transcripción ASR local (whisper.cpp)"),
    ]
    rows: list[tuple[str, str, str]] = []
    for name, purpose in checks:
        found = tool_path(name)
        rows.append((name, found or "FALTA", purpose))
    try:
        __import__("faster_whisper")
        rows.append(("faster-whisper", "instalado (Python)", "transcripción ASR local rápida"))
    except ImportError:
        rows.append(("faster-whisper", "FALTA (opcional)", "transcripción ASR local rápida"))
    try:
        __import__("rapidocr_onnxruntime")
        rows.append(("rapidocr", "instalado (Python)", "OCR neuronal local para overlays de video"))
    except ImportError:
        rows.append(("rapidocr", "FALTA (opcional)", "OCR neuronal local para overlays de video"))
    return rows
