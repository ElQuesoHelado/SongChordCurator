"""Bulk ingestion engine for importing whole folders of heterogeneous song files.

Handles real-world personal song collections (e.g. Obsidian vaults, mixed PDF/MP3
folders, Markdown stubs containing YouTube/Google Docs links, ChordPro files):

- Smart grouping (``auto``, ``folder``, ``file``):
  - Multi-format song folders (e.g. ``Song/chart.pdf`` + ``Song/backing.mp3``)
    become ONE song with multiple sources.
  - Artist/category folders (e.g. ``Artist/Song A.md`` + ``Artist/Song B.md``)
    recurse and infer ``artist`` automatically.
  - Loose files become individual songs.
- Detects URLs inside Markdown/text stubs (YouTube, Google Docs, web) and either
  records them as pending reference sources (fast offline mode) or ingests them
  directly when ``follow_links=True``.
- Skips non-song utility notes (e.g. amp presets with no chords, links, tabs or
  real lyrics) cleanly with a reason.
- Isolates failures per song so one broken link never aborts a large batch.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..sheet import is_tab_line, parse_sheet
from ..tablature import parse_tablature_file, render_alphatex
from .contract import IngestError, IngestOptions, slugify
from .pipeline import IngestSummary, classify_input, ingest_song
from .video_in import is_youtube_url
from .web_in import google_doc_id

_SUPPORTED_EXTS = {
    ".txt", ".text", ".tab",
    ".md", ".markdown",
    ".cho", ".chopro", ".crd", ".chordpro",
    ".docx",
    ".pdf",
    ".gp", ".gp7", ".gp8", ".gpif",
    ".html", ".htm",
    ".mp4", ".mkv", ".webm", ".mov", ".avi",
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus",
}
_NOTE_EXTS = {".md", ".markdown", ".txt", ".text"}
_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")


@dataclass(frozen=True)
class BulkSongPlan:
    song_id: str
    title: str
    artist: str | None
    files: tuple[Path, ...]
    links: tuple[str, ...]
    kind: str  # "sheet", "tab-pdf", "stub-links", "multi-source", "media", "skip"
    skip_reason: str | None = None
    origin_rel: str = ""

    @property
    def is_skipped(self) -> bool:
        return self.skip_reason is not None


@dataclass(frozen=True)
class BulkSongOutcome:
    plan: BulkSongPlan
    status: str  # "imported", "imported-with-warnings", "skipped-existing", "skipped-non-song", "failed", "dry-run"
    song_dir: Path | None = None
    exports: tuple[str, ...] = ()
    tab_exports: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class BulkReport:
    source_root: Path
    out_root: Path
    dry_run: bool
    follow_links: bool
    outcomes: tuple[BulkSongOutcome, ...]


def _humanize_name(raw: str) -> str:
    cleaned = raw.replace("+", " ").replace("_", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or raw


def _extract_urls_from_text_file(path: Path) -> list[str]:
    if path.suffix.lower() not in _NOTE_EXTS:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    urls: list[str] = []
    for match in _URL_RE.findall(text):
        cleaned = match.rstrip(".,;:)")
        if cleaned not in urls:
            urls.append(cleaned)
    return urls


def _inspect_text_file(path: Path) -> tuple[bool, bool, bool, int]:
    """Return ``(has_chords, has_tabs, has_links, non_empty_text_lines)``."""

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, False, False, 0
    urls = _URL_RE.findall(text)
    sheet = parse_sheet(text, "monospace")
    has_chords = bool(sheet.blocks or sheet.instrumental_lines)
    has_tabs = bool(sheet.tabs) or sum(1 for ln in text.splitlines() if is_tab_line(ln)) >= 2
    # Count non-URL, non-heading text lines to distinguish real lyrics from short utility notes.
    text_lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and not _URL_RE.match(ln.strip())
    ]
    return has_chords, has_tabs, bool(urls), len(text_lines)


def _is_artist_folder(folder: Path, supported_files: list[Path], subdirs: list[Path]) -> bool:
    """Decide whether a subfolder holds multiple separate songs (e.g. Artist/) vs one song."""

    if subdirs:
        return True
    if len(supported_files) <= 1:
        return False
    # If all files are independent Markdown/text/ChordPro notes and their names do
    # not share the folder slug, it is almost certainly an artist/category folder.
    folder_slug = slugify(folder.name, fallback="")
    note_or_cho = [f for f in supported_files if f.suffix.lower() in (_NOTE_EXTS | {".cho", ".chopro", ".crd"})]
    if len(note_or_cho) == len(supported_files):
        matches_folder = sum(
            1 for f in supported_files if folder_slug and folder_slug in slugify(f.stem, fallback="")
        )
        if matches_folder == 0:
            return True
    return False


def _matches_filters(
    rel_path: str,
    only: list[str] | None,
    exclude: list[str] | None,
) -> bool:
    if only and not any(fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(Path(rel_path).name, pat) for pat in only):
        return False
    if exclude and any(fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(Path(rel_path).name, pat) for pat in exclude):
        return False
    return True


def _classify_plan(files: list[Path], links: list[str]) -> tuple[str, str | None]:
    if len(files) > 1:
        return "multi-source", None
    single = files[0]
    ext = single.suffix.lower()
    if ext in {".pdf", ".gp", ".gp7", ".gp8", ".gpif"}:
        return "tab-pdf", None
    if ext in {".cho", ".chopro", ".crd", ".chordpro", ".docx"}:
        return "sheet", None
    if ext in {".mp4", ".mkv", ".webm", ".mov", ".avi", ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus"}:
        return "media", None
    if ext in _NOTE_EXTS:
        has_chords, has_tabs, has_links, text_lines = _inspect_text_file(single)
        if has_chords or has_tabs:
            return "sheet", None
        if has_links:
            return "stub-links", None
        if text_lines >= 4:
            return "sheet", None
        return "skip", "nota sin acordes, sin tablatura, sin enlaces y sin letra suficiente (p. ej. preset/apunte suelto)"
    return "sheet", None


def discover_bulk_plans(
    root: Path,
    *,
    group_mode: str = "auto",
    only: list[str] | None = None,
    exclude: list[str] | None = None,
) -> list[BulkSongPlan]:
    """Scan ``root`` and return an ordered list of :class:`BulkSongPlan` entries."""

    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise IngestError(f"no existe el directorio de entrada: '{root}'")

    raw_items: list[tuple[str, str | None, list[Path], str]] = []

    def walk_dir(current: Path, inferred_artist: str | None) -> None:
        entries = sorted(current.iterdir(), key=lambda p: p.name.casefold())
        files = [p for p in entries if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _SUPPORTED_EXTS]
        subdirs = [p for p in entries if p.is_dir() and not p.name.startswith(".")]

        if current != root:
            rel_dir = str(current.relative_to(root))
            if group_mode == "folder" or (group_mode == "auto" and files and not _is_artist_folder(current, files, subdirs)):
                if _matches_filters(rel_dir, only, exclude):
                    raw_items.append((_humanize_name(current.name), inferred_artist, files, rel_dir))
                return
            next_artist = inferred_artist or _humanize_name(current.name)
            for f in files:
                rel_f = str(f.relative_to(root))
                if _matches_filters(rel_f, only, exclude):
                    raw_items.append((_humanize_name(f.stem), next_artist, [f], rel_f))
            for sub in subdirs:
                walk_dir(sub, next_artist)
            return

        # Root directory: each loose file is a song; recurse into subdirectories.
        for f in files:
            rel_f = str(f.relative_to(root))
            if _matches_filters(rel_f, only, exclude):
                raw_items.append((_humanize_name(f.stem), None, [f], rel_f))
        for sub in subdirs:
            walk_dir(sub, None)

    walk_dir(root, None)

    plans: list[BulkSongPlan] = []
    used_ids: set[str] = set()
    for title, artist, files, rel in raw_items:
        links: list[str] = []
        for f in files:
            for url in _extract_urls_from_text_file(f):
                if url not in links:
                    links.append(url)
        kind, skip_reason = _classify_plan(files, links)
        base_id = slugify(title, fallback="cancion")
        song_id = base_id
        suffix = 2
        while song_id in used_ids:
            song_id = f"{base_id}-{suffix}"
            suffix += 1
        used_ids.add(song_id)
        plans.append(
            BulkSongPlan(
                song_id=song_id,
                title=title,
                artist=artist,
                files=tuple(files),
                links=tuple(links),
                kind=kind,
                skip_reason=skip_reason,
                origin_rel=rel,
            )
        )
    return plans


def _append_pending_links_to_song_yaml(song_dir: Path, links: tuple[str, ...]) -> None:
    """Register unfollowed URLs in song.yaml as pending reference sources (never loses links)."""

    if not links:
        return
    song_yaml = song_dir / "song.yaml"
    if not song_yaml.is_file():
        return
    data = yaml.safe_load(song_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return
    sources = data.get("sources") or []
    existing_urls = {s.get("url") for s in sources if isinstance(s, dict) and s.get("url")}
    used_ids = {str(s.get("id")) for s in sources if isinstance(s, dict) and s.get("id")}

    added = False
    for idx, url in enumerate(links, start=1):
        if url in existing_urls:
            continue
        if is_youtube_url(url):
            kind = "video-youtube"
            roles = ["reference", "video-overlay"]
            base = f"youtube-ref-{idx}"
        elif google_doc_id(url) is not None:
            kind = "web"
            roles = ["reference", "chords"]
            base = f"gdoc-ref-{idx}"
        else:
            kind = "web"
            roles = ["reference"]
            base = f"web-ref-{idx}"
        sid = base
        n = 2
        while sid in used_ids:
            sid = f"{base}-{n}"
            n += 1
        used_ids.add(sid)
        sources.append(
            {
                "id": sid,
                "kind": kind,
                "title": f"Enlace referenciado en nota ({idx})",
                "roles": roles,
                "url": url,
                "notes": "Enlace detectado durante ingesta en lote; pendiente de extracción (usá `songs add-source` o `--follow-links`).",
            }
        )
        added = True

    if added:
        data["sources"] = sources
        song_yaml.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")


def _mark_as_personal_draft(song_dir: Path, *, tag: str | None = None) -> None:
    """Mark an imported song as advisory draft from personal notes requiring full review."""

    song_yaml = song_dir / "song.yaml"
    if song_yaml.is_file():
        data = yaml.safe_load(song_yaml.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if tag:
                tags = list(data.get("tags") or [])
                if tag not in tags:
                    tags.append(tag)
                data["tags"] = tags
            song_yaml.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")

    versions_dir = song_dir / "versions"
    if not versions_dir.is_dir():
        return
    note_msg = "Importado en lote como borrador desde apuntes personales (--as-draft); revisar desde cero contra la grabación/fuente oficial."
    for vfile in sorted(versions_dir.glob("*.yaml")):
        vdata = yaml.safe_load(vfile.read_text(encoding="utf-8"))
        if not isinstance(vdata, dict):
            continue
        vdata["alignment"] = "advisory"
        notes = list(vdata.get("notes") or [])
        if note_msg not in notes:
            notes.append(note_msg)
        vdata["notes"] = notes
        review = list(vdata.get("review") or [])
        if note_msg not in review:
            review.insert(0, note_msg)
        vdata["review"] = review
        vfile.write_text(yaml.safe_dump(vdata, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")


def _export_tabs_for_song(song_dir: Path, song_id: str, files: tuple[Path, ...]) -> list[str]:
    exported: list[str] = []
    exports_dir = song_dir / "exports"
    for f in files:
        if f.suffix.lower() not in {".pdf", ".txt", ".md", ".tab", ".gp", ".gp7", ".gp8", ".gpif"}:
            continue
        try:
            track = parse_tablature_file(f)
        except Exception:
            continue
        if not track.measures:
            continue
        exports_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{song_id}--{slugify(f.stem, fallback='tab')}.atex"
        (exports_dir / out_name).write_text(render_alphatex(track), encoding="utf-8")
        exported.append(out_name)
    return exported


def ingest_bulk(
    source_root: Path,
    out_root: Path,
    *,
    group_mode: str = "auto",
    only: list[str] | None = None,
    exclude: list[str] | None = None,
    follow_links: bool = False,
    max_links_per_song: int = 3,
    skip_existing: bool = True,
    force: bool = False,
    dry_run: bool = False,
    build: bool = False,
    as_draft: bool = False,
    tag: str | None = None,
    export_tabs: bool = False,
    options: IngestOptions | None = None,
) -> BulkReport:
    """Ingest a whole folder of heterogeneous song sources safely and idempotently."""

    source_root = Path(source_root).expanduser().resolve()
    out_root = Path(out_root)
    opts = options or IngestOptions()

    plans = discover_bulk_plans(
        source_root,
        group_mode=group_mode,
        only=only,
        exclude=exclude,
    )
    outcomes: list[BulkSongOutcome] = []

    for plan in plans:
        if plan.is_skipped:
            outcomes.append(
                BulkSongOutcome(
                    plan=plan,
                    status="skipped-non-song",
                    warnings=(plan.skip_reason or "omitida",),
                )
            )
            continue

        target_dir = out_root / plan.song_id
        if target_dir.exists() and skip_existing and not force:
            outcomes.append(
                BulkSongOutcome(
                    plan=plan,
                    status="skipped-existing",
                    song_dir=target_dir,
                )
            )
            continue

        if dry_run:
            outcomes.append(
                BulkSongOutcome(
                    plan=plan,
                    status="dry-run",
                    song_dir=target_dir,
                )
            )
            continue

        inputs: list[str] = [str(f) for f in plan.files]
        extra_warnings: list[str] = []
        unfollowed_links: tuple[str, ...] = ()

        if follow_links and plan.links:
            selected_links = list(plan.links[:max_links_per_song])
            if len(plan.links) > max_links_per_song:
                extra_warnings.append(
                    f"solo se procesaron los primeros {max_links_per_song} de {len(plan.links)} enlaces (--max-links-per-song)."
                )
                unfollowed_links = plan.links[max_links_per_song:]
            # Ingest local files first, then attempt each link individually so a broken
            # link does not discard the local note!
            good_links: list[str] = []
            for link in selected_links:
                good_links.append(link)
            inputs.extend(good_links)
        elif plan.links:
            unfollowed_links = plan.links

        try:
            summary: IngestSummary = ingest_song(
                inputs,
                out_root,
                song_id=plan.song_id,
                title=plan.title,
                artist=plan.artist,
                options=opts,
                build=build and not as_draft,
                force=force,
            )
        except Exception as exc:
            # If link download failed during multi-input ingest, retry with local files only
            # and preserve the URLs as pending references so nothing is lost!
            if follow_links and plan.links:
                try:
                    summary = ingest_song(
                        [str(f) for f in plan.files],
                        out_root,
                        song_id=plan.song_id,
                        title=plan.title,
                        artist=plan.artist,
                        options=opts,
                        build=build and not as_draft,
                        force=force,
                    )
                    unfollowed_links = plan.links
                    extra_warnings.append(f"falló descarga de enlace ({exc}); se guardaron archivos locales y links pendientes.")
                except Exception as exc2:
                    outcomes.append(BulkSongOutcome(plan=plan, status="failed", error=str(exc2)))
                    continue
            else:
                outcomes.append(BulkSongOutcome(plan=plan, status="failed", error=str(exc)))
                continue

        if unfollowed_links:
            _append_pending_links_to_song_yaml(summary.song_dir, unfollowed_links)
        if as_draft or tag:
            _mark_as_personal_draft(summary.song_dir, tag=tag)
            if build and summary.draft.version_dict is not None:
                from ..builder import SongValidationError, build_song

                try:
                    build_song(summary.song_dir)
                except SongValidationError as exc:
                    extra_warnings.append(f"build tras --as-draft falló: {exc}")

        tab_exports: list[str] = []
        if export_tabs:
            tab_exports = _export_tabs_for_song(summary.song_dir, plan.song_id, plan.files)

        all_warnings = list(extra_warnings)
        for ext in summary.extractions:
            all_warnings.extend(f"[{ext.source.id}] {i.message}" for i in ext.issues)
        all_warnings.extend(str(i) for i in summary.validation_issues)

        cho_exports = sorted(p.name for p in (summary.song_dir / "exports").glob("*.cho")) if (summary.song_dir / "exports").is_dir() else []
        status = "imported-with-warnings" if (all_warnings or summary.draft.version_dict is None) else "imported"
        outcomes.append(
            BulkSongOutcome(
                plan=plan,
                status=status,
                song_dir=summary.song_dir,
                exports=tuple(cho_exports),
                tab_exports=tuple(tab_exports),
                warnings=tuple(all_warnings),
            )
        )

    return BulkReport(
        source_root=source_root,
        out_root=out_root,
        dry_run=dry_run,
        follow_links=follow_links,
        outcomes=tuple(outcomes),
    )


def render_bulk_report(report: BulkReport) -> str:
    """Format a human-readable Markdown summary of a bulk ingestion run or dry-run."""

    mode = "SIMULACIÓN (`--dry-run`)" if report.dry_run else "EJECUCIÓN"
    counts: dict[str, int] = {}
    for outcome in report.outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1

    lines: list[str] = [
        f"# Reporte de ingesta en lote — {mode}",
        "",
        f"- **Origen:** `{report.source_root}`",
        f"- **Destino:** `{report.out_root}`",
        f"- **Seguir enlaces externos (`--follow-links`):** {'sí' if report.follow_links else 'no (se registran como pendientes)'}",
        f"- **Total detectado:** {len(report.outcomes)}",
    ]
    for key in ("dry-run", "imported", "imported-with-warnings", "skipped-existing", "skipped-non-song", "failed"):
        if counts.get(key):
            lines.append(f"  - `{key}`: **{counts[key]}**")
    lines.append("")

    total_links = sum(len(o.plan.links) for o in report.outcomes if not o.plan.is_skipped)
    if report.dry_run and total_links and not report.follow_links:
        lines.append(
            f"> Se detectaron **{total_links} enlace(s)** dentro de notas `.md`/`.txt`. "
            "Sin `--follow-links` se guardan como fuentes pendientes en `song.yaml`; "
            "pasá `--follow-links` si querés descargarlos/procesarlos automáticamente."
        )
        lines.append("")

    lines.append("| ID | Título | Artista | Tipo | Archivos | Enlaces | Estado |")
    lines.append("|---|---|---|---|---:|---:|---|")
    for o in report.outcomes:
        p = o.plan
        title_s = p.title.replace("|", "\\|")
        artist_s = (p.artist or "—").replace("|", "\\|")
        detail = o.status
        if o.exports:
            detail += f" ({len(o.exports)} .cho)"
        if o.tab_exports:
            detail += f" (+{len(o.tab_exports)} .atex)"
        lines.append(
            f"| `{p.song_id}` | {title_s} | {artist_s} | `{p.kind}` | {len(p.files)} | {len(p.links)} | {detail} |"
        )
    lines.append("")

    details = [o for o in report.outcomes if o.error or o.warnings or o.plan.is_skipped]
    if details:
        lines.append("## Detalle de avisos, omitidas y errores")
        lines.append("")
        for o in details:
            if o.error:
                lines.append(f"- **`{o.plan.song_id}`** (`failed`): {o.error}")
            elif o.plan.is_skipped:
                lines.append(f"- **`{o.plan.song_id}`** (`{o.plan.origin_rel}`): {o.plan.skip_reason}")
            elif o.warnings:
                lines.append(f"- **`{o.plan.song_id}`** ({len(o.warnings)} aviso(s)): {o.warnings[0]}")
        lines.append("")
    return "\n".join(lines)
