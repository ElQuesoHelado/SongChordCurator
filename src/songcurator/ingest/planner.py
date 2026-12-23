"""Two-phase agentic curation planner (triage -> human approval -> generate ChordPro).

Designed for agentic and CLI batch workflows where the user hands over:
- a folder (e.g. an Obsidian vault or mixed directory of tabs/PDFs/MP3s/MDs),
- a text/Markdown file listing multiple song links,
- direct URLs (YouTube, Google Docs, web), or
- any combination of the above.

Phase 1 (``build_curation_plan`` / ``songs plan``):
  Produces an editable ``plan.yaml`` + tentative Markdown summary showing every
  song's detected input type, files, candidate links/versions, recommended
  strategy, and ``approved: true|false`` flag — writing NOTHING to ``songs/``.

Phase 2 (``apply_curation_plan`` / ``songs apply-plan``):
  Executes ONLY the approved entries in ``plan.yaml``, generating canonical
  drafts, ChordPro ``.cho`` exports, alphaTex ``.atex`` tabs, and optional
  review/reference proposals.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..builder import SongValidationError, build_song
from ..review import generate_review_proposal
from ..tablature import parse_tablature_file, render_alphatex
from .bulk import (
    _append_pending_links_to_song_yaml,
    _mark_as_personal_draft,
    discover_bulk_plans,
)
from .contract import IngestError, IngestOptions, slugify, utc_now
from .pipeline import classify_input, ingest_song
from .tools import run_tool, tool_path
from .video_in import is_youtube_url, youtube_video_id
from .web_in import google_doc_id, is_url

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")


@dataclass(frozen=True)
class PlannedLink:
    url: str
    kind: str  # "youtube", "google-doc", "web"
    title: str | None = None
    duration_s: int | None = None
    channel: str | None = None


@dataclass(frozen=True)
class PlannedSong:
    song_id: str
    title: str
    artist: str | None
    kind: str
    approved: bool
    action: str  # "ingest", "ingest-draft", "ingest-and-tab", "follow-links", "skip"
    files: tuple[str, ...]
    links: tuple[PlannedLink, ...]
    follow_links: bool = False
    as_draft: bool = True
    export_tabs: bool = False
    no_ocr: bool = False
    ocr_crop: str | None = None
    find_refs: bool = False
    language: str = "es"
    tag: str | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CurationPlan:
    created_at: str
    inputs: tuple[str, ...]
    songs: tuple[PlannedSong, ...]


@dataclass(frozen=True)
class PlanApplyItem:
    song_id: str
    title: str
    status: str  # "applied", "applied-with-warnings", "skipped-unapproved", "skipped-existing", "failed"
    song_dir: Path | None = None
    exports: tuple[str, ...] = ()
    tab_exports: tuple[str, ...] = ()
    proposal_path: Path | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None


def _probe_link_metadata(url: str) -> PlannedLink:
    if is_youtube_url(url):
        if tool_path("yt-dlp") is not None:
            res = run_tool(
                ["yt-dlp", "--dump-single-json", "--no-playlist", "--no-warnings", url],
                timeout=30,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                try:
                    info = json.loads(res.stdout)
                    return PlannedLink(
                        url=url,
                        kind="youtube",
                        title=info.get("title"),
                        duration_s=int(info["duration"]) if info.get("duration") else None,
                        channel=info.get("uploader") or info.get("channel"),
                    )
                except (ValueError, TypeError):
                    pass
        vid = youtube_video_id(url)
        return PlannedLink(url=url, kind="youtube", title=f"YouTube {vid}" if vid else None)
    if google_doc_id(url) is not None:
        return PlannedLink(url=url, kind="google-doc", title="Google Doc")
    return PlannedLink(url=url, kind="web")


def _make_link(url: str, *, probe: bool) -> PlannedLink:
    if probe:
        return _probe_link_metadata(url)
    if is_youtube_url(url):
        return PlannedLink(url=url, kind="youtube")
    if google_doc_id(url) is not None:
        return PlannedLink(url=url, kind="google-doc")
    return PlannedLink(url=url, kind="web")


def _parse_link_list_file(path: Path) -> list[tuple[str | None, list[str]]] | None:
    """Detect a text/Markdown file that is a list of separate song URLs.

    Returns a list of ``(optional_title, [url, ...])`` if the file contains >= 2
    lines with labeled or grouped URLs (like ``- Ódiame: https://...``), else ``None``.
    """

    if path.suffix.lower() not in {".txt", ".md", ".markdown"}:
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    # A song stub with only bare URLs (no titles/headings) represents 1 song, not a multi-song list.
    labeled_entries: list[tuple[str | None, list[str]]] = []
    cur_title: str | None = None
    cur_urls: list[str] = []

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#"):
            if cur_urls:
                labeled_entries.append((cur_title, cur_urls))
                cur_urls = []
            cur_title = s.lstrip("#").strip() or None
            continue
        urls = [u.rstrip(".,;:)") for u in _URL_RE.findall(s)]
        if not urls:
            continue
        # Remove URLs and bullet punctuation to see if a song title sits on the same line.
        rem = _URL_RE.sub("", s).strip(" -*•:[]()|\t")
        if rem:
            if cur_urls:
                labeled_entries.append((cur_title, cur_urls))
                cur_urls = []
            labeled_entries.append((rem, urls))
            cur_title = None
        else:
            cur_urls.extend(urls)
    if cur_urls:
        labeled_entries.append((cur_title, cur_urls))

    # Only treat as a multi-song link list if at least 2 distinct titled entries exist.
    titled_count = sum(1 for t, u in labeled_entries if t and u)
    if titled_count >= 2:
        return labeled_entries
    return None


def _recommend_strategy(
    kind: str,
    files: tuple[str, ...],
    links: tuple[PlannedLink, ...],
    *,
    default_draft: bool,
) -> tuple[str, bool, bool, bool, list[str]]:
    """Return ``(action, follow_links, as_draft, export_tabs, notes)``."""

    notes: list[str] = []
    has_pdf_or_tab = any(Path(f).suffix.lower() in {".pdf", ".tab"} for f in files)
    if kind == "skip":
        return "skip", False, False, False, notes
    if kind == "tab-pdf":
        notes.append("PDF de partitura/tablatura: extraer progresión y exportar alphaTex (.atex).")
        return "ingest-and-tab", False, True, True, notes
    if kind == "multi-source":
        if has_pdf_or_tab:
            notes.append("Canción multi-fuente con PDF/tab: combinar fuentes y exportar .atex.")
        return ("ingest-and-tab" if has_pdf_or_tab else "ingest-draft"), False, default_draft, has_pdf_or_tab, notes
    if kind == "stub-links":
        if len(links) > 1:
            notes.append(
                f"Contiene {len(links)} enlaces candidatos (posibles versiones/tutoriales); "
                "revisar cuáles conservar o activar follow_links."
            )
        else:
            notes.append("Nota con enlace externo; activar follow_links para descargar/transcribir o buscar referencia.")
        return "follow-links", True, True, False, notes
    if kind == "sheet":
        if default_draft:
            notes.append(
                "Apunte o cifra local: marcado como borrador revisable (alignment: advisory); "
                "si el apunte es flojo, considerar find_refs: true o re-ingestar desde fuente oficial."
            )
        return ("ingest-draft" if default_draft else "ingest"), False, default_draft, False, notes
    if kind == "url":
        notes.append("URL directa: descargar y extraer según formato (Google Doc, web o YouTube OCR/ASR+audio).")
        return "follow-links", True, True, False, notes
    return "ingest-draft", False, True, has_pdf_or_tab, notes


def build_curation_plan(
    inputs: list[str],
    *,
    group_mode: str = "auto",
    probe_links: bool = False,
    as_draft: bool = True,
    language: str = "es",
    tag: str | None = None,
    only: list[str] | None = None,
    exclude: list[str] | None = None,
) -> CurationPlan:
    """Build a tentative :class:`CurationPlan` from folders, files, link-lists and URLs."""

    if not inputs:
        raise IngestError("indicá al menos una carpeta, archivo o URL para planificar.")

    planned: list[PlannedSong] = []
    used_ids: set[str] = set()

    def unique_id(base_title: str) -> str:
        base = slugify(base_title, fallback="cancion")
        cid = base
        idx = 2
        while cid in used_ids:
            cid = f"{base}-{idx}"
            idx += 1
        used_ids.add(cid)
        return cid

    for raw in inputs:
        if is_url(raw):
            link = _make_link(raw, probe=probe_links)
            title = link.title or (f"YouTube {youtube_video_id(raw)}" if link.kind == "youtube" else raw)
            action, follow, draft, exp_tab, notes = _recommend_strategy("url", (), (link,), default_draft=as_draft)
            planned.append(
                PlannedSong(
                    song_id=unique_id(title),
                    title=title,
                    artist=link.channel,
                    kind="url",
                    approved=True,
                    action=action,
                    files=(),
                    links=(link,),
                    follow_links=follow,
                    as_draft=draft,
                    export_tabs=exp_tab,
                    find_refs=(link.kind == "youtube"),
                    language=language,
                    tag=tag,
                    notes=tuple(notes),
                )
            )
            continue

        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            bulk_plans = discover_bulk_plans(path, group_mode=group_mode, only=only, exclude=exclude)
            for bp in bulk_plans:
                links = tuple(_make_link(u, probe=probe_links) for u in bp.links)
                files = tuple(str(f) for f in bp.files)
                action, follow, draft, exp_tab, notes = _recommend_strategy(
                    bp.kind, files, links, default_draft=as_draft
                )
                if bp.skip_reason:
                    notes.append(bp.skip_reason)
                planned.append(
                    PlannedSong(
                        song_id=unique_id(bp.title),
                        title=bp.title,
                        artist=bp.artist,
                        kind=bp.kind,
                        approved=not bp.is_skipped,
                        action=action,
                        files=files,
                        links=links,
                        follow_links=follow,
                        as_draft=draft,
                        export_tabs=exp_tab,
                        find_refs=(bp.kind in {"stub-links", "media"}),
                        language=language,
                        tag=tag,
                        notes=tuple(notes),
                    )
                )
            continue

        if not path.is_file():
            raise IngestError(f"no existe el archivo o directorio: '{raw}'")

        # Check if this is a multi-song link list file (e.g. "- Ódiame: https://...").
        link_list = _parse_link_list_file(path)
        if link_list is not None:
            for item_title, urls in link_list:
                links = tuple(_make_link(u, probe=probe_links) for u in urls)
                title = item_title or (links[0].title if links and links[0].title else "Canción")
                action, follow, draft, exp_tab, notes = _recommend_strategy(
                    "stub-links", (), links, default_draft=as_draft
                )
                planned.append(
                    PlannedSong(
                        song_id=unique_id(title),
                        title=title,
                        artist=links[0].channel if links else None,
                        kind="url-list-item",
                        approved=True,
                        action=action,
                        files=(),
                        links=links,
                        follow_links=follow,
                        as_draft=draft,
                        export_tabs=exp_tab,
                        find_refs=any(l.kind == "youtube" for l in links),
                        language=language,
                        tag=tag,
                        notes=tuple(notes),
                    )
                )
            continue

        # Single local file.
        cat = classify_input(str(path))
        title = re.sub(r"\s+", " ", path.stem.replace("+", " ").replace("_", " ")).strip() or path.stem
        kind = "tab-pdf" if cat == "pdf" else ("media" if cat in {"video", "audio"} else "sheet")
        action, follow, draft, exp_tab, notes = _recommend_strategy(
            kind, (str(path),), (), default_draft=as_draft
        )
        planned.append(
            PlannedSong(
                song_id=unique_id(title),
                title=title,
                artist=None,
                kind=kind,
                approved=True,
                action=action,
                files=(str(path),),
                links=(),
                follow_links=follow,
                as_draft=draft,
                export_tabs=exp_tab,
                find_refs=(kind == "media"),
                language=language,
                tag=tag,
                notes=tuple(notes),
            )
        )

    return CurationPlan(created_at=utc_now(), inputs=tuple(inputs), songs=tuple(planned))


def plan_to_dict(plan: CurationPlan) -> dict[str, Any]:
    songs_out: list[dict[str, Any]] = []
    for s in plan.songs:
        entry: dict[str, Any] = {
            "id": s.song_id,
            "title": s.title,
            "approved": s.approved,
            "kind": s.kind,
            "action": s.action,
        }
        if s.artist:
            entry["artist"] = s.artist
        if s.files:
            entry["files"] = list(s.files)
        if s.links:
            entry["links"] = [
                {
                    k: v
                    for k, v in {
                        "url": lk.url,
                        "kind": lk.kind,
                        "title": lk.title,
                        "channel": lk.channel,
                        "duration_s": lk.duration_s,
                    }.items()
                    if v is not None
                }
                for lk in s.links
            ]
        entry["options"] = {
            "follow_links": s.follow_links,
            "as_draft": s.as_draft,
            "export_tabs": s.export_tabs,
            "no_ocr": s.no_ocr,
            "ocr_crop": s.ocr_crop,
            "find_refs": s.find_refs,
            "language": s.language,
            "tag": s.tag,
        }
        if s.notes:
            entry["notes"] = list(s.notes)
        songs_out.append(entry)

    return {
        "schema": 1,
        "created_at": plan.created_at,
        "inputs": list(plan.inputs),
        "songs": songs_out,
    }


def save_plan_yaml(plan: CurationPlan, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        yaml.safe_dump(plan_to_dict(plan), allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )
    return out_path


def load_plan_yaml(path: Path) -> CurationPlan:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema") != 1:
        raise IngestError(f"plan YAML inválido o versión no soportada en '{path}'.")
    songs: list[PlannedSong] = []
    for item in raw.get("songs") or []:
        if not isinstance(item, dict):
            continue
        opts = item.get("options") or {}
        links_raw = item.get("links") or []
        links: list[PlannedLink] = []
        for lk in links_raw:
            if isinstance(lk, str):
                links.append(_make_link(lk, probe=False))
            elif isinstance(lk, dict) and lk.get("url"):
                links.append(
                    PlannedLink(
                        url=str(lk["url"]),
                        kind=str(lk.get("kind", "web")),
                        title=lk.get("title"),
                        duration_s=lk.get("duration_s"),
                        channel=lk.get("channel"),
                    )
                )
        songs.append(
            PlannedSong(
                song_id=str(item["id"]),
                title=str(item.get("title", item["id"])),
                artist=item.get("artist"),
                kind=str(item.get("kind", "sheet")),
                approved=bool(item.get("approved", True)),
                action=str(item.get("action", "ingest-draft")),
                files=tuple(str(f) for f in (item.get("files") or [])),
                links=tuple(links),
                follow_links=bool(opts.get("follow_links", False)),
                as_draft=bool(opts.get("as_draft", True)),
                export_tabs=bool(opts.get("export_tabs", False)),
                no_ocr=bool(opts.get("no_ocr", False)),
                ocr_crop=opts.get("ocr_crop"),
                find_refs=bool(opts.get("find_refs", False)),
                language=str(opts.get("language", "es")),
                tag=opts.get("tag"),
                notes=tuple(str(n) for n in (item.get("notes") or [])),
            )
        )
    return CurationPlan(
        created_at=str(raw.get("created_at", "")),
        inputs=tuple(str(i) for i in (raw.get("inputs") or [])),
        songs=tuple(songs),
    )


def render_plan_markdown(plan: CurationPlan) -> str:
    approved_n = sum(1 for s in plan.songs if s.approved and s.action != "skip")
    skipped_n = len(plan.songs) - approved_n
    lines: list[str] = [
        "# Plan tentativo de curación (`songs plan`)",
        "",
        f"- **Fecha UTC:** `{plan.created_at}`",
        f"- **Canciones detectadas:** {len(plan.songs)} (**{approved_n}** aprobadas por defecto, **{skipped_n}** omitidas)",
        "- **Estado:** _Pendiente de revisión humana antes de generar ChordPro (`songs apply-plan <plan.yaml>`)._",
        "",
        "| Aprobada | ID | Título | Artista | Tipo | Acción | Archivos | Links | Notas |",
        "|---|---|---|---|---|---|---:|---:|---|",
    ]
    for s in plan.songs:
        ok = "sí" if (s.approved and s.action != "skip") else "no"
        note = (s.notes[0] if s.notes else "—").replace("|", "\\|")
        title_s = s.title.replace("|", "\\|")
        artist_s = (s.artist or "—").replace("|", "\\|")
        lines.append(
            f"| {ok} | `{s.song_id}` | {title_s} | {artist_s} | `{s.kind}` | `{s.action}` | "
            f"{len(s.files)} | {len(s.links)} | {note} |"
        )
    lines.append("")

    multi_links = [s for s in plan.songs if len(s.links) > 1 or any(lk.title for lk in s.links)]
    if multi_links:
        lines.append("## Detalle de enlaces/versiones candidatas")
        lines.append("")
        for s in multi_links:
            lines.append(f"### `{s.song_id}` — {s.title}")
            for idx, lk in enumerate(s.links, start=1):
                extra = f" — {lk.title}" if lk.title else ""
                dur = f" ({lk.duration_s // 60}:{lk.duration_s % 60:02d})" if lk.duration_s else ""
                lines.append(f"- [{idx}] `{lk.kind}`: {lk.url}{extra}{dur}")
            lines.append("")

    return "\n".join(lines)


def apply_curation_plan(
    plan: CurationPlan,
    out_root: Path,
    *,
    build: bool = True,
    force: bool = False,
    write_review: bool = True,
) -> list[PlanApplyItem]:
    """Execute every approved song in a reviewed :class:`CurationPlan`."""

    out_root = Path(out_root)
    results: list[PlanApplyItem] = []

    for s in plan.songs:
        if not s.approved or s.action == "skip":
            results.append(PlanApplyItem(song_id=s.song_id, title=s.title, status="skipped-unapproved"))
            continue

        target_dir = out_root / s.song_id
        if target_dir.exists() and not force:
            results.append(
                PlanApplyItem(song_id=s.song_id, title=s.title, status="skipped-existing", song_dir=target_dir)
            )
            continue

        inputs: list[str] = list(s.files)
        unfollowed: list[str] = []
        if s.follow_links and s.links:
            inputs.extend(lk.url for lk in s.links)
        elif s.links:
            unfollowed = [lk.url for lk in s.links]

        if not inputs and s.links:
            # URL-only entry where follow_links was False: keep URL as input only if forced, else skip.
            results.append(
                PlanApplyItem(
                    song_id=s.song_id,
                    title=s.title,
                    status="failed",
                    error="la canción solo tiene enlaces y follow_links=false; activá follow_links: true en el plan.",
                )
            )
            continue

        opts = IngestOptions(
            language=s.language,
            video_ocr=not s.no_ocr,
            ocr_crop=s.ocr_crop,
        )
        warnings: list[str] = []
        try:
            summary = ingest_song(
                inputs,
                out_root,
                song_id=s.song_id,
                title=s.title,
                artist=s.artist,
                options=opts,
                build=build and not s.as_draft,
                force=force,
            )
        except Exception as exc:
            if s.files and s.follow_links and s.links:
                try:
                    summary = ingest_song(
                        list(s.files),
                        out_root,
                        song_id=s.song_id,
                        title=s.title,
                        artist=s.artist,
                        options=opts,
                        build=build and not s.as_draft,
                        force=force,
                    )
                    unfollowed = [lk.url for lk in s.links]
                    warnings.append(f"falló descarga de enlace ({exc}); se guardaron archivos locales y links pendientes.")
                except Exception as exc2:
                    results.append(PlanApplyItem(song_id=s.song_id, title=s.title, status="failed", error=str(exc2)))
                    continue
            else:
                results.append(PlanApplyItem(song_id=s.song_id, title=s.title, status="failed", error=str(exc)))
                continue

        if unfollowed:
            _append_pending_links_to_song_yaml(summary.song_dir, tuple(unfollowed))
        if s.as_draft or s.tag:
            _mark_as_personal_draft(summary.song_dir, tag=s.tag)
            if build and summary.draft.version_dict is not None:
                try:
                    build_song(summary.song_dir)
                except SongValidationError as exc:
                    warnings.append(f"build abortado tras --as-draft: {exc}")

        tab_exports: list[str] = []
        if s.export_tabs:
            exports_dir = summary.song_dir / "exports"
            for f_str in s.files:
                fp = Path(f_str)
                if fp.suffix.lower() not in {".pdf", ".txt", ".md", ".tab"}:
                    continue
                try:
                    track = parse_tablature_file(fp)
                except Exception:
                    continue
                if track.measures:
                    exports_dir.mkdir(parents=True, exist_ok=True)
                    out_name = f"{s.song_id}--{slugify(fp.stem, fallback='tab')}.atex"
                    (exports_dir / out_name).write_text(render_alphatex(track), encoding="utf-8")
                    tab_exports.append(out_name)

        proposal_path: Path | None = None
        if write_review:
            try:
                proposal = generate_review_proposal(summary.song_dir, find_refs=s.find_refs)
                proposal_path = summary.song_dir / "proposals" / "review.md"
                proposal_path.parent.mkdir(parents=True, exist_ok=True)
                proposal_path.write_text(proposal, encoding="utf-8")
            except Exception as exc:
                warnings.append(f"no se pudo generar propuesta de revisión: {exc}")

        for ext in summary.extractions:
            warnings.extend(f"[{ext.source.id}] {i.message}" for i in ext.issues)
        warnings.extend(str(i) for i in summary.validation_issues)
        cho_exports = sorted(p.name for p in (summary.song_dir / "exports").glob("*.cho")) if (summary.song_dir / "exports").is_dir() else []

        status = "applied-with-warnings" if (warnings or summary.draft.version_dict is None) else "applied"
        results.append(
            PlanApplyItem(
                song_id=s.song_id,
                title=s.title,
                status=status,
                song_dir=summary.song_dir,
                exports=tuple(cho_exports),
                tab_exports=tuple(tab_exports),
                proposal_path=proposal_path,
                warnings=tuple(warnings),
            )
        )

    return results
