"""Read-only curation evidence reviewer and merge-proposal generator.

Produces human-readable Markdown proposals for:
- Video overlay OCR cleanup (``revisar-overlay``)
- Spoken tutorial / audio transcript evidence (``leer-tutorial-hablado``)
- Multi-source comparison & conflict resolution (``proponer-fusion``)

Rule 4: this module NEVER modifies ``sources/``, ``versions/*.yaml`` or
``exports/*.cho``. It only reads evidence and writes proposals for human
approval.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ingest.contract import document_from_dict, normalize_match_key
from .ingest.tab_search import render_search_markdown, search_tabs
from .model import ModelError, load_song

_NOISE_TITLE_RE = re.compile(
    r"\b(?:tutorial|guitarra|guitar|acordes|chords|cover|versi[oó]n|originales|original|f[aá]cil|paso\s+a\s+paso|lesson|how\s+to\s+play)\b",
    re.IGNORECASE,
)


def clean_reference_query(title: str) -> str:
    """Strip tutorial/cover noise and emojis from a title before searching external chord refs."""

    cleaned = _NOISE_TITLE_RE.sub(" ", title)
    cleaned = re.sub(r"[^\w\sáéíóúÁÉÍÓÚñÑüÜ'-]", " ", cleaned)
    cleaned = re.sub(r"\s+-\s+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")
    return cleaned or title.strip()


@dataclass(frozen=True)
class LoadedEvidence:
    source_id: str
    adapter: str
    kind: str
    layout: str | None
    issues: list[dict[str, str]]
    document: Any


def _load_extracted_dir(song_dir: Path) -> list[LoadedEvidence]:
    extracted_dir = song_dir / "extracted"
    if not extracted_dir.is_dir():
        return []
    result: list[LoadedEvidence] = []
    for json_path in sorted(extracted_dir.glob("*.json")):
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            src = raw.get("source", {})
            doc = document_from_dict(raw.get("document", {}))
        except (OSError, ValueError, KeyError):
            continue
        result.append(
            LoadedEvidence(
                source_id=str(src.get("id") or json_path.stem),
                adapter=str(raw.get("adapter", "unknown")),
                kind=str(src.get("kind", "unknown")),
                layout=src.get("layout"),
                issues=list(raw.get("issues", [])),
                document=doc,
            )
        )
    return result


def _index_doc_lines(doc: Any) -> dict[str, tuple[str, list[str]]]:
    indexed: dict[str, tuple[str, list[str]]] = {}
    for sec in doc.sections:
        if sec.instrumental or sec.kind == "tab":
            continue
        for line in sec.lines:
            if line.text.strip():
                key = normalize_match_key(line.text)
                if not key:
                    continue
                chords = [c.chord for c in line.chords]
                indexed.setdefault(key, (line.text, chords))
    return indexed


def generate_review_proposal(
    song_dir: Path,
    *,
    find_refs: bool = False,
) -> str:
    """Inspect a song directory and return a Markdown curation & merge proposal.

    When ``find_refs=True``, also queries external chord/tab references via
    ``search_tabs`` (respecting ``robots.txt``) and appends ranked candidate
    URLs for human approval.
    """

    song_dir = Path(song_dir)
    song = load_song(song_dir)
    evidences = _load_extracted_dir(song_dir)

    lines: list[str] = [
        f"# Propuesta de revisión y fusión — {song.title} (`{song.id}`)",
        "",
        "> Este documento es solo una **propuesta de curación**. No modifica `sources/`, `versions/*.yaml` ni `exports/*.cho`. "
        "Toda decisión musical o de tablatura requiere aprobación humana.",
        "",
    ]

    # 1. Source & evidence inventory.
    lines.append("## 1. Inventario de fuentes y evidencia")
    lines.append("")
    lines.append("| Fuente | Tipo | Layout | Roles | Evidencia `extracted/` |")
    lines.append("|---|---|---|---|---|")
    ev_by_id = {ev.source_id: ev for ev in evidences}
    for src in song.sources:
        ev = ev_by_id.get(src.id)
        ev_label = f"`{ev.adapter}` ({len(ev.document.lines)} líneas, {len(ev.issues)} avisos)" if ev else "_sin extraer_"
        lines.append(
            f"| `{src.id}` | {src.kind} | {src.layout or '—'} | {', '.join(src.roles)} | {ev_label} |"
        )
    lines.append("")

    # 2. Video overlay OCR evidence (revisar-overlay).
    video_evs = [ev for ev in evidences if ev.adapter in {"youtube-video", "video-overlay"}]
    if video_evs:
        lines.append("## 2. Revisión de overlay de video (`revisar-overlay`)")
        lines.append("")
        for ev in video_evs:
            lines.append(f"### Fuente `{ev.source_id}`")
            lines.append("")
            for note in ev.document.notes:
                lines.append(f"- {note}")
            for sec in ev.document.sections:
                lines.append(f"- Sección `{sec.label}` ({sec.kind}): {len(sec.lines)} línea(s)")
                for ln in sec.lines[:20]:
                    ts = f"[{int(ln.timestamp // 60):02d}:{int(ln.timestamp % 60):02d}] " if ln.timestamp is not None else ""
                    ch = " ".join(c.chord for c in ln.chords)
                    text_part = f" — «{ln.text}»" if ln.text else ""
                    lines.append(f"  - {ts}`{ch}`{text_part}")
            lines.append("")

    # 3. Spoken tutorial / audio + acoustic evidence (leer-tutorial-hablado).
    audio_evs = [
        ev
        for ev in evidences
        if ev.adapter in {"audio", "video-spoken", "youtube-spoken"}
        or any("transcripción" in n.lower() or "por audio" in n.lower() for n in ev.document.notes)
    ]
    if audio_evs:
        lines.append("## 3. Evidencia hablada y análisis acústico (`leer-tutorial-hablado`)")
        lines.append("")
        for ev in audio_evs:
            lines.append(f"### Fuente `{ev.source_id}` (`{ev.adapter}`)")
            lines.append("")
            if ev.document.key:
                lines.append(f"- Tonalidad estimada: **{ev.document.key}**")
            if ev.document.capo is not None:
                lines.append(f"- Cejilla detectada: traste **{ev.document.capo}**")
            if ev.document.time:
                lines.append(f"- Compás detectado: **{ev.document.time}**")
            for note in ev.document.notes:
                lines.append(f"- {note}")
            for issue in ev.issues:
                lines.append(f"- Aviso (`{issue.get('code')}`): {issue.get('message')}")
            transcript_file = song_dir / "extracted" / f"{ev.source_id}.transcript.txt"
            if transcript_file.is_file():
                lines.append(f"- Transcripción completa guardada en `extracted/{transcript_file.name}`.")
            lines.append("")
        clean_q = clean_reference_query(song.title)
        artist_flag = f' --artist "{song.artist}"' if song.artist else ""
        lines.append(
            f"> **Recomendación de contraste:** cruzar lo hablado/acústico con una referencia externa usando "
            f"`songs search-tabs \"{clean_q}\"{artist_flag}` (o `songs review {song_dir} --find-refs`)."
        )
        lines.append("")

    if find_refs:
        clean_q = clean_reference_query(song.title)
        ref_report = search_tabs(clean_q, artist=song.artist or song.composer, kind="chords", limit=8)
        lines.append("## 3b. Referencias externas sugeridas (`--find-refs`)")
        lines.append("")
        lines.append(render_search_markdown(ref_report))
        lines.append("")

    # 4. Cross-source comparison and merge proposal (proponer-fusion).
    lines.append("## 4. Comparación entre fuentes y propuesta de fusión (`proponer-fusion`)")
    lines.append("")
    if len(evidences) < 2:
        lines.append("_Solo hay una fuente con evidencia extraída (`extracted/*.json`). Sumá otra con `songs add-source` para comparar conflictos._")
        lines.append("")
    else:
        # Compare metadata across sources.
        meta_fields = ("key", "time", "capo")
        meta_diffs: list[str] = []
        for field in meta_fields:
            vals = {ev.source_id: getattr(ev.document, field) for ev in evidences if getattr(ev.document, field) is not None}
            if len(set(vals.values())) > 1:
                detail = ", ".join(f"`{sid}`={val}" for sid, val in vals.items())
                meta_diffs.append(f"- Discrepancia en `{field}`: {detail}")
        if meta_diffs:
            lines.append("**Discrepancias de metadatos**")
            lines.append("")
            lines.extend(meta_diffs)
            lines.append("")

        # Pairwise line-by-line chord comparison.
        indexed_all = [(ev.source_id, _index_doc_lines(ev.document)) for ev in evidences]
        all_keys: list[str] = []
        for _, idx_map in indexed_all:
            for k in idx_map:
                if k not in all_keys:
                    all_keys.append(k)

        conflicts_found: list[str] = []
        for norm_key in all_keys:
            present = [(sid, idx_map[norm_key]) for sid, idx_map in indexed_all if norm_key in idx_map]
            if len(present) < 2:
                continue
            chord_seqs = {tuple(chords) for _, (_, chords) in present if chords}
            if len(chord_seqs) > 1:
                sample_text = present[0][1][0]
                detail = " vs ".join(f"`{sid}`: `{' '.join(chords) or '—'}`" for sid, (_, chords) in present)
                conflicts_found.append(f"- «{sample_text}»: {detail}")

        if conflicts_found:
            lines.append("**Conflictos armónicos detectados (candidatos a variantes en `versions/*.yaml`)**")
            lines.append("")
            lines.extend(conflicts_found)
            lines.append("")
            lines.append(
                "_Sugerencia:_ conservar ambos acordes como variantes de la misma versión "
                "(como `sol`/`do` en Ódiame) en vez de duplicar la canción."
            )
            lines.append("")
        else:
            lines.append("No se detectaron conflictos de acordes entre líneas coincidentes de las fuentes extraídas.")
            lines.append("")

    # 5. Open review items in canonical versions.
    lines.append("## 5. Pendientes abiertos en versiones canónicas")
    lines.append("")
    if not song.versions:
        lines.append("- [ ] La canción aún no tiene versión canónica en `versions/`.")
    else:
        for version in song.versions:
            lines.append(f"### Versión `{version.id}` (alignment: `{version.alignment}`)")
            lines.append("")
            if version.alignment != "strict":
                lines.append("- [ ] Revisar advertencias y pasar `alignment: strict` antes de publicar a Campfire.")
            if version.review:
                for item in version.review:
                    lines.append(f"- [ ] {item}")
            else:
                lines.append("- Sin pendientes registrados en `review`.")
            lines.append("")

    return "\n".join(lines)
