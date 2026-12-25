"""Multi-source reconciliation and canonical YAML draft builder.

Combines one or more heterogeneous :class:`SourceExtraction` instances (plain
text, Markdown, ChordPro, DOCX, PDF, web, YouTube/video OCR, audio/tutorial)
into a canonical ``song.yaml`` + ``versions/<id>.yaml`` draft while preserving
full provenance, flagging cross-source conflicts in ``review``, and never
silently hiding parser/OCR warnings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..chordpro import INSTRUMENTAL_SECTION_KINDS
from ..sheet import is_chord
from .contract import (
    ExtractedDocument,
    LineDraft,
    SectionDraft,
    SourceExtraction,
    normalize_match_key,
    slugify,
)

_TOKEN_RE = re.compile(r"\S+")
_LANGUAGE_LABELS = {
    "es": "Español",
    "en": "English",
    "pt": "Português",
    "fr": "Français",
    "it": "Italiano",
    "ru": "Русский",
    "de": "Deutsch",
}


@dataclass(frozen=True)
class ReconciledDraft:
    song_dict: dict[str, Any]
    version_dict: dict[str, Any] | None
    primary_source_id: str | None
    conflicts: tuple[str, ...]
    review_items: tuple[str, ...]


_SPOKEN_OR_AUDIO_ADAPTERS = {"audio", "youtube-spoken", "video-spoken"}
_VIDEO_ADAPTERS = {"youtube-video", "video-overlay"}
_LOWER_PRIORITY_ADAPTERS = _SPOKEN_OR_AUDIO_ADAPTERS | _VIDEO_ADAPTERS | {"pdf-score", "guitar-pro"}


def _score_extraction(ext: SourceExtraction) -> int:
    doc = ext.document
    vocal_chord_lines = sum(
        1
        for sec in doc.sections
        if not sec.instrumental and sec.kind != "tab"
        for line in sec.lines
        if line.text.strip() and line.chords
    )
    inst_chords = sum(
        len(line.chords)
        for sec in doc.sections
        if sec.instrumental
        for line in sec.lines
    )
    tab_lines = sum(len(sec.tab) for sec in doc.sections)
    lyric_only_lines = sum(
        1
        for sec in doc.sections
        if not sec.instrumental and sec.kind != "tab"
        for line in sec.lines
        if line.text.strip() and not line.chords
    )

    score = vocal_chord_lines * 100 + inst_chords * 8 + tab_lines * 2 + lyric_only_lines
    if ext.adapter not in _LOWER_PRIORITY_ADAPTERS and vocal_chord_lines > 0:
        # Text/Markdown/ChordPro/DOCX sheets with vocal lyrics+chords always outrank
        # audio estimates, spoken tutorials, video overlays and score PDFs.
        score += 100_000
    elif ext.adapter in {"pdf-score", "guitar-pro"} and (inst_chords > 0 or tab_lines > 0):
        # A real score/tab PDF or Guitar Pro file always outranks acoustic audio / spoken estimates.
        score += 25_000 if ext.adapter == "guitar-pro" else 20_000
    if ext.adapter in _LOWER_PRIORITY_ADAPTERS:
        score -= 40
    if any(issue.code in {"video-ocr-draft", "pdf-ocr-used", "asr-draft"} for issue in ext.issues):
        score -= 25
    score -= len(ext.warnings) * 3
    return score


def _sanitize_lyric(text: str) -> str:
    """Keep lyrics faithful while stripping stray chord brackets if any leaked."""

    cleaned = text.rstrip()
    if cleaned.lstrip().startswith("{"):
        cleaned = cleaned.lstrip("{").strip()
    cleaned = cleaned.replace("[", "(").replace("]", ")")
    return cleaned


def _section_signature(section: SectionDraft) -> tuple[Any, ...]:
    return (
        section.kind,
        section.instrumental,
        section.tab,
        tuple(
            (
                line.text.rstrip(),
                tuple((c.chord, c.before, c.offset) for c in line.chords),
            )
            for line in section.lines
        ),
    )


def _index_lines_by_text(doc: ExtractedDocument) -> dict[str, list[LineDraft]]:
    index: dict[str, list[LineDraft]] = {}
    for sec in doc.sections:
        if sec.instrumental or sec.kind == "tab":
            continue
        for line in sec.lines:
            if line.text.strip() and line.chords:
                key = normalize_match_key(line.text)
                if key:
                    index.setdefault(key, []).append(line)
    return index


def _compare_sources(
    primary: SourceExtraction,
    secondaries: list[SourceExtraction],
) -> tuple[list[str], list[str], dict[str, list[tuple[str, list[str]]]]]:
    """Compare secondary sources against primary, returning conflicts, notes, and line chord diffs."""

    conflicts: list[str] = []
    notes: list[str] = []
    # Map normalized lyric text -> list of (source_id, [chord1, chord2, ...])
    alt_chords_by_line: dict[str, list[tuple[str, list[str]]]] = {}

    pdoc = primary.document
    p_lines = _index_lines_by_text(pdoc)

    for sec_ext in secondaries:
        sdoc = sec_ext.document
        sid = sec_ext.source.id
        if pdoc.capo is not None and sdoc.capo is not None and pdoc.capo != sdoc.capo:
            conflicts.append(
                f"Cejilla distinta entre '{primary.source.id}' (traste {pdoc.capo}) y '{sid}' (traste {sdoc.capo})."
            )
        if pdoc.key and sdoc.key and pdoc.key != sdoc.key:
            conflicts.append(
                f"Tonalidad distinta entre '{primary.source.id}' ({pdoc.key}) y '{sid}' ({sdoc.key})."
            )

        s_lines = _index_lines_by_text(sdoc)
        for norm_text, p_candidates in p_lines.items():
            s_candidates = s_lines.get(norm_text)
            if not s_candidates:
                continue
            p_chords = [c.chord for c in p_candidates[0].chords]
            s_chords = [c.chord for c in s_candidates[0].chords]
            if p_chords != s_chords:
                alt_chords_by_line.setdefault(norm_text, []).append((sid, s_chords))
                sample = p_candidates[0].text
                conflicts.append(
                    f"Conflicto de acordes en «{sample}»: '{primary.source.id}' usa "
                    f"{' '.join(p_chords)} vs '{sid}' usa {' '.join(s_chords)}."
                )

        if sdoc.notes:
            for note in sdoc.notes[:5]:
                notes.append(f"[{sid}] {note}")

    return conflicts, notes, alt_chords_by_line


def _dedup_positions(
    placements: tuple[Any, ...],
    tokens: list[str],
    review_items: list[str],
    line_text: str,
) -> list[tuple[str, int, int]]:
    """Convert ChordPlacements to unique, monotonic (chord, before, offset) triples."""

    entries: list[tuple[str, int, int]] = []
    for p in placements:
        if not is_chord(p.chord):
            continue
        before = max(0, min(p.before, len(tokens) - 1))
        offset = max(0, min(p.offset, len(tokens[before])))
        entries.append((p.chord, before, offset))

    entries.sort(key=lambda item: (item[1], item[2]))
    resolved: list[tuple[str, int, int]] = []
    used: set[tuple[int, int]] = set()
    for chord, before, offset in entries:
        pos = (before, offset)
        if pos not in used:
            used.add(pos)
            resolved.append((chord, before, offset))
            continue
        # Try nudging forward by 1 char within the line so canonical validation
        # stays structurally valid, and ALWAYS record a review item.
        placed = False
        b, o = before, offset
        while b < len(tokens):
            if o < len(tokens[b]):
                o += 1
            else:
                b += 1
                o = 0
                if b >= len(tokens):
                    break
            if (b, o) not in used:
                used.add((b, o))
                resolved.append((chord, b, o))
                review_items.append(
                    f"Dos acordes compartían posición en «{line_text}»; '{chord}' se desplazó provisionalmente. Revisar."
                )
                placed = True
                break
        if not placed:
            review_items.append(
                f"No hubo espacio para ubicar '{chord}' en «{line_text}» sin colisión; omitido en el borrador."
            )
    return resolved


def reconcile_extractions(
    extractions: list[SourceExtraction],
    *,
    song_id: str,
    title: str | None = None,
    artist: str | None = None,
    composer: str | None = None,
    version_id: str = "principal",
    version_label: str = "Borrador inicial",
    language: str = "es",
) -> ReconciledDraft:
    """Reconcile one or more extracted sources into canonical YAML dictionaries."""

    if not extractions:
        raise ValueError("se necesita al menos una fuente extraída para reconciliar")

    ranked = sorted(extractions, key=_score_extraction, reverse=True)
    primary = ranked[0]
    secondaries = ranked[1:]

    # Fuse metadata preferring explicit CLI overrides, then primary, then secondaries.
    def first_non_empty(attr: str) -> Any:
        for ext in ranked:
            val = getattr(ext.document, attr, None)
            if val is not None and val != "":
                return val
        return None

    resolved_title = title or first_non_empty("title") or song_id.replace("-", " ").title()
    resolved_artist = artist or first_non_empty("artist")
    resolved_composer = composer or first_non_empty("composer")
    resolved_key = first_non_empty("key")
    resolved_time = first_non_empty("time")
    resolved_tempo = first_non_empty("tempo")
    resolved_capo = first_non_empty("capo")

    conflicts, secondary_notes, alt_chords_by_line = _compare_sources(primary, secondaries)

    review_items: list[str] = list(conflicts)
    for ext in extractions:
        for issue in ext.issues:
            review_items.append(f"[{ext.source.id}] {issue.message}")

    # Build source entries for song.yaml.
    sources_yaml: list[dict[str, Any]] = []
    for ext in extractions:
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
        sources_yaml.append(entry)

    # Combine sections: take primary sections; if primary is lyrics-only and a secondary
    # has chords/tabs, append the secondary's instrumental/tab sections as evidence.
    # Always collect tab sections from ALL secondary sources even when primary has chords.
    raw_sections: list[SectionDraft] = list(primary.document.sections)
    existing_sigs = {_section_signature(sec) for sec in raw_sections}
    if not primary.document.has_chords:
        for sec_ext in secondaries:
            if sec_ext.document.has_chords or sec_ext.document.has_tabs:
                for sec in sec_ext.document.sections:
                    if sec.instrumental or sec.kind == "tab" or any(l.chords for l in sec.lines):
                        sig = _section_signature(sec)
                        if sig not in existing_sigs:
                            raw_sections.append(sec)
                            existing_sigs.add(sig)
                review_items.append(
                    f"La fuente '{primary.source.id}' solo aportó letra y '{sec_ext.source.id}' aportó acordes/tabs; "
                    "alinear manualmente antes de publicar."
                )
                break

    for sec_ext in secondaries:
        for sec in sec_ext.document.sections:
            if sec.kind == "tab" and sec.tab:
                sig = _section_signature(sec)
                if sig not in existing_sigs:
                    raw_sections.append(sec)
                    existing_sigs.add(sig)
                    review_items.append(
                        f"Se incorporó la tablatura '{sec.label}' desde la fuente secundaria '{sec_ext.source.id}'."
                    )

    # Filter out vocal sections that have zero chords at all when building a playable chart.
    has_any_chords_or_tabs = any(
        sec.tab or any(line.chords for line in sec.lines) for sec in raw_sections
    )

    song_notes = list(primary.document.notes)
    song_notes.extend(secondary_notes)
    song_notes = list(dict.fromkeys(song_notes))

    if not has_any_chords_or_tabs:
        song_dict: dict[str, Any] = {
            "schema": 1,
            "id": song_id,
            "title": resolved_title,
        }
        if resolved_artist:
            song_dict["artist"] = resolved_artist
        if resolved_composer:
            song_dict["composer"] = resolved_composer
        song_dict["notes"] = song_notes or [
            "Ingestión parcial sin acordes detectados; agregar una fuente de acordes o curar la versión manualmente."
        ]
        song_dict["sources"] = sources_yaml
        song_dict["versions"] = []
        return ReconciledDraft(
            song_dict=song_dict,
            version_dict=None,
            primary_source_id=primary.source.id,
            conflicts=tuple(conflicts),
            review_items=tuple(dict.fromkeys(review_items)),
        )

    # Check if any secondary source provides clean chord-for-chord variant alternatives.
    variant_sources: list[str] = []
    for norm_text, alt_list in alt_chords_by_line.items():
        for sid, s_chords in alt_list:
            if sid not in variant_sources:
                # Only auto-create variant when every conflicting line has the exact same chord count.
                p_match = _index_lines_by_text(primary.document).get(norm_text)
                if p_match and len(p_match[0].chords) == len(s_chords):
                    variant_sources.append(sid)

    default_variant = "principal"
    variants_yaml: dict[str, dict[str, Any]] = {
        default_variant: {
            "label": f"Fuente {primary.source.id}",
            "description": f"Acordes tomados de '{primary.source.id}'.",
        }
    }
    for sid in variant_sources:
        vkey = slugify(sid, fallback="alternativa", max_length=24)
        if vkey == default_variant:
            vkey = f"{vkey}-alt"
        variants_yaml[vkey] = {
            "label": f"Variante {sid}",
            "description": f"Alternativa armónica detectada en '{sid}' (revisar conflictos).",
        }
    sid_to_variant = {
        sid: (slugify(sid, fallback="alternativa", max_length=24) if slugify(sid, fallback="alternativa", max_length=24) != default_variant else f"{slugify(sid, fallback='alternativa', max_length=24)}-alt")
        for sid in variant_sources
    }

    sections_yaml: dict[str, dict[str, Any]] = {}
    order_yaml: list[dict[str, Any]] = []
    sig_to_sec_id: dict[tuple[Any, ...], str] = {}
    used_sec_ids: set[str] = set()
    event_counter = 0

    for sec_idx, sec in enumerate(raw_sections, start=1):
        # Skip vocal sections that have neither chords nor tabs.
        sec_has_chords = any(line.chords for line in sec.lines)
        if not sec.tab and not sec_has_chords:
            review_items.append(
                f"Se omitió la sección sin acordes '{sec.label}' del borrador canónico; revisar si requiere armonía."
            )
            continue

        sig = _section_signature(sec)
        if sig in sig_to_sec_id:
            existing_id = sig_to_sec_id[sig]
            if order_yaml and order_yaml[-1]["section"] == existing_id:
                order_yaml[-1]["repeat"] = order_yaml[-1].get("repeat", 1) + sec.repeat
            else:
                entry = {"section": existing_id}
                if sec.repeat > 1:
                    entry["repeat"] = sec.repeat
                order_yaml.append(entry)
            continue

        base_sec_id = slugify(sec.label, fallback=f"seccion-{sec_idx}", max_length=30).replace("-", "_")
        sec_id = base_sec_id
        suffix = 2
        while sec_id in used_sec_ids:
            sec_id = f"{base_sec_id}_{suffix}"
            suffix += 1
        used_sec_ids.add(sec_id)
        sig_to_sec_id[sig] = sec_id

        if sec.kind == "tab" and sec.tab:
            sections_yaml[sec_id] = {
                "label": sec.label,
                "kind": "tab",
                "chords": [],
                "tab": list(sec.tab),
            }
        elif sec.instrumental or all(not line.text.strip() for line in sec.lines):
            kind = sec.kind if sec.kind in INSTRUMENTAL_SECTION_KINDS else "instrumental"
            chords_yaml: list[dict[str, Any]] = []
            for line in sec.lines:
                for placement in line.chords:
                    if not is_chord(placement.chord):
                        continue
                    event_counter += 1
                    ev_id = f"{sec_id}-c{event_counter}"
                    chord_map = {vkey: placement.chord for vkey in variants_yaml}
                    chords_yaml.append({"id": ev_id, "chords": chord_map})
            if not chords_yaml:
                continue
            sections_yaml[sec_id] = {
                "label": sec.label,
                "kind": kind,
                "chords": chords_yaml,
            }
        else:
            kind = sec.kind if sec.kind in {"verse", "chorus", "bridge", "pre_chorus", "intro", "outro", "solo", "instrumental"} else "verse"
            chords_yaml = []
            lyrics_yaml: list[dict[str, Any]] = []
            for line in sec.lines:
                text = _sanitize_lyric(line.text)
                tokens = [m.group(0) for m in _TOKEN_RE.finditer(text)]
                if not tokens:
                    continue
                resolved = _dedup_positions(line.chords, tokens, review_items, text)
                norm = normalize_match_key(text)
                alt_entries = alt_chords_by_line.get(norm, [])
                anchors_yaml: list[dict[str, Any]] = []
                for pos_idx, (chord, before, offset) in enumerate(resolved):
                    event_counter += 1
                    ev_id = f"{sec_id}-e{event_counter}"
                    chord_map = {default_variant: chord}
                    for vkey in variants_yaml:
                        if vkey != default_variant:
                            chord_map[vkey] = chord
                    for sid, alt_seq in alt_entries:
                        vkey = sid_to_variant.get(sid)
                        if vkey and len(alt_seq) == len(resolved) and is_chord(alt_seq[pos_idx]):
                            chord_map[vkey] = alt_seq[pos_idx]
                    chords_yaml.append({"id": ev_id, "chords": chord_map})
                    anchors_yaml.append({"event": ev_id, "before": before, "offset": offset})
                lyrics_yaml.append({"text": text, "anchors": anchors_yaml})
            if not chords_yaml or not lyrics_yaml:
                continue
            sections_yaml[sec_id] = {
                "label": sec.label,
                "kind": kind,
                "chords": chords_yaml,
                "lyrics": {language: lyrics_yaml},
            }

        order_entry: dict[str, Any] = {"section": sec_id}
        if sec.repeat > 1:
            order_entry["repeat"] = sec.repeat
        order_yaml.append(order_entry)

    # Choose strict vs advisory alignment policy honestly:
    # strict when primary is a clean text/markdown/chordpro/docx sheet with vocal lyrics, 0 warnings and no conflicts;
    # advisory when OCR/ASR/score/GP warnings, missing vocal lyrics, or cross-source conflicts require human curation first.
    has_vocal_lyrics = any("lyrics" in sec for sec in sections_yaml.values())
    primary_has_issues = (
        bool(primary.issues)
        or bool(conflicts)
        or not has_vocal_lyrics
        or primary.adapter
        in {
            "youtube-video",
            "youtube-spoken",
            "video-overlay",
            "video-spoken",
            "audio",
            "pdf-score",
            "guitar-pro",
        }
    )
    alignment_mode = "advisory" if primary_has_issues else "strict"
    version_notes = [
        f"Borrador generado automáticamente desde '{primary.source.id}' (adaptador: {primary.adapter}).",
    ]
    if alignment_mode == "advisory":
        version_notes.append(
            "alignment en modo advisory porque la ingesta registró avisos o conflictos entre fuentes; "
            "revisar los pendientes y pasar a 'strict' al confirmar."
        )
    if not review_items:
        review_items.append("Verificar alineación visual y auditiva en Campfire.")

    # Collect valid Campfire {define: ...} chord diagrams extracted from Guitar Pro / score sources.
    collected_defines: list[str] = []
    seen_define_chords: set[str] = set()
    for ext in ranked:
        raw_defs = ext.document.metadata.get("defines", "")
        for spec in raw_defs.splitlines():
            cleaned_spec = " ".join(spec.split())
            if not cleaned_spec:
                continue
            cname = cleaned_spec.split(None, 1)[0]
            if cname not in seen_define_chords:
                seen_define_chords.add(cname)
                collected_defines.append(cleaned_spec)

    lang_label = _LANGUAGE_LABELS.get(language, language.upper())
    version_dict: dict[str, Any] = {
        "song_id": song_id,
        "id": version_id,
        "label": version_label,
        "key": resolved_key,
        "time": resolved_time,
        "tempo": resolved_tempo,
        "capo": resolved_capo,
        "default_variant": default_variant,
        "alignment": alignment_mode,
        **({"defines": collected_defines} if collected_defines else {}),
        "variants": variants_yaml,
        "lyric_tracks": {language: {"label": lang_label}},
        "sections": sections_yaml,
        "order": order_yaml,
        "sources": [ext.source.id for ext in extractions],
        "notes": version_notes,
        "review": list(dict.fromkeys(review_items)),
    }
    # Clean out None optional metadata keys for tidy YAML.
    for opt_key in ("key", "time", "tempo", "capo"):
        if version_dict[opt_key] is None:
            del version_dict[opt_key]

    song_dict = {
        "schema": 1,
        "id": song_id,
        "title": resolved_title,
    }
    if resolved_artist:
        song_dict["artist"] = resolved_artist
    if resolved_composer:
        song_dict["composer"] = resolved_composer
    song_dict["notes"] = song_notes
    song_dict["sources"] = sources_yaml
    song_dict["versions"] = [{"id": version_id, "file": f"versions/{version_id}.yaml"}]

    return ReconciledDraft(
        song_dict=song_dict,
        version_dict=version_dict,
        primary_source_id=primary.source.id,
        conflicts=tuple(conflicts),
        review_items=tuple(dict.fromkeys(review_items)),
    )
