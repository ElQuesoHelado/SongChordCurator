"""Local audio and spoken tutorial transcript ingestion adapter.

Supports:
- Audio files (``.mp3``, ``.wav``, ``.m4a``, ``.ogg``, ``.opus``, ``.flac``)
- Audio track extraction from spoken tutorial videos via ``ffmpeg``
- VTT subtitle transcripts from YouTube or companion ``.vtt`` files
- Optional local free ASR via ``faster-whisper``, ``whisper`` CLI, or
  ``whisper-cli`` (whisper.cpp). Never uses paid APIs; when no local ASR is
  installed, reports an explicit warning and still records metadata/provenance.
"""

from __future__ import annotations

import html
import json
import re
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..sheet import ChordPlacement, is_chord
from .audio_chords import (
    AcousticAnalysis,
    analyze_audio_file,
    decode_audio_to_float32_16k,
    estimate_voicings_for_spoken_chords,
)
from .contract import (
    ExtractedDocument,
    ExtractionResult,
    IngestIssue,
    LineDraft,
    SectionDraft,
)
from .tools import run_tool, tool_path

_VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
_VTT_TIME_RE = re.compile(
    r"(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")

_SPOKEN_SPANISH_ROOTS = {
    "do": "C",
    "re": "D",
    "mi": "E",
    "fa": "F",
    "sol": "G",
    "la": "A",
    "si": "B",
}
_SPOKEN_ES_CHORD_RE = re.compile(
    r"\b(do|re|mi|fa|sol|la|si)\s*"
    r"(sostenido|bemol)?"
    r"\s*(mayor\s*s[eé]ptima|mayor\s*7|maj\s*7|mayor|menor\s*s[eé]ptima|menor\s*7|menor|s[eé]ptima|siete|7|quinta|5|disminuido|aumentado|sus\s*[24]|add\s*9|novena)"
    r"(?:\s+(?:con\s+bajo\s+en|sobre)\s+(do|re|mi|fa|sol|la|si)\s*(sostenido|bemol)?)?\b",
    re.IGNORECASE,
)
# Explicit context cues for bare major chords (e.g. "acorde de Sol", "pasamos a Re").
_SPOKEN_ES_CONTEXT_RE = re.compile(
    r"\b(?:acorde\s+de\s+|ponemos\s+(?:un\s+)?|pasamos\s+a\s+(?:un\s+)?|vamos\s+a\s+(?:un\s+)?)"
    r"(do|re|mi|fa|sol|la|si)(?:\s*(sostenido|bemol))?"
    r"(?:\s+(?:con\s+bajo\s+en|sobre)\s+(do|re|mi|fa|sol|la|si)(?:\s*(sostenido|bemol))?)?\b",
    re.IGNORECASE,
)
# Bare major chord names in a comma/conjunction chord list (e.g. "re 7, sol" or "la menor y do").
# Excludes "la", "mi", "si" which are high-frequency Spanish articles/pronouns/conjunctions.
_SPOKEN_ES_BARE_LIST_RE = re.compile(
    r"(?:,|(?:\by\b)|(?:\bluego\b)|(?:\ba\b))\s*(do|re|fa|sol)\s*(sostenido|bemol)?\b(?=\s*(?:[,.;]|$|\by\b|\bluego\b))",
    re.IGNORECASE,
)
_SPOKEN_EN_CHORD_RE = re.compile(
    r"\b([A-G])\s*(sharp|flat)?\s*(minor\s*seven(?:th)?|minor\s*7|minor|major\s*seven(?:th)?|major\s*7|major|seven(?:th)?\s*sus\s*[24]|seven(?:th)?|power\s*chord|five|5|diminished|augmented|sus\s*[24]|add\s*9)"
    r"(?:\s+(?:over|slash)\s+([A-G])\s*(sharp|flat)?)?\b",
    re.IGNORECASE,
)
# Explicit English context cues for bare major chords (e.g. "back to G", "go to D", "a C chord", "we have C D").
# Case-sensitive on the chord letter so lowercase English "a" (article) never false-triggers.
_SPOKEN_EN_CONTEXT_RE = re.compile(
    r"(?:(?:\b(?:go|back|move|switch|change|down|up)\s+to\s+(?:a\s+|the\s+)?|\b(?:play|strum|hit|on|have|the)\s+(?:a\s+)?)([A-G])(?:\s*(sharp|flat))?(?=\s*(?:[,.;!?]|$|\band\b|\bthen\b|\bchord\b|\bshape\b|\bfor\b|\bto\b|\b[A-G]\b))"
    r"|\b(?:a|an|the)\s+([A-G])(?:\s*(sharp|flat))?\s+(?:chord|shape)\b)"
)
_STRING_CONTEXT_RE = re.compile(
    r"\b(?:cuerda|sexta|cuarta|tercera|segunda|primera|al\s+aire|bajo|bord[oó]n|arpegio|pulgar|hacia\s+(?:abajo|arriba))\b",
    re.IGNORECASE,
)
_STRING_PREP_BEFORE_LA_QUINTA_RE = re.compile(
    r"\b(?:desde|en|de|con|a|hasta|por|sobre|tocar|tocamos|bajamos|subimos|pulsamos|rasgueamos)\s+$",
    re.IGNORECASE,
)
# Explicit inline chord symbols that ASR engines (Whisper) sometimes emit directly (e.g. "Em7", "F#m", "A5", "B7").
# Case-sensitive and requires an accidental or quality/digit so plain words ("A", "I am") never false-trigger.
_SPOKEN_INLINE_SYMBOL_RE = re.compile(
    r"(?<![A-Za-z0-9#])([A-G](?:(?:#|b)(?:maj7|m7|m|7|5|dim|aug|sus[24]|add9)?|(?:maj7|m7|m|7|5|dim|aug|sus[24]|add9))(?:/[A-G][#b]?)?)(?![A-Za-z0-9#])"
)
_VOICING_CUE_RE = re.compile(
    r"\b(?:dedo\s+\d|traste\s+\d|(?:primera|segunda|tercera|cuarta|quinta|sexta|\d+[aª]?)\s+cuerda|fret\s+\d|string\s+\d)\b",
    re.IGNORECASE,
)
_ORDINAL_PATTERN = (
    r"\d+|primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa]|quint[oa]|sext[oa]|s[eé]ptim[oa]|octav[oa]"
    r"|first|second|third|fourth|fifth|sixth|seventh"
)
_CAPO_SPOKEN_RE = re.compile(
    rf"\b(?:(?:cejilla|capo|capotraste)\s+(?:en\s+|on\s+)?(?:el\s+|the\s+)?(?:traste\s+|fret\s+)?({_ORDINAL_PATTERN})"
    rf"|transport(?:o|[oó]|e|amos|ado|ar)\s+(?:en\s+|al\s+|el\s+)?(?:el\s+)?(?:traste\s+)?({_ORDINAL_PATTERN})\s*(?:traste)?"
    rf"|(?:en\s+el\s+)?({_ORDINAL_PATTERN})\s+traste\s+(?:con\s+)?(?:cejilla|capo|transporte))\b",
    re.IGNORECASE,
)
_ORDINAL_MAP = {
    "primer": 1,
    "primero": 1,
    "primera": 1,
    "first": 1,
    "segundo": 2,
    "segunda": 2,
    "second": 2,
    "tercer": 3,
    "tercero": 3,
    "tercera": 3,
    "third": 3,
    "cuarto": 4,
    "cuarta": 4,
    "fourth": 4,
    "quinto": 5,
    "quinta": 5,
    "fifth": 5,
    "sexto": 6,
    "sexta": 6,
    "sixth": 6,
    "séptimo": 7,
    "septimo": 7,
    "séptima": 7,
    "septima": 7,
    "seventh": 7,
    "octavo": 8,
    "octava": 8,
}
_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_MUSICAL_ASR_PROMPTS = {
    "es": (
        "Tutorial de guitarra en español. Acordes: Do mayor, Re mayor, Mi menor, Fa sostenido menor, "
        "Sol mayor, La menor, Si séptima, cejilla, capotraste, traste, rasgueo, arpegio, punteo, "
        "estrofa, estribillo, puente."
    ),
    "en": (
        "Guitar lesson and chord tutorial. Chords: A minor, E minor, C major, G major, D7, F#m, B7, "
        "power chord A5, G5, D5, capo, fret, standard tuning, D standard, verse, chorus, bridge, solo."
    ),
}
_TIME_SPOKEN_RE = re.compile(
    r"\b(3/4|4/4|6/8|2/4|tres\s+cuartos|cuatro\s+cuartos|seis\s+octavos|three\s+four|four\s+four)\b",
    re.IGNORECASE,
)
_TIME_SPOKEN_MAP = {
    "tres cuartos": "3/4",
    "cuatro cuartos": "4/4",
    "seis octavos": "6/8",
    "three four": "3/4",
    "four four": "4/4",
}
_SECTION_CUE_RE = re.compile(
    r"\b(intro(?:ducci[oó]n)?|estrofa|verso|verse|estribillo|coro|chorus|puente|bridge|solo|punteo|rasgueo|outro|final)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TutorialAnalysis:
    chords: tuple[tuple[float, str], ...]
    capo: int | None
    time: str | None
    section_cues: tuple[tuple[float, str], ...]
    notes: tuple[str, ...]
    full_text: str
    voicing_cues: tuple[tuple[float, str], ...] = ()


def _format_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def _parse_vtt_ts(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    h = int(hours[:-1]) if hours else 0
    return h * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000.0


def _strip_word_overlap(prev_text: str, new_text: str) -> str:
    """Remove any suffix-prefix word overlap (len >= 2) from ``new_text``."""

    prev_words = prev_text.split()
    new_words = new_text.split()
    if len(prev_words) < 2 or len(new_words) < 2:
        return new_text
    prev_low = [w.casefold() for w in prev_words]
    new_low = [w.casefold() for w in new_words]
    max_k = min(len(prev_low), len(new_low))
    for k in range(max_k, 1, -1):
        if prev_low[-k:] == new_low[:k]:
            return " ".join(new_words[k:]).strip()
    return new_text


def parse_vtt_subtitles(vtt_text: str) -> list[TranscriptSegment]:
    """Parse WebVTT subtitle cues into rolling-deduplicated :class:`TranscriptSegment`s.

    Handles YouTube auto-generated 2-line scrolling captions and 10ms freeze
    cues without repeating each spoken line 2-3 times.
    """

    segments: list[TranscriptSegment] = []
    emitted_lines_tail: list[str] = []
    lines = vtt_text.splitlines()
    idx = 0
    while idx < len(lines):
        m = _VTT_TIME_RE.search(lines[idx])
        if not m:
            idx += 1
            continue
        start = _parse_vtt_ts(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _parse_vtt_ts(m.group(5), m.group(6), m.group(7), m.group(8))
        idx += 1
        cue_lines: list[str] = []
        while idx < len(lines) and lines[idx] != "":
            clean = html.unescape(_TAG_RE.sub("", lines[idx]))
            clean = " ".join(clean.split()).strip()
            if clean:
                cue_lines.append(clean)
            idx += 1
        if not cue_lines:
            continue

        # Drop leading cue lines already emitted in the immediately preceding rolling cues.
        recent_norm = {ln.casefold() for ln in emitted_lines_tail[-4:]}
        fresh_lines: list[str] = []
        for ln in cue_lines:
            if not fresh_lines and ln.casefold() in recent_norm:
                continue
            fresh_lines.append(ln)
        if not fresh_lines:
            continue

        text = " ".join(fresh_lines).strip()
        if not text:
            continue

        if segments:
            prev = segments[-1]
            prev_cf = prev.text.casefold()
            cur_cf = text.casefold()
            if cur_cf == prev_cf:
                continue
            # Progressive word-by-word reveal of the same cue.
            if cur_cf.startswith(prev_cf + " ") and (start - prev.end) <= 2.0:
                segments[-1] = TranscriptSegment(start=prev.start, end=round(end, 2), text=text)
                emitted_lines_tail.extend(fresh_lines)
                continue
            # Truncated echo of the cue we just emitted.
            if prev_cf.startswith(cur_cf) and (start - prev.end) <= 1.0:
                continue
            trimmed = _strip_word_overlap(prev.text, text)
            if not trimmed:
                continue
            text = trimmed

        segments.append(TranscriptSegment(start=round(start, 2), end=round(end, 2), text=text))
        emitted_lines_tail.extend(fresh_lines)
    return segments


def _spoken_es_match_to_chord(match: re.Match[str]) -> str | None:
    root = _SPOKEN_SPANISH_ROOTS[match.group(1).lower()]
    acc_word = (match.group(2) or "").lower()
    acc = "#" if acc_word == "sostenido" else ("b" if acc_word == "bemol" else "")
    qual_word = " ".join(match.group(3).lower().split())
    if qual_word in {"mayor séptima", "mayor septima", "mayor 7", "maj 7", "maj7"}:
        suffix = "maj7"
    elif qual_word in {"menor séptima", "menor septima", "menor 7"}:
        suffix = "m7"
    elif qual_word == "menor":
        suffix = "m"
    elif qual_word == "mayor":
        suffix = ""
    elif qual_word in {"séptima", "septima", "siete", "7"}:
        suffix = "7"
    elif qual_word in {"quinta", "5"}:
        suffix = "5"
    elif qual_word == "disminuido":
        suffix = "dim"
    elif qual_word == "aumentado":
        suffix = "aug"
    elif qual_word.startswith("sus"):
        suffix = qual_word.replace(" ", "")
    elif qual_word.startswith("add"):
        suffix = qual_word.replace(" ", "")
    elif qual_word == "novena":
        suffix = "9"
    else:
        suffix = ""
    bass = ""
    if match.lastindex and match.lastindex >= 4 and match.group(4):
        b_root = _SPOKEN_SPANISH_ROOTS[match.group(4).lower()]
        b_acc_word = (match.group(5) or "").lower() if match.lastindex >= 5 else ""
        b_acc = "#" if b_acc_word == "sostenido" else ("b" if b_acc_word == "bemol" else "")
        bass = f"/{b_root}{b_acc}"
    chord = f"{root}{acc}{suffix}{bass}"
    return chord if is_chord(chord) else None


def _spoken_en_match_to_chord(match: re.Match[str]) -> str | None:
    root = match.group(1).upper()
    acc_word = (match.group(2) or "").lower()
    acc = "#" if acc_word == "sharp" else ("b" if acc_word == "flat" else "")
    qual_word = " ".join(match.group(3).lower().split())
    if qual_word.startswith("minor seven") or qual_word == "minor 7":
        suffix = "m7"
    elif qual_word == "minor":
        suffix = "m"
    elif qual_word.startswith("major seven") or qual_word == "major 7":
        suffix = "maj7"
    elif qual_word == "major":
        suffix = ""
    elif re.match(r"^seven(?:th)?\s*sus\s*([24])$", qual_word):
        sus_n = re.search(r"([24])$", qual_word).group(1)  # type: ignore[union-attr]
        suffix = f"7sus{sus_n}"
    elif qual_word.startswith("seven"):
        suffix = "7"
    elif qual_word in {"power chord", "five", "5"}:
        suffix = "5"
    elif qual_word == "diminished":
        suffix = "dim"
    elif qual_word == "augmented":
        suffix = "aug"
    elif qual_word.startswith(("sus", "add")):
        suffix = qual_word.replace(" ", "")
    else:
        suffix = ""
    bass = ""
    if match.lastindex and match.lastindex >= 4 and match.group(4):
        b_root = match.group(4).upper()
        b_acc_word = (match.group(5) or "").lower() if match.lastindex >= 5 else ""
        b_acc = "#" if b_acc_word == "sharp" else ("b" if b_acc_word == "flat" else "")
        bass = f"/{b_root}{b_acc}"
    chord = f"{root}{acc}{suffix}{bass}"
    return chord if is_chord(chord) else None


_PC_NAMES_FLAT = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_PC_NAMES_MINOR = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
_FAMILY_TO_PC = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "F": 5, "E#": 5, "F#": 6, "Gb": 6, "G": 7,
    "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
}


def _base_chord_family(chord: str) -> str:
    """Normalize enharmonics and strip 7th/tensions for speech-vs-audio corroboration."""

    head = chord.split("/")[0]
    m = re.match(r"^([A-G][#b]?)(m)?", head)
    if not m:
        return head
    enharmonic = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
    root = enharmonic.get(m.group(1), m.group(1))
    qual = "m" if m.group(2) == "m" else ""
    return f"{root}{qual}"


def _transpose_family(family: str, semitones: int) -> str:
    if semitones == 0:
        return family
    is_minor = family.endswith("m")
    root = family[:-1] if is_minor else family
    pc = _FAMILY_TO_PC.get(root)
    if pc is None:
        return family
    new_pc = (pc + semitones) % 12
    names = _PC_NAMES_MINOR if is_minor else _PC_NAMES_FLAT
    out_root = names[new_pc]
    return _base_chord_family(f"{out_root}{'m' if is_minor else ''}")


def corroborate_spoken_and_acoustic(
    tutorial_info: TutorialAnalysis | None,
    acoustic: AcousticAnalysis | None,
    *,
    capo_semitones: int | None = None,
) -> list[str]:
    """Compare spoken transcript chords against acoustic audio estimates.

    Automatically transposes spoken chord shapes by ``capo`` semitones when a
    capo is declared or detected in ``tutorial_info``, and flags likely
    unmentioned capo / alternate-tuning offsets when raw corroboration is low.
    """

    notes: list[str] = []
    if acoustic is None:
        return notes
    notes.extend(acoustic.notes)
    if tutorial_info is None or not tutorial_info.chords or not acoustic.top_chords:
        return notes

    capo = capo_semitones if capo_semitones is not None else (tutorial_info.capo or 0)
    spoken_unique = list(dict.fromkeys(ch for _, ch in tutorial_info.chords))
    acoustic_families = {_base_chord_family(ch) for ch in acoustic.top_chords}
    shifted_map = {ch: _transpose_family(_base_chord_family(ch), capo) for ch in spoken_unique}
    spoken_families = set(shifted_map.values())

    corroborated = [ch for ch in spoken_unique if shifted_map[ch] in acoustic_families]
    spoken_only = [ch for ch in spoken_unique if shifted_map[ch] not in acoustic_families]
    audio_only = [ch for ch in acoustic.top_chords if _base_chord_family(ch) not in spoken_families]

    if corroborated:
        if capo:
            pairs = ", ".join(f"{ch} (→{shifted_map[ch]})" for ch in corroborated)
            notes.append(
                f"Acordes corroborados (voz + audio, transpuestos +{capo} semitonos por cejilla {capo}): {pairs}."
            )
        else:
            notes.append(f"Acordes corroborados (voz + audio): {', '.join(corroborated)}.")
    if spoken_only:
        notes.append(f"Acordes solo nombrados en voz (verificar en grabación): {', '.join(spoken_only)}.")
    if audio_only:
        notes.append(f"Acordes solo estimados por audio (posible ruido o acordes de paso): {', '.join(audio_only[:6])}.")

    # When no capo was declared and raw corroboration is weak (<50%), probe standard
    # capo/alternate-tuning shifts (-2..+5 semitones) to surface hidden transpositions.
    if capo == 0 and len(spoken_unique) >= 2 and (len(corroborated) / len(spoken_unique)) < 0.5:
        best_delta = 0
        best_hits: list[str] = []
        for delta in (-2, -1, 1, 2, 3, 4, 5):
            hits = [
                ch for ch in spoken_unique
                if _transpose_family(_base_chord_family(ch), delta) in acoustic_families
            ]
            if len(hits) > len(best_hits):
                best_delta = delta
                best_hits = hits
        if (
            best_delta != 0
            and len(best_hits) >= len(corroborated) + 2
            and (len(best_hits) / len(spoken_unique)) >= 0.6
        ):
            sign = f"+{best_delta}" if best_delta > 0 else str(best_delta)
            hint = f"cejilla traste {best_delta}" if best_delta > 0 else f"afinación {abs(best_delta)} semitono(s) abajo"
            notes.append(
                f"Posible {hint} ({sign} semitonos) no declarada: al transponer coinciden "
                f"{len(best_hits)}/{len(spoken_unique)} acordes con el audio ({', '.join(best_hits)})."
            )
    return notes


def parse_tutorial_transcript(segments: list[TranscriptSegment]) -> TutorialAnalysis:
    """Extract spoken chord mentions, section cues, voicings, capo and time signature."""

    chords: list[tuple[float, str]] = []
    section_cues: list[tuple[float, str]] = []
    voicing_cues: list[tuple[float, str]] = []
    capo: int | None = None
    time_sig: str | None = None
    notes: list[str] = []

    for seg in segments:
        # Collect Spanish and English spoken chord mentions in order of appearance.
        found_in_seg: list[tuple[int, str]] = []
        matched_spans: list[tuple[int, int]] = []
        for match in _SPOKEN_ES_CHORD_RE.finditer(seg.text):
            # Guard against "la quinta" referring to the 5th guitar string
            # (e.g. "bajamos desde la quinta", "junto con la quinta", "la quinta al aire",
            # "la sexta, la quinta o la cuarta").
            if match.group(1).lower() == "la" and match.group(3).lower() == "quinta":
                prefix = seg.text[: match.start()]
                if _STRING_CONTEXT_RE.search(seg.text) or _STRING_PREP_BEFORE_LA_QUINTA_RE.search(prefix):
                    continue
            chord = _spoken_es_match_to_chord(match)
            if chord:
                found_in_seg.append((match.start(), chord))
                matched_spans.append((match.start(), match.end()))
        for match in _SPOKEN_ES_CONTEXT_RE.finditer(seg.text):
            start, end = match.start(1), match.end()
            if any(s <= start < e for s, e in matched_spans):
                continue
            root = _SPOKEN_SPANISH_ROOTS[match.group(1).lower()]
            acc_word = (match.group(2) or "").lower()
            acc = "#" if acc_word == "sostenido" else ("b" if acc_word == "bemol" else "")
            bass = ""
            if match.group(3):
                b_root = _SPOKEN_SPANISH_ROOTS[match.group(3).lower()]
                b_acc_word = (match.group(4) or "").lower()
                b_acc = "#" if b_acc_word == "sostenido" else ("b" if b_acc_word == "bemol" else "")
                bass = f"/{b_root}{b_acc}"
            chord = f"{root}{acc}{bass}"
            if is_chord(chord):
                found_in_seg.append((start, chord))
                matched_spans.append((start, end))
        for match in _SPOKEN_EN_CHORD_RE.finditer(seg.text):
            chord = _spoken_en_match_to_chord(match)
            if chord:
                found_in_seg.append((match.start(), chord))
                matched_spans.append((match.start(), match.end()))
        for match in _SPOKEN_EN_CONTEXT_RE.finditer(seg.text):
            g_idx = 1 if match.group(1) else 3
            start, end = match.start(g_idx), match.end(g_idx)
            if any(s <= start < e or s < end <= e for s, e in matched_spans):
                continue
            root = match.group(g_idx)
            # Avoid English "to A ..." unless explicitly followed by "chord"/"shape".
            if root == "A" and g_idx == 1 and not re.match(r"\s+(?:chord|shape)\b", seg.text[end:], re.IGNORECASE):
                continue
            acc_word = (match.group(g_idx + 1) or "").lower()
            acc = "#" if acc_word == "sharp" else ("b" if acc_word == "flat" else "")
            chord = f"{root}{acc}"
            if is_chord(chord):
                found_in_seg.append((start, chord))
                matched_spans.append((start, end))
        for match in _SPOKEN_INLINE_SYMBOL_RE.finditer(seg.text):
            start, end = match.start(1), match.end(1)
            if any(s <= start < e or s < end <= e for s, e in matched_spans):
                continue
            token = match.group(1)
            # Avoid English "I Am" / "6 Am" false positives.
            if token == "Am" and re.search(r"(?:\bI|\d)\s+$", seg.text[:start]):
                continue
            if is_chord(token):
                found_in_seg.append((start, token))
                matched_spans.append((start, end))
        # If this segment already lists chords, also capture bare major chords like ", sol." or "y do".
        if found_in_seg:
            for match in _SPOKEN_ES_BARE_LIST_RE.finditer(seg.text):
                start, end = match.start(1), match.end()
                if any(s <= start < e for s, e in matched_spans):
                    continue
                root = _SPOKEN_SPANISH_ROOTS[match.group(1).lower()]
                acc_word = (match.group(2) or "").lower()
                acc = "#" if acc_word == "sostenido" else ("b" if acc_word == "bemol" else "")
                chord = f"{root}{acc}"
                if is_chord(chord):
                    found_in_seg.append((start, chord))
                    matched_spans.append((start, end))
        found_in_seg.sort(key=lambda item: item[0])
        for _, chord in found_in_seg:
            if not chords or chords[-1][1] != chord:
                chords.append((seg.start, chord))

        if _VOICING_CUE_RE.search(seg.text):
            snippet = seg.text if len(seg.text) <= 120 else seg.text[:117] + "…"
            voicing_cues.append((seg.start, snippet))

        cue_match = _SECTION_CUE_RE.search(seg.text)
        if cue_match:
            cue = cue_match.group(1).lower()
            if not section_cues or section_cues[-1][1] != cue:
                section_cues.append((seg.start, cue))

        if capo is None:
            cm = _CAPO_SPOKEN_RE.search(seg.text)
            if cm:
                val = (cm.group(1) or cm.group(2) or cm.group(3) or "").lower()
                capo = int(val) if val.isdigit() else _ORDINAL_MAP.get(val)
        if time_sig is None:
            tm = _TIME_SPOKEN_RE.search(seg.text)
            if tm:
                raw_t = " ".join(tm.group(1).lower().split())
                time_sig = _TIME_SPOKEN_MAP.get(raw_t, raw_t)

    if chords:
        unique_chords = list(dict.fromkeys(ch for _, ch in chords))
        notes.append(f"Acordes mencionados en transcripción: {', '.join(unique_chords)}.")
        timeline = " · ".join(f"[{_format_ts(ts)}] {ch}" for ts, ch in chords[:30])
        if len(chords) > 30:
            timeline += f" … (+{len(chords) - 30})"
        notes.append(f"Secuencia hablada de acordes: {timeline}")
    if section_cues:
        cues_str = ", ".join(f"[{_format_ts(ts)}] {cue}" for ts, cue in section_cues[:20])
        notes.append(f"Secciones mencionadas en tutorial: {cues_str}.")
    if voicing_cues:
        notes.append(f"Indicaciones de digitación/trastes detectadas: {len(voicing_cues)} segmento(s) (ver transcripción).")
    if capo is not None:
        notes.append(f"Cejilla mencionada en transcripción: traste {capo}.")
    if time_sig is not None:
        notes.append(f"Compás mencionado en transcripción: {time_sig}.")

    full_text = "\n".join(f"[{_format_ts(s.start)}] {s.text}" for s in segments)
    return TutorialAnalysis(
        chords=tuple(chords),
        capo=capo,
        time=time_sig,
        section_cues=tuple(section_cues),
        notes=tuple(notes),
        full_text=full_text,
        voicing_cues=tuple(voicing_cues),
    )


def _probe_audio_metadata(path: Path) -> dict[str, str]:
    if tool_path("ffprobe") is None:
        return {}
    res = run_tool(
        ["ffprobe", "-v", "error", "-show_format", "-of", "json", str(path)],
        timeout=30,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return {}
    try:
        data = json.loads(res.stdout)
    except ValueError:
        return {}
    fmt = data.get("format", {})
    tags = {k.lower(): str(v) for k, v in (fmt.get("tags") or {}).items() if v is not None}
    if fmt.get("duration"):
        tags["duration_s"] = str(round(float(fmt["duration"]), 1))
    return tags


def _load_wav_as_float32(wav_path: Path):
    """Read a 16kHz mono 16-bit PCM WAV into a float32 numpy array (bypasses PyAV)."""

    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _ensure_16k_wav(path: Path, wav_out: Path) -> bool:
    """Convert any audio/video file to 16kHz mono 16-bit PCM WAV via ffmpeg."""

    if tool_path("ffmpeg") is None:
        return False
    res = run_tool(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(wav_out),
        ],
        timeout=300,
        check=False,
    )
    return res.returncode == 0 and wav_out.is_file() and wav_out.stat().st_size > 44


def extract_audio_from_video(video_path: Path, wav_out: Path) -> bool:
    """Extract a 16kHz mono WAV track from a video file for local ASR."""

    return _ensure_16k_wav(video_path, wav_out)


def _get_whisper_model(model_size: str = "small"):
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    cache_key = (model_size, "cpu", "int8")
    model = _WHISPER_MODEL_CACHE.get(cache_key)
    if model is None:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        _WHISPER_MODEL_CACHE[cache_key] = model
    return model


def _run_local_asr(
    path: Path,
    *,
    language: str = "es",
    timeout: int = 1800,
    model_size: str = "small",
    predecoded_samples=None,
) -> tuple[list[TranscriptSegment], list[IngestIssue]]:
    """Run local free ASR if available (faster-whisper, whisper CLI, or whisper-cli)."""

    # 1. Try Python faster_whisper if installed in the active environment.
    try:
        model = _get_whisper_model(model_size)
        audio_input: object = predecoded_samples
        if audio_input is None:
            # Always decode to 16kHz mono PCM WAV via ffmpeg -> numpy float32 so we
            # support every media container and avoid PyAV version incompatibilities.
            audio_input = str(path)
            if path.suffix.lower() == ".wav":
                try:
                    audio_input = _load_wav_as_float32(path)
                except (wave.Error, OSError):
                    audio_input = str(path)
            else:
                with tempfile.TemporaryDirectory(prefix="songs-fw-wav-") as tmp:
                    wav_tmp = Path(tmp) / "audio.wav"
                    if _ensure_16k_wav(path, wav_tmp):
                        audio_input = _load_wav_as_float32(wav_tmp)

        lang_code = language[:2].lower()
        prompt = _MUSICAL_ASR_PROMPTS.get(lang_code, _MUSICAL_ASR_PROMPTS["en"])
        raw_segments, _ = model.transcribe(
            audio_input,
            language=lang_code,
            vad_filter=True,
            initial_prompt=prompt,
        )
        segments = [
            TranscriptSegment(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip())
            for s in raw_segments
            if s.text.strip()
        ]
        return segments, [
            IngestIssue(
                "warning",
                "asr-draft",
                f"transcripción generada con faster-whisper/{model_size} ({len(segments)} segmentos); revisar.",
                path.name,
            )
        ]
    except ImportError:
        pass

    # 2. Try OpenAI whisper CLI.
    if tool_path("whisper") is not None:
        with tempfile.TemporaryDirectory(prefix="songs-asr-") as tmp:
            tmp_dir = Path(tmp)
            run_tool(
                [
                    "whisper",
                    str(path),
                    "--language",
                    language[:2],
                    "--output_format",
                    "vtt",
                    "--output_dir",
                    str(tmp_dir),
                ],
                timeout=timeout,
            )
            vtts = list(tmp_dir.glob("*.vtt"))
            if vtts:
                segments = parse_vtt_subtitles(vtts[0].read_text(encoding="utf-8", errors="replace"))
                return segments, [
                    IngestIssue(
                        "warning",
                        "asr-draft",
                        f"transcripción generada con whisper CLI ({len(segments)} segmentos); revisar.",
                        path.name,
                    )
                ]

    # 3. Try whisper-cli (whisper.cpp).
    if tool_path("whisper-cli") is not None:
        with tempfile.TemporaryDirectory(prefix="songs-whispercpp-") as tmp:
            tmp_dir = Path(tmp)
            out_prefix = tmp_dir / "transcript"
            res = run_tool(
                ["whisper-cli", "-l", language[:2], "-ovtt", "-of", str(out_prefix), "-f", str(path)],
                timeout=timeout,
                check=False,
            )
            vtt_file = tmp_dir / "transcript.vtt"
            if res.returncode == 0 and vtt_file.is_file():
                segments = parse_vtt_subtitles(vtt_file.read_text(encoding="utf-8", errors="replace"))
                return segments, [
                    IngestIssue(
                        "warning",
                        "asr-draft",
                        f"transcripción generada con whisper-cli ({len(segments)} segmentos); revisar.",
                        path.name,
                    )
                ]

    return [], [
        IngestIssue(
            "warning",
            "asr-missing-tool",
            "no hay motor ASR local instalado ('faster-whisper', 'whisper' o 'whisper-cli'). "
            "Se guardó la fuente y sus metadatos; instalá '.venv/bin/pip install -e .[asr]' o agregá subtítulos/texto.",
            path.name,
        )
    ]


def transcribe_media(
    path: Path,
    *,
    language: str = "es",
    timeout: int = 1800,
    model_size: str = "small",
    predecoded_samples=None,
) -> tuple[list[TranscriptSegment], list[IngestIssue]]:
    """Transcribe an audio or video file locally (extracts 16kHz WAV when given video)."""

    path = Path(path)
    if predecoded_samples is not None:
        return _run_local_asr(
            path,
            language=language,
            timeout=timeout,
            model_size=model_size,
            predecoded_samples=predecoded_samples,
        )
    if path.suffix.lower() in _VIDEO_EXTS:
        with tempfile.TemporaryDirectory(prefix="songs-vid-audio-") as tmp:
            wav_path = Path(tmp) / f"{path.stem}.wav"
            if not extract_audio_from_video(path, wav_path):
                return [], [
                    IngestIssue(
                        "warning",
                        "video-audio-extract-failed",
                        "no se pudo extraer la pista de audio del video con ffmpeg (¿sin audio o ffmpeg faltante?).",
                        path.name,
                    )
                ]
            segments, issues = _run_local_asr(
                wav_path, language=language, timeout=timeout, model_size=model_size
            )
            # Re-point issue locations to original video filename.
            fixed = [IngestIssue(i.severity, i.code, i.message, path.name) for i in issues]
            return segments, fixed
    return _run_local_asr(path, language=language, timeout=timeout, model_size=model_size)


def ingest_audio_file(
    path: Path,
    *,
    language: str = "es",
    asr_timeout: int = 1800,
    asr_model: str = "small",
    acoustic_analysis: bool = True,
) -> ExtractionResult:
    tags = _probe_audio_metadata(path)

    # Decode audio at most once and reuse across ASR, acoustic chords and pitch voicings.
    decoded_samples = None
    total_dur = 0.0
    was_truncated = False
    if acoustic_analysis:
        try:
            import numpy  # noqa: F401

            decoded_samples, total_dur, was_truncated, _ = decode_audio_to_float32_16k(
                path, max_duration_s=1800
            )
        except ImportError:
            decoded_samples = None

    segments, issues = transcribe_media(
        path,
        language=language,
        timeout=asr_timeout,
        model_size=asr_model,
        predecoded_samples=decoded_samples if (decoded_samples is not None and not was_truncated) else None,
    )

    title = tags.get("title") or path.stem.replace("_", " ").replace("+", " ").strip()
    artist = tags.get("artist") or tags.get("album_artist")
    notes: list[str] = []
    if tags.get("duration_s"):
        notes.append(f"Duración del audio: {tags['duration_s']} s.")

    sections: list[SectionDraft] = []
    capo: int | None = None
    time_sig: str | None = None
    key_est: str | None = None
    extracted_text: str | None = None
    analysis: TutorialAnalysis | None = None

    if segments:
        analysis = parse_tutorial_transcript(segments)
        notes.extend(analysis.notes)
        capo = analysis.capo
        time_sig = analysis.time
        extracted_text = analysis.full_text
        if analysis.chords:
            placements = tuple(
                ChordPlacement(chord=ch, column=i, before=0, offset=0, token="")
                for i, (_, ch) in enumerate(analysis.chords)
            )
            sections.append(
                SectionDraft(
                    label="Acordes mencionados en audio",
                    kind="instrumental",
                    lines=(LineDraft(text="", chords=placements, timestamp=analysis.chords[0][0]),),
                    instrumental=True,
                )
            )

    acoustic: AcousticAnalysis | None = None
    if acoustic_analysis:
        speech_spans = [(s.start, s.end) for s in segments]
        acoustic = analyze_audio_file(
            path,
            speech_intervals=speech_spans,
            samples=decoded_samples,
            total_duration_s=total_dur,
            truncated=was_truncated,
        )
        if acoustic is not None:
            notes.extend(corroborate_spoken_and_acoustic(analysis, acoustic))
            if analysis is not None and analysis.chords:
                notes.extend(
                    estimate_voicings_for_spoken_chords(
                        path,
                        analysis.chords,
                        samples=decoded_samples,
                        tuning_cents=acoustic.tuning_offset_cents,
                        speech_intervals=speech_spans,
                        acoustic=acoustic,
                        capo=capo or 0,
                    )
                )
            if acoustic.estimated_key and acoustic.key_confidence >= 0.45:
                key_est = acoustic.estimated_key
            if acoustic.warning:
                issues.append(IngestIssue("warning", "audio-acoustic-note", acoustic.warning, path.name))
            # If no spoken chords were detected (e.g. cover/instrumental), build draft from acoustic chords.
            if not sections and acoustic.segments:
                dedup_chords: list[tuple[float, str]] = []
                for seg in acoustic.segments:
                    if not dedup_chords or dedup_chords[-1][1] != seg.chord:
                        dedup_chords.append((seg.start, seg.chord))
                placements = tuple(
                    ChordPlacement(chord=ch, column=i, before=0, offset=0, token="")
                    for i, (_, ch) in enumerate(dedup_chords[:64])
                )
                sections.append(
                    SectionDraft(
                        label="Acordes estimados por audio (borrador acústico)",
                        kind="instrumental",
                        lines=(LineDraft(text="", chords=placements, timestamp=dedup_chords[0][0]),),
                        instrumental=True,
                    )
                )
                issues.append(
                    IngestIssue(
                        "warning",
                        "audio-acoustic-draft",
                        f"acordes estimados por análisis acústico ({len(dedup_chords)} cambios, "
                        f"confianza media {int(acoustic.mean_confidence * 100)}%); revisar o contrastar con referencias.",
                        path.name,
                    )
                )

    if not sections and segments:
        lyric_lines = tuple(LineDraft(text=seg.text, chords=(), timestamp=seg.start) for seg in segments)
        sections.append(SectionDraft(label="Transcripción de audio", kind="verse", lines=lyric_lines))

    doc = ExtractedDocument(
        title=title or None,
        artist=artist,
        key=key_est,
        time=time_sig,
        capo=capo,
        sections=tuple(sections),
        notes=tuple(dict.fromkeys(notes)),
        metadata=tags,
    )
    return ExtractionResult(
        adapter="audio",
        document=doc,
        issues=tuple(issues),
        title=doc.title,
        notes=doc.notes,
        extracted_text=extracted_text,
    )
