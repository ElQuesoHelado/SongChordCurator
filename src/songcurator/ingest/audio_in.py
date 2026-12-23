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

import json
import re
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

from ..sheet import ChordPlacement, is_chord
from .audio_chords import AcousticAnalysis, analyze_audio_file, estimate_voicings_for_spoken_chords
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
    r"\b([A-G])\s*(sharp|flat)?\s*(minor\s*seven(?:th)?|minor\s*7|minor|major\s*seven(?:th)?|major\s*7|major|seven(?:th)?|power\s*chord|five|5|diminished|augmented|sus\s*[24]|add\s*9)"
    r"(?:\s+(?:over|slash)\s+([A-G])\s*(sharp|flat)?)?\b",
    re.IGNORECASE,
)
_STRING_CONTEXT_RE = re.compile(r"\b(?:cuerda|sexta|cuarta|tercera|segunda|primera)\b", re.IGNORECASE)
_VOICING_CUE_RE = re.compile(
    r"\b(?:dedo\s+\d|traste\s+\d|(?:primera|segunda|tercera|cuarta|quinta|sexta|\d+[aª]?)\s+cuerda|fret\s+\d|string\s+\d)\b",
    re.IGNORECASE,
)
_CAPO_SPOKEN_RE = re.compile(
    r"\b(?:cejilla|capo|capotraste)\s+(?:en\s+|on\s+)?(?:el\s+|the\s+)?(?:traste\s+|fret\s+)?(\d+|primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa]|quint[oa]|first|second|third|fourth|fifth)\b",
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


def parse_vtt_subtitles(vtt_text: str) -> list[TranscriptSegment]:
    """Parse WebVTT subtitle cues into deduplicated :class:`TranscriptSegment`s."""

    segments: list[TranscriptSegment] = []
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
        while idx < len(lines) and lines[idx].strip():
            clean = _TAG_RE.sub("", lines[idx]).strip()
            if clean:
                cue_lines.append(clean)
            idx += 1
        text = " ".join(cue_lines).strip()
        if text and (not segments or segments[-1].text != text):
            segments.append(TranscriptSegment(start=round(start, 2), end=round(end, 2), text=text))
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


def corroborate_spoken_and_acoustic(
    tutorial_info: TutorialAnalysis | None,
    acoustic: AcousticAnalysis | None,
) -> list[str]:
    """Compare spoken transcript chords against acoustic audio estimates."""

    notes: list[str] = []
    if acoustic is None:
        return notes
    notes.extend(acoustic.notes)
    if tutorial_info is None or not tutorial_info.chords or not acoustic.top_chords:
        return notes

    spoken_unique = list(dict.fromkeys(ch for _, ch in tutorial_info.chords))
    acoustic_families = {_base_chord_family(ch) for ch in acoustic.top_chords}
    spoken_families = {_base_chord_family(ch) for ch in spoken_unique}

    corroborated = [ch for ch in spoken_unique if _base_chord_family(ch) in acoustic_families]
    spoken_only = [ch for ch in spoken_unique if _base_chord_family(ch) not in acoustic_families]
    audio_only = [ch for ch in acoustic.top_chords if _base_chord_family(ch) not in spoken_families]

    if corroborated:
        notes.append(f"Acordes corroborados (voz + audio): {', '.join(corroborated)}.")
    if spoken_only:
        notes.append(f"Acordes solo nombrados en voz (verificar en grabación): {', '.join(spoken_only)}.")
    if audio_only:
        notes.append(f"Acordes solo estimados por audio (posible ruido o acordes de paso): {', '.join(audio_only[:6])}.")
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
            # Guard against "la quinta" referring to the 5th guitar string ("la sexta, la quinta o la cuarta").
            if (
                match.group(1).lower() == "la"
                and match.group(3).lower() == "quinta"
                and _STRING_CONTEXT_RE.search(seg.text)
            ):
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
                val = cm.group(1).lower()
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


def _run_local_asr(
    path: Path,
    *,
    language: str = "es",
    timeout: int = 1800,
) -> tuple[list[TranscriptSegment], list[IngestIssue]]:
    """Run local free ASR if available (faster-whisper, whisper CLI, or whisper-cli)."""

    # 1. Try Python faster_whisper if installed in the active environment.
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        # Always decode to 16kHz mono PCM WAV via ffmpeg -> numpy float32 so we
        # support every media container and avoid PyAV version incompatibilities.
        audio_input: object = str(path)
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

        model = WhisperModel("small", device="cpu", compute_type="int8")
        raw_segments, _ = model.transcribe(audio_input, language=language[:2], vad_filter=True)
        segments = [
            TranscriptSegment(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip())
            for s in raw_segments
            if s.text.strip()
        ]
        return segments, [
            IngestIssue(
                "warning",
                "asr-draft",
                f"transcripción generada con faster-whisper ({len(segments)} segmentos); revisar.",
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
) -> tuple[list[TranscriptSegment], list[IngestIssue]]:
    """Transcribe an audio or video file locally (extracts 16kHz WAV when given video)."""

    path = Path(path)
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
            segments, issues = _run_local_asr(wav_path, language=language, timeout=timeout)
            # Re-point issue locations to original video filename.
            fixed = [IngestIssue(i.severity, i.code, i.message, path.name) for i in issues]
            return segments, fixed
    return _run_local_asr(path, language=language, timeout=timeout)


def ingest_audio_file(
    path: Path,
    *,
    language: str = "es",
    asr_timeout: int = 1800,
    acoustic_analysis: bool = True,
) -> ExtractionResult:
    tags = _probe_audio_metadata(path)
    segments, issues = transcribe_media(path, language=language, timeout=asr_timeout)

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
        acoustic = analyze_audio_file(path, speech_intervals=speech_spans)
        if acoustic is not None:
            notes.extend(corroborate_spoken_and_acoustic(analysis, acoustic))
            if analysis is not None and analysis.chords:
                notes.extend(estimate_voicings_for_spoken_chords(path, analysis.chords))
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
