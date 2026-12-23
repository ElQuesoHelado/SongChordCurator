"""YouTube and local video ingestion adapter with geometry-aware overlay OCR.

Supports:
1. YouTube URLs via local ``yt-dlp`` (metadata, description link extraction,
   chapters, subtitles/captions if available, and video download).
2. Local video files (``.mp4``, ``.mkv``, ``.webm``, ``.mov``, ``.avi``).
3. On-screen chord/lyric overlay extraction using ``ffmpeg`` + pure-Python
   frame change deduplication + ``tesseract --psm 6 tsv`` bounding-box OCR.
   Zero extra Python packages required inside ``.venv``.
"""

from __future__ import annotations

import json
import re
import tempfile
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from ..sheet import ChordPlacement, is_chord, normalize_latin_chord, parse_section_header
from .audio_chords import AcousticAnalysis, analyze_audio_file, estimate_voicings_for_spoken_chords
from .audio_in import (
    TutorialAnalysis,
    corroborate_spoken_and_acoustic,
    parse_tutorial_transcript,
    parse_vtt_subtitles,
    transcribe_media,
)
from .contract import (
    ExtractedDocument,
    ExtractionResult,
    IngestError,
    IngestIssue,
    LineDraft,
    SectionDraft,
    slugify,
)
from .tools import require_tool, run_tool, tool_path

_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com"}
_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
_VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}


def is_youtube_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in {"http", "https"} and parsed.netloc.lower() in _YOUTUBE_HOSTS


def youtube_video_id(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid or None
    if host in _YOUTUBE_HOSTS:
        qs = urllib.parse.parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
            return parts[1]
    return None


@dataclass(frozen=True)
class OcrWord:
    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def center_x(self) -> float:
        return self.left + self.width / 2.0


@dataclass(frozen=True)
class FrameObservation:
    timestamp: float
    chords: tuple[str, ...]
    paired_lines: tuple[LineDraft, ...]
    raw_lines: tuple[str, ...]


def _format_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def _clean_ocr_chord(token: str) -> str | None:
    cleaned = token.strip(".,;:!?()[]{}|\"'").replace("♯", "#").replace("♭", "b")
    if not cleaned:
        return None
    if is_chord(cleaned):
        return cleaned
    # Common OCR confusions on chord badges: 'Am?' -> 'Am7' only if unambiguous, keep conservative!
    latin = normalize_latin_chord(cleaned)
    if latin is not None and cleaned.lower() not in {"do", "re", "mi", "fa", "la", "si"}:
        return latin
    return None


def parse_ocr_tsv(tsv_text: str) -> list[OcrWord]:
    """Parse ``tesseract ... tsv`` output into positioned :class:`OcrWord` entries."""

    words: list[OcrWord] = []
    lines = tsv_text.splitlines()
    if len(lines) <= 1:
        return words
    for row in lines[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            left = int(cols[6])
            top = int(cols[7])
            width = int(cols[8])
            height = int(cols[9])
            conf = float(cols[10])
        except ValueError:
            continue
        if conf < 0:
            continue
        is_chord_like = _clean_ocr_chord(text) is not None
        if conf < (35.0 if is_chord_like else 50.0):
            continue
        words.append(OcrWord(text=text, left=left, top=top, width=width, height=height, conf=conf))
    return words


def _cluster_visual_lines(words: list[OcrWord]) -> list[list[OcrWord]]:
    if not words:
        return []
    heights = sorted(w.height for w in words if w.height > 0)
    median_h = heights[len(heights) // 2] if heights else 20
    y_tol = max(10.0, median_h * 0.65)
    sorted_words = sorted(words, key=lambda w: (w.top, w.left))
    groups: list[list[OcrWord]] = []
    for word in sorted_words:
        if not groups:
            groups.append([word])
            continue
        last_group = groups[-1]
        avg_top = sum(w.top for w in last_group) / len(last_group)
        if abs(word.top - avg_top) <= y_tol:
            last_group.append(word)
        else:
            groups.append([word])
    for group in groups:
        group.sort(key=lambda w: w.left)
    return groups


def _is_visual_chord_line(group: list[OcrWord]) -> list[tuple[str, OcrWord]] | None:
    chords: list[tuple[str, OcrWord]] = []
    non_chords = 0
    for word in group:
        chord = _clean_ocr_chord(word.text)
        if chord is not None:
            chords.append((chord, word))
        elif word.text not in {"|", "-", "/", "•", "·"}:
            non_chords += 1
    if chords and non_chords == 0:
        return chords
    return None


def _pair_ocr_chord_and_lyric_line(
    chord_words: list[tuple[str, OcrWord]],
    lyric_words: list[OcrWord],
    timestamp: float,
) -> LineDraft:
    tokens = [w.text for w in lyric_words]
    text = " ".join(tokens)
    placements: list[ChordPlacement] = []
    for chord, cword in chord_words:
        cx = float(cword.left)
        best_idx = 0
        best_offset = 0
        best_dist = float("inf")
        for idx, lword in enumerate(lyric_words):
            if lword.width <= 0 or not lword.text:
                continue
            char_w = lword.width / max(len(lword.text), 1)
            for offset in range(len(lword.text) + 1):
                boundary_x = lword.left + offset * char_w
                dist = abs(cx - boundary_x)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
                    best_offset = offset
        placements.append(
            ChordPlacement(
                chord=chord,
                column=cword.left,
                before=best_idx,
                offset=best_offset,
                token=tokens[best_idx],
                x=cx,
                distance=round(best_dist, 2),
            )
        )
    placements.sort(key=lambda p: (p.before, p.offset))
    return LineDraft(text=text, chords=tuple(placements), timestamp=round(timestamp, 2))


_WATERMARK_RE = re.compile(
    r"\b(?:created\s+with|guitar\s*pro|subscribe|patreon|youtube|tempo|bpm|tuning|standard\s+tuning|let\s+ring|palm\s+mute)\b",
    re.IGNORECASE,
)
_TAB_TECH_TOKENS = {"h", "p", "b", "r", "s", "x", "sl", "pm", "nh", "ah", "tr", "vib", "full", "pre", "bend"}
_VOWELS = set("aeiouáéíóúüàèìòùäëïöüAEIOUÁÉÍÓÚÜÀÈÌÒÙÄËÏÖÜ")


def _is_plausible_lyric_line(words: list[OcrWord]) -> bool:
    """Distinguish genuine sung lyrics from beat counts, TAB fret numbers, pick strokes, staff noise, and headings."""

    if not words:
        return False
    text = " ".join(w.text for w in words).strip()
    if len(text) < 6:
        return False
    if parse_section_header(text) is not None:
        return False
    if _WATERMARK_RE.search(text):
        return False

    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return False
    alpha_chars = sum(1 for ch in non_space if ch.isalpha())
    digit_chars = sum(1 for ch in non_space if ch.isdigit())
    if alpha_chars < 6:
        return False
    if (alpha_chars / len(non_space)) < 0.72:
        return False
    if (digit_chars / len(non_space)) > 0.15:
        return False

    # Extract alphabetic word cores and reject TAB markers ("H", "P", "sl"),
    # pick-stroke symbols ("v n v n", "mynm") or OCR repeats ("IIIIIII").
    real_words: list[str] = []
    single_letter_tokens = 0
    for word in words:
        core = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ']", "", word.text)
        if len(core) == 1:
            single_letter_tokens += 1
            continue
        if len(core) < 2:
            continue
        low = core.lower()
        if low in _TAB_TECH_TOKENS:
            continue
        if len(set(low)) == 1 and len(low) >= 3:
            continue
        if any(ch in _VOWELS for ch in core):
            real_words.append(core)

    # Reject pick-stroke / notation rows dominated by single-letter tokens (e.g. "v n v n n v").
    if len(words) >= 3 and (single_letter_tokens / len(words)) > 0.45:
        return False
    if len(real_words) >= 2 and any(len(w) >= 3 for w in real_words):
        return True
    if len(real_words) == 1 and len(real_words[0]) >= 6 and len(words) <= 2:
        return True
    return False


def analyze_ocr_tsv(tsv_text: str, timestamp: float) -> FrameObservation:
    """Turn a single frame's TSV OCR output into chords and/or paired chord-lyric lines."""

    words = parse_ocr_tsv(tsv_text)
    groups = _cluster_visual_lines(words)
    raw_lines = tuple(" ".join(w.text for w in g) for g in groups)

    paired_lines: list[LineDraft] = []
    standalone_chords: list[str] = []
    idx = 0
    while idx < len(groups):
        chord_group = _is_visual_chord_line(groups[idx])
        if chord_group is not None:
            # Pair with the line directly underneath ONLY if it is genuinely plausible lyrics
            # (never beat counts like "1 2 3 4", TAB frets like "11 13 15 H P", or staff noise).
            if idx + 1 < len(groups) and _is_visual_chord_line(groups[idx + 1]) is None:
                next_group = groups[idx + 1]
                c_bottom = max(w.top + w.height for _, w in chord_group)
                l_top = min(w.top for w in next_group)
                avg_h = max(10.0, sum(w.height for w in next_group) / len(next_group))
                if _is_plausible_lyric_line(next_group) and 0 <= (l_top - c_bottom) <= avg_h * 3.0:
                    paired_lines.append(_pair_ocr_chord_and_lyric_line(chord_group, next_group, timestamp))
                    idx += 2
                    continue
            standalone_chords.extend(ch for ch, _ in chord_group)
        idx += 1

    return FrameObservation(
        timestamp=round(timestamp, 2),
        chords=tuple(standalone_chords),
        paired_lines=tuple(paired_lines),
        raw_lines=raw_lines,
    )


def _read_pgm_pixels(path: Path) -> bytes:
    data = path.read_bytes()
    # Binary PGM (P5): magic, width, height, maxval separated by whitespace/comments.
    pos = 0
    tokens = 0
    while tokens < 4 and pos < len(data):
        while pos < len(data) and data[pos] in b" \t\r\n":
            pos += 1
        if pos < len(data) and data[pos : pos + 1] == b"#":
            while pos < len(data) and data[pos : pos + 1] != b"\n":
                pos += 1
            continue
        while pos < len(data) and data[pos] not in b" \t\r\n":
            pos += 1
        tokens += 1
    if pos < len(data) and data[pos] in b" \t\r\n":
        pos += 1
    return data[pos:]


def _frame_changed(prev_pixels: bytes | None, cur_pixels: bytes, threshold: float = 1.8) -> bool:
    if prev_pixels is None or len(prev_pixels) != len(cur_pixels) or not cur_pixels:
        return True
    # Check both global mean diff and per-horizontal-band (top/mid/bottom) diff
    # so subtitle/chord bar changes at the bottom are never missed on static backgrounds.
    n = len(cur_pixels)
    band = max(1, n // 3)
    for start in range(0, n, band):
        end = min(n, start + band)
        bdiff = sum(abs(a - b) for a, b in zip(prev_pixels[start:end], cur_pixels[start:end])) / (end - start)
        if bdiff >= threshold:
            return True
    return False


def _is_dark_frame(gray_pixels: bytes) -> bool:
    if not gray_pixels:
        return False
    return (sum(gray_pixels) / len(gray_pixels)) < 115.0


def _parse_crop_spec(crop: str | None) -> str | None:
    """Turn a preset ('bottom', 'top', 'left', 'right') or 'w:h:x:y' into an ffmpeg crop filter."""

    if not crop or crop.lower() == "full":
        return None
    preset = crop.strip().lower()
    if preset == "bottom":
        return "crop=iw:ih*0.42:0:ih*0.58"
    if preset == "top":
        return "crop=iw:ih*0.42:0:0"
    if preset == "left":
        return "crop=iw*0.45:ih:0:0"
    if preset == "right":
        return "crop=iw*0.45:ih:iw*0.55:0"
    if ":" in crop:
        return f"crop={crop}"
    return None


def extract_video_overlay(
    video_path: Path,
    *,
    interval: float = 2.0,
    language: str = "es",
    max_frames: int = 300,
    crop: str | None = None,
) -> tuple[list[FrameObservation], list[IngestIssue]]:
    """Sample frames from a local video, deduplicate static screens, and run TSV OCR.

    Automatically upscales low-res video frames (2x) and negates dark-background
    frames (white text on dark video -> black text on light background) so
    Tesseract achieves dramatically higher accuracy on real YouTube overlays.
    """

    issues: list[IngestIssue] = []
    if tool_path("ffmpeg") is None:
        return [], [
            IngestIssue(
                "warning",
                "video-ocr-missing-ffmpeg",
                "falta 'ffmpeg' para extraer cuadros del video.",
                video_path.name,
            )
        ]
    if tool_path("tesseract") is None:
        return [], [
            IngestIssue(
                "warning",
                "video-ocr-missing-tesseract",
                "falta 'tesseract' para leer acordes/letra en pantalla (OCR).",
                video_path.name,
            )
        ]

    interval = max(0.5, float(interval))
    fps = 1.0 / interval
    tess_lang = "spa+eng" if language.startswith("es") else "eng"
    crop_filter = _parse_crop_spec(crop)
    observations: list[FrameObservation] = []

    with tempfile.TemporaryDirectory(prefix="songs-video-ocr-") as tmp:
        tmp_dir = Path(tmp)
        frames_dir = tmp_dir / "frames"
        inv_dir = tmp_dir / "inv"
        thumbs_dir = tmp_dir / "thumbs"
        frames_dir.mkdir()
        inv_dir.mkdir()
        thumbs_dir.mkdir()

        crop_prefix = f"{crop_filter}," if crop_filter else ""
        # Single ffmpeg pass: upscaled grayscale PNGs, inverted high-contrast PNGs
        # (for white-on-dark overlays), and 64x36 grayscale PGM thumbnails for change detection.
        run_tool(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"fps={fps:.4f},{crop_prefix}scale=iw*2:ih*2:flags=lanczos,format=gray",
                "-frames:v",
                str(max_frames),
                str(frames_dir / "frame_%05d.png"),
                "-vf",
                f"fps={fps:.4f},{crop_prefix}scale=iw*2:ih*2:flags=lanczos,format=gray,negate",
                "-frames:v",
                str(max_frames),
                str(inv_dir / "inv_%05d.png"),
                "-vf",
                f"fps={fps:.4f},{crop_prefix}scale=64:36,format=gray",
                "-frames:v",
                str(max_frames),
                str(thumbs_dir / "thumb_%05d.pgm"),
            ],
            timeout=600,
        )

        frame_files = sorted(frames_dir.glob("frame_*.png"))
        inv_files = sorted(inv_dir.glob("inv_*.png"))
        thumb_files = sorted(thumbs_dir.glob("thumb_*.pgm"))
        prev_pixels: bytes | None = None

        for idx, frame_file in enumerate(frame_files):
            timestamp = idx * interval
            is_dark = False
            if idx < len(thumb_files):
                pixels = _read_pgm_pixels(thumb_files[idx])
                if not _frame_changed(prev_pixels, pixels):
                    continue
                prev_pixels = pixels
                is_dark = _is_dark_frame(pixels)

            target_img = inv_files[idx] if (is_dark and idx < len(inv_files)) else frame_file
            res = run_tool(
                ["tesseract", str(target_img), "stdout", "-l", tess_lang, "--psm", "6", "tsv"],
                timeout=60,
                check=False,
            )
            obs = analyze_ocr_tsv(res.stdout, timestamp) if res.returncode == 0 else FrameObservation(timestamp, (), (), ())
            # If the inverted dark pass found nothing, fall back to normal polarity.
            if not obs.chords and not obs.paired_lines and target_img != frame_file:
                res2 = run_tool(
                    ["tesseract", str(frame_file), "stdout", "-l", tess_lang, "--psm", "6", "tsv"],
                    timeout=60,
                    check=False,
                )
                if res2.returncode == 0:
                    obs = analyze_ocr_tsv(res2.stdout, timestamp)
            if obs.chords or obs.paired_lines:
                observations.append(obs)

    issues.append(
        IngestIssue(
            "warning",
            "video-ocr-draft",
            f"OCR de overlay ejecutado sobre {len(observations)} cuadro(s) con acordes/letra detectados "
            f"(intervalo {interval:.1f}s). Revisar timeline y alineación antes de publicar.",
            video_path.name,
        )
    )
    return observations, issues


def _build_document_from_observations(
    observations: list[FrameObservation],
    *,
    title: str | None = None,
    artist: str | None = None,
    extra_notes: list[str] | None = None,
    metadata: dict[str, str] | None = None,
    tutorial_info: TutorialAnalysis | None = None,
    acoustic: AcousticAnalysis | None = None,
) -> ExtractedDocument:
    """Deduplicate consecutive OCR observations, spoken tutorial analysis and acoustic estimates."""

    notes = list(extra_notes or [])
    paired_lines: list[LineDraft] = []
    seen_paired: set[tuple[str, tuple[str, ...]]] = set()
    timeline_chords: list[tuple[float, str]] = []

    for obs in observations:
        for line in obs.paired_lines:
            sig = (line.text.casefold(), tuple(c.chord for c in line.chords))
            if sig not in seen_paired:
                seen_paired.add(sig)
                paired_lines.append(line)
        for chord in obs.chords:
            if not timeline_chords or timeline_chords[-1][1] != chord:
                timeline_chords.append((obs.timestamp, chord))

    sections: list[SectionDraft] = []
    if paired_lines:
        sections.append(
            SectionDraft(
                label="Overlay extraído del video",
                kind="verse",
                lines=tuple(paired_lines),
            )
        )
    elif timeline_chords:
        placements = tuple(
            ChordPlacement(chord=ch, column=i, before=0, offset=0, token="")
            for i, (_, ch) in enumerate(timeline_chords)
        )
        sections.append(
            SectionDraft(
                label="Acordes en pantalla (timeline OCR)",
                kind="instrumental",
                lines=(LineDraft(text="", chords=placements, timestamp=timeline_chords[0][0]),),
                instrumental=True,
            )
        )
        timeline_summary = " · ".join(f"[{_format_ts(ts)}] {ch}" for ts, ch in timeline_chords[:40])
        if len(timeline_chords) > 40:
            timeline_summary += f" … (+{len(timeline_chords) - 40} cambios)"
        notes.append(f"Timeline OCR de acordes: {timeline_summary}")

    capo: int | None = None
    time_sig: str | None = None
    key_est: str | None = None
    if tutorial_info is not None:
        capo = tutorial_info.capo
        time_sig = tutorial_info.time
        notes.extend(tutorial_info.notes)
        # If visual OCR found nothing (spoken-only tutorial!), build draft from spoken chords.
        if not sections and tutorial_info.chords:
            placements = tuple(
                ChordPlacement(chord=ch, column=i, before=0, offset=0, token="")
                for i, (_, ch) in enumerate(tutorial_info.chords)
            )
            sections.append(
                SectionDraft(
                    label="Acordes mencionados en tutorial hablado",
                    kind="instrumental",
                    lines=(LineDraft(text="", chords=placements, timestamp=tutorial_info.chords[0][0]),),
                    instrumental=True,
                )
            )

    if acoustic is not None:
        notes.extend(corroborate_spoken_and_acoustic(tutorial_info, acoustic))
        if acoustic.estimated_key and acoustic.key_confidence >= 0.45:
            key_est = acoustic.estimated_key
        # If neither OCR nor spoken chords produced sections, fall back to acoustic chords.
        if not sections and acoustic.segments:
            dedup_ac: list[tuple[float, str]] = []
            for seg in acoustic.segments:
                if not dedup_ac or dedup_ac[-1][1] != seg.chord:
                    dedup_ac.append((seg.start, seg.chord))
            placements = tuple(
                ChordPlacement(chord=ch, column=i, before=0, offset=0, token="")
                for i, (_, ch) in enumerate(dedup_ac[:64])
            )
            sections.append(
                SectionDraft(
                    label="Acordes estimados por audio (borrador acústico)",
                    kind="instrumental",
                    lines=(LineDraft(text="", chords=placements, timestamp=dedup_ac[0][0]),),
                    instrumental=True,
                )
            )

    return ExtractedDocument(
        title=title,
        artist=artist,
        key=key_est,
        time=time_sig,
        capo=capo,
        sections=tuple(sections),
        notes=tuple(dict.fromkeys(notes)),
        metadata=dict(metadata or {}),
    )


def ingest_local_video(
    path: Path,
    *,
    video_ocr: bool = True,
    ocr_interval: float = 2.0,
    ocr_crop: str | None = None,
    language: str = "es",
    asr_fallback: bool = True,
    asr_timeout: int = 1800,
    acoustic_fallback: bool = True,
) -> ExtractionResult:
    observations: list[FrameObservation] = []
    issues: list[IngestIssue] = []
    if video_ocr:
        observations, issues = extract_video_overlay(
            path, interval=ocr_interval, language=language, crop=ocr_crop
        )
    else:
        issues.append(
            IngestIssue(
                "warning",
                "video-ocr-skipped",
                "OCR de video omitido por configuración (--no-ocr).",
                path.name,
            )
        )

    # Spoken tutorial support: check companion .vtt or fall back to audio extraction + local ASR
    # whenever visual OCR found no paired overlay lines (or OCR was disabled for a spoken video).
    tutorial_info: TutorialAnalysis | None = None
    speech_spans: list[tuple[float, float]] = []
    companion_vtt = sorted(path.parent.glob(f"{path.stem}*.vtt"))
    if companion_vtt:
        segments = parse_vtt_subtitles(companion_vtt[0].read_text(encoding="utf-8", errors="replace"))
        if segments:
            speech_spans = [(s.start, s.end) for s in segments]
            tutorial_info = parse_tutorial_transcript(segments)
    elif asr_fallback and (not observations or not any(o.paired_lines for o in observations)):
        segments, asr_issues = transcribe_media(path, language=language, timeout=asr_timeout)
        issues.extend(asr_issues)
        if segments:
            speech_spans = [(s.start, s.end) for s in segments]
            tutorial_info = parse_tutorial_transcript(segments)

    # Acoustic chord & key corroboration when no clean visual overlay was found.
    acoustic: AcousticAnalysis | None = None
    spoken_voicing_notes: list[str] = []
    if acoustic_fallback and (not observations or not any(o.paired_lines for o in observations)):
        acoustic = analyze_audio_file(path, speech_intervals=speech_spans)
        if acoustic is not None and acoustic.warning:
            issues.append(IngestIssue("warning", "audio-acoustic-note", acoustic.warning, path.name))
        if tutorial_info is not None and tutorial_info.chords:
            spoken_voicing_notes = estimate_voicings_for_spoken_chords(path, tutorial_info.chords)

    fallback_title = path.stem.replace("_", " ").replace("+", " ").strip()
    doc = _build_document_from_observations(
        observations,
        title=fallback_title or None,
        extra_notes=spoken_voicing_notes,
        tutorial_info=tutorial_info,
        acoustic=acoustic,
    )
    adapter = "video-spoken" if (not observations and (tutorial_info is not None or acoustic is not None)) else "video-overlay"
    return ExtractionResult(
        adapter=adapter,
        document=doc,
        issues=tuple(issues),
        title=doc.title,
        notes=doc.notes,
        extracted_text=tutorial_info.full_text if tutorial_info else None,
    )


def download_and_ingest_youtube(
    url: str,
    sources_dir: Path,
    *,
    source_id: str | None = None,
    video_ocr: bool = True,
    ocr_interval: float = 2.0,
    ocr_crop: str | None = None,
    language: str = "es",
    timeout: int = 900,
    asr_fallback: bool = True,
    asr_timeout: int = 1800,
) -> tuple[Path, str, ExtractionResult]:
    """Download a YouTube video + metadata/captions into ``sources_dir`` and extract overlay/transcript."""

    require_tool("yt-dlp", "descargar videos y metadatos de YouTube")
    sources_dir.mkdir(parents=True, exist_ok=True)
    vid = youtube_video_id(url) or slugify(url, fallback="youtube")
    base_id = source_id or f"yt-{vid}"

    # 1. Fetch metadata JSON first (fast, always works even without video download).
    info_res = run_tool(
        ["yt-dlp", "--dump-single-json", "--no-playlist", "--no-warnings", url],
        timeout=min(timeout, 120),
    )
    info = json.loads(info_res.stdout)
    meta_path = sources_dir / f"{base_id}.info.json"
    meta_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    title = info.get("title") or vid
    uploader = info.get("uploader") or info.get("channel")
    description = info.get("description") or ""
    duration = info.get("duration")

    notes: list[str] = []
    metadata: dict[str, str] = {"youtube_id": vid}
    if uploader:
        metadata["channel"] = str(uploader)
    if duration:
        metadata["duration_s"] = str(duration)

    desc_links = sorted(set(_URL_RE.findall(description)))
    interesting_links = [
        link
        for link in desc_links
        if any(
            domain in link.lower()
            for domain in ("docs.google.com", "drive.google.com", "cifraclub", "lacuerda", "ultimate-guitar", ".pdf", ".cho")
        )
    ]
    for link in interesting_links:
        notes.append(f"Enlace en descripción del video: {link}")

    chapters = info.get("chapters") or []
    if chapters:
        chapter_str = ", ".join(
            f"{_format_ts(ch.get('start_time', 0))} {ch.get('title', '')}" for ch in chapters[:15]
        )
        notes.append(f"Capítulos del video: {chapter_str}")

    # 2. Download video (capped at 720p for crisp yet lightweight OCR) first so a
    # subtitle HTTP 429 rate-limit never aborts the video download.
    out_template = str(sources_dir / f"{base_id}.%(ext)s")
    dl_cmd = [
        "yt-dlp",
        "--no-playlist",
        "--no-warnings",
        "-f",
        "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        out_template,
        url,
    ]
    issues: list[IngestIssue] = []
    video_file: Path | None = None
    try:
        run_tool(dl_cmd, timeout=timeout)
        for ext in (".mp4", ".mkv", ".webm"):
            candidate = sources_dir / f"{base_id}{ext}"
            if candidate.is_file():
                video_file = candidate
                break
    except IngestError as exc:
        issues.append(
            IngestIssue("warning", "youtube-download-failed", f"no se pudo descargar el video: {exc}", base_id)
        )

    # 2b. Best-effort subtitles fetch (never fails the ingest on 429/missing captions).
    if video_file is not None:
        sub_langs = language if language.startswith("en") else f"{language},en"
        sub_cmd = [
            "yt-dlp",
            "--no-playlist",
            "--no-warnings",
            "--skip-download",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs",
            sub_langs,
            "--sub-format",
            "vtt",
            "-o",
            out_template,
            url,
        ]
        try:
            run_tool(sub_cmd, timeout=60, check=False)
        except IngestError:
            pass

    # 3. Parse VTT subtitles if yt-dlp retrieved any (great for spoken tutorials!).
    vtt_files = sorted(sources_dir.glob(f"{base_id}*.vtt"))
    tutorial_info: TutorialAnalysis | None = None
    speech_spans: list[tuple[float, float]] = []
    if vtt_files:
        segments = parse_vtt_subtitles(vtt_files[0].read_text(encoding="utf-8", errors="replace"))
        if segments:
            speech_spans = [(s.start, s.end) for s in segments]
            tutorial_info = parse_tutorial_transcript(segments)

    # 4. Run overlay OCR if we have the video file.
    observations: list[FrameObservation] = []
    if video_file is not None and video_ocr:
        observations, ocr_issues = extract_video_overlay(
            video_file, interval=ocr_interval, language=language, crop=ocr_crop
        )
        issues.extend(ocr_issues)
    elif not video_ocr:
        issues.append(
            IngestIssue("warning", "video-ocr-skipped", "OCR de video omitido (--no-ocr).", base_id)
        )

    # 5. Spoken-video fallback: when there are no VTT captions AND visual OCR found
    # no chord/lyric overlay (or --no-ocr was used for a spoken tutorial), extract
    # the audio track with ffmpeg and run local ASR automatically.
    no_paired_overlay = not observations or not any(o.paired_lines for o in observations)
    if tutorial_info is None and asr_fallback and video_file is not None and no_paired_overlay:
        segments, asr_issues = transcribe_media(video_file, language=language, timeout=asr_timeout)
        issues.extend(asr_issues)
        if segments:
            speech_spans = [(s.start, s.end) for s in segments]
            tutorial_info = parse_tutorial_transcript(segments)

    # 6. Acoustic pitch/chord corroboration when visual overlay is absent.
    acoustic: AcousticAnalysis | None = None
    if video_file is not None and no_paired_overlay:
        acoustic = analyze_audio_file(video_file, speech_intervals=speech_spans)
        if acoustic is not None and acoustic.warning:
            issues.append(IngestIssue("warning", "audio-acoustic-note", acoustic.warning, base_id))
        if tutorial_info is not None and tutorial_info.chords:
            notes.extend(estimate_voicings_for_spoken_chords(video_file, tutorial_info.chords))

    doc = _build_document_from_observations(
        observations,
        title=title,
        artist=uploader,
        extra_notes=notes,
        metadata=metadata,
        tutorial_info=tutorial_info,
        acoustic=acoustic,
    )
    adapter = "youtube-spoken" if (not observations and (tutorial_info is not None or acoustic is not None)) else "youtube-video"
    saved_path = video_file or meta_path
    return saved_path, "video-youtube", ExtractionResult(
        adapter=adapter,
        document=doc,
        issues=tuple(issues),
        title=doc.title,
        notes=doc.notes,
        extracted_text=tutorial_info.full_text if tutorial_info else None,
    )
