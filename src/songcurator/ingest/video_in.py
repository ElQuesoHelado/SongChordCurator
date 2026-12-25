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

import concurrent.futures
import difflib
import json
import os
import re
import tempfile
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from ..metrics import ARIAL
from ..sheet import ChordPlacement, is_chord, normalize_latin_chord, parse_section_header
from .audio_chords import (
    AcousticAnalysis,
    analyze_audio_file,
    decode_audio_to_float32_16k,
    estimate_voicings_for_spoken_chords,
)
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
    normalize_match_key,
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


_TUNING_LOW_TO_HIGH = ("E", "A", "D", "G", "B", "E")
_TUNING_HIGH_TO_LOW = ("E", "B", "G", "D", "A", "E")
_STRING_LABEL_TOKENS = {"e", "E", "A", "D", "G", "B"}
_VALID_STRING_LABEL_RUNS: frozenset[tuple[str, ...]] = frozenset(
    seq[start:end]
    for seq in (_TUNING_LOW_TO_HIGH, _TUNING_HIGH_TO_LOW)
    for start in range(len(seq))
    for end in range(start + 4, len(seq) + 1)
)


def _as_string_label(text: str) -> str | None:
    cleaned = text.strip(".,;:!?()[]{}|\"'").strip()
    if cleaned in _STRING_LABEL_TOKENS:
        return cleaned.upper()
    return None


def _is_string_label_sequence(labels: list[str]) -> bool:
    return tuple(labels) in _VALID_STRING_LABEL_RUNS


def _strip_vertical_string_labels(words: list[OcrWord], *, x_tol: int = 25) -> list[OcrWord]:
    """Exclude vertical guitar-diagram string labels (e/B/G/D/A/E or E/A/D/G/B/e)."""

    if len(words) < 4:
        return words

    candidates: list[tuple[int, str, OcrWord]] = []
    for idx, word in enumerate(words):
        label = _as_string_label(word.text)
        if label is not None:
            candidates.append((idx, label, word))
    if len(candidates) < 4:
        return words

    heights = sorted(w.height for w in words if w.height > 0)
    median_h = heights[len(heights) // 2] if heights else 20
    min_y_step = max(4.0, median_h * 0.35)
    max_y_gap = max(180.0, median_h * 8.0)

    candidates.sort(key=lambda item: (item[2].left, item[2].top))
    columns: list[list[tuple[int, str, OcrWord]]] = []
    for item in candidates:
        placed = False
        for col in columns:
            avg_left = sum(entry[2].left for entry in col) / len(col)
            if abs(item[2].left - avg_left) <= x_tol:
                col.append(item)
                placed = True
                break
        if not placed:
            columns.append([item])

    excluded_indices: set[int] = set()
    for col in columns:
        if len(col) < 4:
            continue
        col.sort(key=lambda item: (item[2].top, item[2].left))
        stacks: list[list[tuple[int, str, OcrWord]]] = [[col[0]]]
        for entry in col[1:]:
            dy = entry[2].top - stacks[-1][-1][2].top
            if min_y_step <= dy <= max_y_gap:
                stacks[-1].append(entry)
            elif dy < min_y_step:
                # Ignore duplicate baseline collisions inside the same row.
                continue
            else:
                stacks.append([entry])

        for stack in stacks:
            if len(stack) < 4:
                continue
            labels = [entry[1] for entry in stack]
            n = len(labels)
            for start in range(n - 3):
                for end in range(n, start + 3, -1):
                    if _is_string_label_sequence(labels[start:end]):
                        for entry in stack[start:end]:
                            excluded_indices.add(entry[0])
                        break

    if not excluded_indices:
        return words
    return [word for idx, word in enumerate(words) if idx not in excluded_indices]


def _is_visual_chord_line(group: list[OcrWord]) -> list[tuple[str, OcrWord]] | None:
    chords: list[tuple[str, OcrWord]] = []
    non_chords = 0
    content_tokens: list[str] = []
    for word in group:
        if word.text in {"|", "-", "/", "•", "·"}:
            continue
        content_tokens.append(word.text)
        chord = _clean_ocr_chord(word.text)
        if chord is not None:
            chords.append((chord, word))
        else:
            non_chords += 1
    if not chords or non_chords != 0:
        return None
    labels = [_as_string_label(tok) for tok in content_tokens]
    if len(labels) >= 4 and all(lbl is not None for lbl in labels):
        if _is_string_label_sequence([lbl for lbl in labels if lbl is not None]):
            return None
    return chords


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
            em_positions = ARIAL.positions(lword.text)
            total_em = em_positions[-1]
            for offset in range(len(lword.text) + 1):
                if total_em > 1e-9:
                    frac = em_positions[offset] / total_em
                else:
                    frac = offset / max(len(lword.text), 1)
                boundary_x = lword.left + frac * lword.width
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
    r"\b(?:created\s+with|guitar\s*pro|subscribe|suscr[ií]bete|patreon|youtube|tempo|bpm|"
    r"tuning|standard\s+tuning|let\s+ring|palm\s+mute|busca\s+al\s+final|dale\s+like|siguiente\s+v[ií]deo)\b",
    re.IGNORECASE,
)
_DIAGRAM_MUTE_PREFIX_RE = re.compile(r"^(?:[xXoO0]\s+){2,}")
_OCR_NOISE_TOKEN_RE = re.compile(r"^[\W_]+$")
_TAB_TECH_TOKENS = {"h", "p", "b", "r", "s", "x", "sl", "pm", "nh", "ah", "tr", "vib", "full", "pre", "bend"}
_VOWELS = set("aeiouáéíóúüàèìòùäëïöüAEIOUÁÉÍÓÚÜÀÈÌÒÙÄËÏÖÜ")
_SECTION_SEP_RE = re.compile(r"\s*[-–—/|·•]+\s*")


def _clean_ocr_lyric_words(words: list[OcrWord]) -> list[OcrWord]:
    """Strip stray OCR punctuation/edge artifacts without touching real lyric words."""

    cleaned = [w for w in words if not _OCR_NOISE_TOKEN_RE.match(w.text)]
    # Drop trailing single-letter OCR border artifacts (e.g. "... loco U" or "... loco - j").
    while len(cleaned) >= 2 and len(cleaned[-1].text) == 1 and cleaned[-1].text.lower() not in {"a", "y", "o", "e", "i", "u"}:
        cleaned.pop()
    if len(cleaned) >= 2 and cleaned[-1].text in {"U", "I", "l"} and cleaned[-1].conf < 85.0:
        cleaned.pop()
    return cleaned or words


def _is_compound_section_header(text: str) -> bool:
    parts = [p.strip() for p in _SECTION_SEP_RE.split(text) if p.strip()]
    if len(parts) < 2:
        return False
    return all(parse_section_header(part) is not None for part in parts)


def _is_plausible_lyric_line(words: list[OcrWord]) -> bool:
    """Distinguish genuine sung lyrics from beat counts, TAB fret numbers, pick strokes, staff noise, and headings."""

    if not words:
        return False
    text = " ".join(w.text for w in words).strip()
    if len(text) < 6:
        return False
    if parse_section_header(text) is not None or _is_compound_section_header(text):
        return False
    if _WATERMARK_RE.search(text) or _DIAGRAM_MUTE_PREFIX_RE.match(text):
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


def analyze_ocr_words(words: list[OcrWord], timestamp: float) -> FrameObservation:
    """Turn a list of positioned :class:`OcrWord` boxes into chords and/or paired chord-lyric lines."""

    words = _strip_vertical_string_labels(words)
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
                    clean_lyrics = _clean_ocr_lyric_words(next_group)
                    l_left = min(w.left for w in clean_lyrics)
                    l_right = max(w.right for w in clean_lyrics)
                    h_margin = max(120.0, avg_h * 5.0)
                    aligned_chords = [
                        (ch, cw)
                        for ch, cw in chord_group
                        if (l_left - h_margin) <= cw.left <= (l_right + h_margin)
                    ]
                    if aligned_chords:
                        paired_lines.append(_pair_ocr_chord_and_lyric_line(aligned_chords, clean_lyrics, timestamp))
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


def analyze_ocr_tsv(tsv_text: str, timestamp: float) -> FrameObservation:
    """Turn a single frame's TSV OCR output into chords and/or paired chord-lyric lines."""

    return analyze_ocr_words(parse_ocr_tsv(tsv_text), timestamp)


def _rapidocr_results_to_words(detections) -> list[OcrWord]:
    """Convert RapidOCR polygon detections ``[(box, text, score), ...]`` into :class:`OcrWord`s."""

    words: list[OcrWord] = []
    if not detections:
        return words
    for item in detections:
        if len(item) < 3:
            continue
        box, raw_text, score = item[0], str(item[1]).strip(), float(item[2])
        if not raw_text:
            continue
        conf = score * 100.0 if score <= 1.0 else score
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        left = int(round(min(xs)))
        top = int(round(min(ys)))
        width = max(1, int(round(max(xs) - min(xs))))
        height = max(1, int(round(max(ys) - min(ys))))
        tokens = raw_text.split()
        if len(tokens) == 1:
            is_ch = _clean_ocr_chord(tokens[0]) is not None
            if conf >= (35.0 if is_ch else 50.0):
                words.append(OcrWord(text=tokens[0], left=left, top=top, width=width, height=height, conf=conf))
            continue
        # Distribute multi-word RapidOCR line box proportionally across its tokens using ARIAL metrics.
        em_total = max(1e-6, ARIAL.prefix_width(raw_text))
        cursor = 0
        for tok in tokens:
            pos = raw_text.find(tok, cursor)
            if pos < 0:
                continue
            cursor = pos + len(tok)
            is_ch = _clean_ocr_chord(tok) is not None
            if conf < (35.0 if is_ch else 50.0):
                continue
            x0 = left + int(round((ARIAL.prefix_width(raw_text[:pos]) / em_total) * width))
            x1 = left + int(round((ARIAL.prefix_width(raw_text[:cursor]) / em_total) * width))
            words.append(OcrWord(text=tok, left=x0, top=top, width=max(1, x1 - x0), height=height, conf=conf))
    return words


_PGM_INVERT_TABLE = bytes(255 - i for i in range(256))


def _split_pgm(data: bytes) -> tuple[bytes, bytes]:
    """Split a binary PGM (P5) buffer into ``(header_bytes, pixel_bytes)``."""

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
    return data[:pos], data[pos:]


def _read_pgm_pixels(path: Path) -> bytes:
    _, pixels = _split_pgm(path.read_bytes())
    return pixels


def _invert_pgm_file(src: Path, dst: Path) -> Path:
    header, pixels = _split_pgm(src.read_bytes())
    dst.write_bytes(header + pixels.translate(_PGM_INVERT_TABLE))
    return dst


def _enhance_pgm_contrast(pixels: bytes, *, invert: bool = False) -> bytes:
    """Apply percentile contrast stretching on low-contrast grayscale frames (pure stdlib LUT)."""

    if not pixels:
        return pixels
    if invert:
        pixels = pixels.translate(_PGM_INVERT_TABLE)
    # Build 256-bin histogram quickly on a strided sample (~16k pixels max).
    step = max(1, len(pixels) // 16384)
    sample = pixels[::step]
    hist = [0] * 256
    for b in sample:
        hist[b] += 1
    total = len(sample)
    lo_target = max(1, int(total * 0.02))
    hi_target = max(1, int(total * 0.98))
    acc = 0
    p_lo = 0
    for v, c in enumerate(hist):
        acc += c
        if acc >= lo_target:
            p_lo = v
            break
    acc = 0
    p_hi = 255
    for v, c in enumerate(hist):
        acc += c
        if acc >= hi_target:
            p_hi = v
            break
    span = p_hi - p_lo
    # Only stretch when the image actually suffers from compressed contrast (span < 185).
    if span < 12 or span >= 185:
        return pixels
    lut = bytes(
        0 if v <= p_lo else (255 if v >= p_hi else int(round((v - p_lo) * 255.0 / span)))
        for v in range(256)
    )
    return pixels.translate(lut)


def _prepare_pgm_for_ocr(src: Path, dst: Path, *, invert: bool = False) -> Path:
    header, pixels = _split_pgm(src.read_bytes())
    enhanced = _enhance_pgm_contrast(pixels, invert=invert)
    if not invert and enhanced is pixels:
        return src
    dst.write_bytes(header + enhanced)
    return dst


_RAPIDOCR_ENGINE = None


def _get_rapidocr_engine():
    global _RAPIDOCR_ENGINE
    if _RAPIDOCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        _RAPIDOCR_ENGINE = RapidOCR()
    return _RAPIDOCR_ENGINE


def _resolve_ocr_engine(requested: str) -> str | None:
    req = (requested or "auto").strip().lower()
    has_tess = tool_path("tesseract") is not None
    has_rapid = False
    try:
        __import__("rapidocr_onnxruntime")
        has_rapid = True
    except ImportError:
        has_rapid = False

    if req == "rapidocr":
        return "rapidocr" if has_rapid else ("tesseract" if has_tess else None)
    if req == "tesseract":
        return "tesseract" if has_tess else ("rapidocr" if has_rapid else None)
    # "auto": prefer RapidOCR neural detector when installed, else Tesseract.
    if has_rapid:
        return "rapidocr"
    return "tesseract" if has_tess else None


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


def _ocr_single_frame(
    frame_file: Path,
    timestamp: float,
    is_dark: bool,
    tess_lang: str,
    inv_dir: Path,
    *,
    engine: str = "tesseract",
) -> FrameObservation:
    if engine == "rapidocr":
        ocr = _get_rapidocr_engine()
        target_img = _prepare_pgm_for_ocr(frame_file, inv_dir / f"prep_{frame_file.name}", invert=is_dark)
        detections, _ = ocr(str(target_img))
        obs = analyze_ocr_words(_rapidocr_results_to_words(detections), timestamp)
        if not obs.chords and not obs.paired_lines and is_dark:
            det2, _ = ocr(str(frame_file))
            obs = analyze_ocr_words(_rapidocr_results_to_words(det2), timestamp)
        return obs

    target_img = _prepare_pgm_for_ocr(frame_file, inv_dir / f"prep_{frame_file.name}", invert=is_dark)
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
    return obs


def extract_video_overlay(
    video_path: Path,
    *,
    interval: float = 2.0,
    language: str = "es",
    max_frames: int = 900,
    crop: str | None = None,
    ocr_engine: str = "auto",
) -> tuple[list[FrameObservation], list[IngestIssue]]:
    """Sample frames from a local video in 2 passes: deduplicate thumbnails first, then parallel OCR.

    Pass 1 extracts lightweight 64x36 grayscale PGM thumbnails and identifies
    only frames where screen content changed. Pass 2 extracts only those
    changed frames at 2x lanczos grayscale PGM, applies adaptive contrast
    enhancement + dark-frame inversion, and runs RapidOCR (if installed) or
    Tesseract concurrently across CPU workers.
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
    active_engine = _resolve_ocr_engine(ocr_engine)
    if active_engine is None:
        return [], [
            IngestIssue(
                "warning",
                "video-ocr-missing-tesseract",
                "falta motor OCR local ('tesseract' o 'rapidocr-onnxruntime') para leer acordes/letra en pantalla.",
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
        # Pass 1: tiny 64x36 grayscale PGM thumbnails only (fast, minimal disk I/O).
        run_tool(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"fps={fps:.4f},{crop_prefix}scale=64:36,format=gray",
                "-frames:v",
                str(max_frames + 1),
                str(thumbs_dir / "thumb_%05d.pgm"),
            ],
            timeout=300,
        )

        thumb_files = sorted(thumbs_dir.glob("thumb_*.pgm"))
        if len(thumb_files) > max_frames:
            thumb_files = thumb_files[:max_frames]
            issues.append(
                IngestIssue(
                    "warning",
                    "video-ocr-truncated",
                    f"OCR acotado a los primeros {max_frames} cuadros (~{int(max_frames * interval // 60)} min); "
                    "aumentá --ocr-interval si el video es más largo.",
                    video_path.name,
                )
            )

        changed: list[tuple[int, float, bool]] = []
        prev_pixels: bytes | None = None
        for idx, thumb in enumerate(thumb_files):
            pixels = _read_pgm_pixels(thumb)
            if not _frame_changed(prev_pixels, pixels):
                continue
            prev_pixels = pixels
            changed.append((idx, idx * interval, _is_dark_frame(pixels)))

        # Pass 2: extract ONLY the changed frames as uncompressed 2x grayscale PGMs.
        ocr_jobs: list[tuple[Path, float, bool]] = []
        batch_size = 80
        for b_idx in range(0, len(changed), batch_size):
            batch = changed[b_idx : b_idx + batch_size]
            select_expr = "+".join(f"eq(n\\,{f_idx})" for f_idx, _, _ in batch)
            batch_dir = frames_dir / f"b{b_idx:04d}"
            batch_dir.mkdir()
            run_tool(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(video_path),
                    "-vf",
                    f"fps={fps:.4f},select={select_expr},{crop_prefix}scale=iw*2:ih*2:flags=lanczos,format=gray",
                    "-fps_mode",
                    "passthrough",
                    str(batch_dir / "sel_%05d.pgm"),
                ],
                timeout=600,
            )
            extracted = sorted(batch_dir.glob("sel_*.pgm"))
            for frame_file, (_, ts, is_dark) in zip(extracted, batch):
                ocr_jobs.append((frame_file, ts, is_dark))

        if ocr_jobs:
            max_workers = 1 if active_engine == "rapidocr" else max(1, min(4, os.cpu_count() or 2, len(ocr_jobs)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [
                    pool.submit(
                        _ocr_single_frame,
                        frame_file,
                        ts,
                        is_dark,
                        tess_lang,
                        inv_dir,
                        engine=active_engine,
                    )
                    for frame_file, ts, is_dark in ocr_jobs
                ]
                for fut in futures:
                    obs = fut.result()
                    if obs.chords or obs.paired_lines:
                        observations.append(obs)
            observations.sort(key=lambda o: o.timestamp)

    issues.append(
        IngestIssue(
            "warning",
            "video-ocr-draft",
            f"OCR ({active_engine}) ejecutado sobre {len(observations)} cuadro(s) con acordes/letra detectados "
            f"({len(changed)} cuadros distintos de {len(thumb_files)} muestreados, intervalo {interval:.1f}s). "
            "Revisar timeline y alineación antes de publicar.",
            video_path.name,
        )
    )
    return observations, issues


def _lines_are_ocr_duplicates(
    prev_line: LineDraft,
    cur_line: LineDraft,
    *,
    time_window_s: float = 18.0,
) -> bool:
    """Return True if two OCR paired lines represent the same on-screen lyric."""

    prev_key = normalize_match_key(prev_line.text)
    cur_key = normalize_match_key(cur_line.text)
    if not prev_key or not cur_key:
        return False
    if prev_key == cur_key:
        prev_chords = tuple(c.chord for c in prev_line.chords)
        cur_chords = tuple(c.chord for c in cur_line.chords)
        if prev_chords == cur_chords:
            return True
    if prev_line.timestamp is not None and cur_line.timestamp is not None:
        if abs(cur_line.timestamp - prev_line.timestamp) > time_window_s:
            return False
    if prev_key == cur_key:
        return True
    shorter, longer = (prev_key, cur_key) if len(prev_key) <= len(cur_key) else (cur_key, prev_key)
    if len(shorter) >= 6 and (longer.startswith(shorter) or shorter in longer):
        return True
    return difflib.SequenceMatcher(None, prev_key, cur_key).ratio() >= 0.82


def _pick_better_ocr_line(existing: LineDraft, candidate: LineDraft) -> LineDraft:
    """Keep the more complete OCR reading while preserving the earliest appearance timestamp."""

    ex_key = normalize_match_key(existing.text)
    cand_key = normalize_match_key(candidate.text)
    ex_rank = (len(ex_key), len(existing.chords), len(existing.text))
    cand_rank = (len(cand_key), len(candidate.chords), len(candidate.text))
    chosen = candidate if cand_rank > ex_rank else existing
    earliest_ts = existing.timestamp
    if earliest_ts is None or (candidate.timestamp is not None and candidate.timestamp < earliest_ts):
        earliest_ts = candidate.timestamp
    if chosen.timestamp == earliest_ts:
        return chosen
    return LineDraft(
        text=chosen.text,
        chords=chosen.chords,
        timestamp=earliest_ts,
        source_line=chosen.source_line,
    )


def _merge_ocr_paired_lines(observations: list[FrameObservation]) -> list[LineDraft]:
    """Apply temporal fuzzy consensus to collapse partial/jittery OCR duplicates."""

    merged: list[LineDraft] = []
    seen_exact: set[tuple[str, tuple[str, ...]]] = set()

    for obs in observations:
        for line in obs.paired_lines:
            key = normalize_match_key(line.text)
            sig = (key, tuple(c.chord for c in line.chords))

            # First check recent window for partial/fuzzy OCR variants of the same line.
            matched_idx: int | None = None
            start_check = max(0, len(merged) - 4)
            for idx in range(len(merged) - 1, start_check - 1, -1):
                if _lines_are_ocr_duplicates(merged[idx], line):
                    matched_idx = idx
                    break

            if matched_idx is not None:
                merged[matched_idx] = _pick_better_ocr_line(merged[matched_idx], line)
                updated = merged[matched_idx]
                seen_exact.add((normalize_match_key(updated.text), tuple(c.chord for c in updated.chords)))
                continue

            if sig in seen_exact:
                continue
            seen_exact.add(sig)
            merged.append(line)
    return merged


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
    paired_lines = _merge_ocr_paired_lines(observations)
    timeline_chords: list[tuple[float, str]] = []

    for obs in observations:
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


def _decode_video_audio_once(video_path: Path):
    """Decode a video's audio track once into 16 kHz mono float32 samples if numpy is available."""

    try:
        import numpy  # noqa: F401
    except ImportError:
        return None, 0.0, False
    samples, total_dur, truncated, err = decode_audio_to_float32_16k(video_path, max_duration_s=1800)
    if err is not None:
        return None, total_dur, truncated
    return samples, total_dur, truncated


def _select_preferred_vtt(vtt_files: list[Path], language: str) -> Path | None:
    """Prefer the VTT file matching ``language`` (e.g. ``.es.vtt``) over auto-translated fallbacks."""

    if not vtt_files:
        return None
    lang = language[:2].lower()
    for f in vtt_files:
        name = f.name.lower()
        if f".{lang}." in name or name.endswith(f".{lang}.vtt") or f".{lang}-" in name:
            return f
    return vtt_files[0]


def ingest_local_video(
    path: Path,
    *,
    video_ocr: bool = True,
    ocr_interval: float = 2.0,
    ocr_crop: str | None = None,
    ocr_engine: str = "auto",
    language: str = "es",
    asr_fallback: bool = True,
    asr_timeout: int = 1800,
    asr_model: str = "small",
    acoustic_fallback: bool = True,
) -> ExtractionResult:
    observations: list[FrameObservation] = []
    issues: list[IngestIssue] = []
    if video_ocr:
        observations, issues = extract_video_overlay(
            path, interval=ocr_interval, language=language, crop=ocr_crop, ocr_engine=ocr_engine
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
    no_paired_overlay = not observations or not any(o.paired_lines for o in observations)
    tutorial_info: TutorialAnalysis | None = None
    speech_spans: list[tuple[float, float]] = []
    companion_vtt = _select_preferred_vtt(sorted(path.parent.glob(f"{path.stem}*.vtt")), language)

    # Decode audio once and share across ASR, acoustic chords and pitch voicings.
    decoded_samples = None
    total_dur = 0.0
    was_truncated = False
    if no_paired_overlay and (acoustic_fallback or (asr_fallback and companion_vtt is None)):
        decoded_samples, total_dur, was_truncated = _decode_video_audio_once(path)

    if companion_vtt is not None:
        segments = parse_vtt_subtitles(companion_vtt.read_text(encoding="utf-8", errors="replace"))
        if segments:
            speech_spans = [(s.start, s.end) for s in segments]
            tutorial_info = parse_tutorial_transcript(segments)
    elif asr_fallback and no_paired_overlay:
        segments, asr_issues = transcribe_media(
            path,
            language=language,
            timeout=asr_timeout,
            model_size=asr_model,
            predecoded_samples=decoded_samples if (decoded_samples is not None and not was_truncated) else None,
        )
        issues.extend(asr_issues)
        if segments:
            speech_spans = [(s.start, s.end) for s in segments]
            tutorial_info = parse_tutorial_transcript(segments)

    # Acoustic chord & key corroboration when no clean visual overlay was found.
    acoustic: AcousticAnalysis | None = None
    spoken_voicing_notes: list[str] = []
    if acoustic_fallback and no_paired_overlay:
        acoustic = analyze_audio_file(
            path,
            speech_intervals=speech_spans,
            samples=decoded_samples,
            total_duration_s=total_dur,
            truncated=was_truncated,
        )
        if acoustic is not None and acoustic.warning:
            issues.append(IngestIssue("warning", "audio-acoustic-note", acoustic.warning, path.name))
        if tutorial_info is not None and tutorial_info.chords:
            spoken_voicing_notes = estimate_voicings_for_spoken_chords(
                path,
                tutorial_info.chords,
                samples=decoded_samples,
                tuning_cents=acoustic.tuning_offset_cents if acoustic is not None else 0.0,
                speech_intervals=speech_spans,
                acoustic=acoustic,
                capo=tutorial_info.capo or 0,
            )

    fallback_title = path.stem.replace("_", " ").replace("+", " ").strip()
    doc = _build_document_from_observations(
        observations,
        title=fallback_title or None,
        extra_notes=spoken_voicing_notes,
        tutorial_info=tutorial_info,
        acoustic=acoustic,
    )
    adapter = "video-spoken" if (not observations and (tutorial_info is not None or acoustic is not None)) else "video-overlay"
    if (adapter == "video-spoken" or tutorial_info is not None or (acoustic is not None and acoustic.segments)) and not any(
        i.code == "video-spoken-draft" for i in issues
    ):
        issues.append(
            IngestIssue(
                "warning",
                "video-spoken-draft",
                "Borrador extraído desde audio/subtítulos/análisis acústico del video. "
                "Revisar acordes, cejilla y tonalidad antes de publicar.",
                path.name,
            )
        )
    elif adapter == "video-overlay" and video_ocr and not any(
        i.code in {"video-ocr-draft", "video-ocr-missing-ffmpeg", "video-ocr-missing-tesseract"} for i in issues
    ):
        issues.append(
            IngestIssue(
                "warning",
                "video-ocr-draft",
                "Borrador extraído por OCR de video. Revisar timeline y alineación antes de publicar.",
                path.name,
            )
        )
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
    ocr_engine: str = "auto",
    language: str = "es",
    timeout: int = 900,
    asr_fallback: bool = True,
    asr_timeout: int = 1800,
    asr_model: str = "small",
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

    # 3. Parse VTT subtitles if yt-dlp retrieved any, prioritizing the requested language.
    vtt_files = sorted(sources_dir.glob(f"{base_id}*.vtt"))
    preferred_vtt = _select_preferred_vtt(vtt_files, language)
    tutorial_info: TutorialAnalysis | None = None
    speech_spans: list[tuple[float, float]] = []
    if preferred_vtt is not None:
        segments = parse_vtt_subtitles(preferred_vtt.read_text(encoding="utf-8", errors="replace"))
        if segments:
            speech_spans = [(s.start, s.end) for s in segments]
            tutorial_info = parse_tutorial_transcript(segments)

    # 4. Run overlay OCR if we have the video file.
    observations: list[FrameObservation] = []
    if video_file is not None and video_ocr:
        observations, ocr_issues = extract_video_overlay(
            video_file, interval=ocr_interval, language=language, crop=ocr_crop, ocr_engine=ocr_engine
        )
        issues.extend(ocr_issues)
    elif not video_ocr:
        issues.append(
            IngestIssue("warning", "video-ocr-skipped", "OCR de video omitido (--no-ocr).", base_id)
        )

    # 5. Spoken-video fallback & 6. Acoustic pitch/chord corroboration (single audio decode).
    no_paired_overlay = not observations or not any(o.paired_lines for o in observations)
    decoded_samples = None
    total_dur = 0.0
    was_truncated = False
    if video_file is not None and no_paired_overlay:
        decoded_samples, total_dur, was_truncated = _decode_video_audio_once(video_file)

    if tutorial_info is None and asr_fallback and video_file is not None and no_paired_overlay:
        segments, asr_issues = transcribe_media(
            video_file,
            language=language,
            timeout=asr_timeout,
            model_size=asr_model,
            predecoded_samples=decoded_samples if (decoded_samples is not None and not was_truncated) else None,
        )
        issues.extend(asr_issues)
        if segments:
            speech_spans = [(s.start, s.end) for s in segments]
            tutorial_info = parse_tutorial_transcript(segments)

    acoustic: AcousticAnalysis | None = None
    if video_file is not None and no_paired_overlay:
        acoustic = analyze_audio_file(
            video_file,
            speech_intervals=speech_spans,
            samples=decoded_samples,
            total_duration_s=total_dur,
            truncated=was_truncated,
        )
        if acoustic is not None and acoustic.warning:
            issues.append(IngestIssue("warning", "audio-acoustic-note", acoustic.warning, base_id))
        if tutorial_info is not None and tutorial_info.chords:
            notes.extend(
                estimate_voicings_for_spoken_chords(
                    video_file,
                    tutorial_info.chords,
                    samples=decoded_samples,
                    tuning_cents=acoustic.tuning_offset_cents if acoustic is not None else 0.0,
                    speech_intervals=speech_spans,
                    acoustic=acoustic,
                    capo=tutorial_info.capo or 0,
                )
            )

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
    if (adapter == "youtube-spoken" or tutorial_info is not None or (acoustic is not None and acoustic.segments)) and not any(
        i.code == "video-spoken-draft" for i in issues
    ):
        issues.append(
            IngestIssue(
                "warning",
                "video-spoken-draft",
                "Borrador extraído desde audio/subtítulos/análisis acústico del video de YouTube. "
                "Revisar acordes, cejilla y tonalidad antes de publicar.",
                base_id,
            )
        )
    elif adapter == "youtube-video" and video_ocr and video_file is not None and not any(
        i.code in {"video-ocr-draft", "video-ocr-missing-ffmpeg", "video-ocr-missing-tesseract"} for i in issues
    ):
        issues.append(
            IngestIssue(
                "warning",
                "video-ocr-draft",
                "Borrador extraído por OCR de video de YouTube. Revisar timeline y alineación antes de publicar.",
                base_id,
            )
        )
    saved_path = video_file or meta_path
    return saved_path, "video-youtube", ExtractionResult(
        adapter=adapter,
        document=doc,
        issues=tuple(issues),
        title=doc.title,
        notes=doc.notes,
        extracted_text=tutorial_info.full_text if tutorial_info else None,
    )
