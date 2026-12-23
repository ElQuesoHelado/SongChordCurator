"""Local acoustic chord, key and pitch estimator using pure NumPy + ffmpeg.

Designed as a complementary evidence signal for spoken guitar tutorials, covers
and local audio files where no visual chord sheet exists.

Pipeline:
1. Decode any audio/video to 16 kHz mono PCM float32 via ``ffmpeg``.
2. Compute a tuning-compensated 12-bin Pitch Class Profile (chroma) across the
   guitar fundamental/harmonic band (75 Hz - 2200 Hz) using Hann-windowed FFT.
3. Gate out silence and unpitched noise/percussive bursts via RMS energy and
   spectral flatness (plus optional speech-segment masking from ASR).
4. Run harmonic-weighted chord template matching (36 templates: 12 major,
   12 minor, 12 dominant 7th + N.C.) with Viterbi smoothing to eliminate rapid
   frame jitter.
5. Estimate overall musical key via Krumhansl-Schmuckler tonal profiles and
   report honest confidence scores so noisy recordings are flagged instead of
   pretending to be ground truth.
"""

from __future__ import annotations

import math
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .tools import run_tool, tool_path

_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# Krumhansl-Schmuckler key profiles (major and minor, rotated for all 12 roots).
_KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


@dataclass(frozen=True)
class AcousticChordSegment:
    start: float
    end: float
    chord: str
    confidence: float


@dataclass(frozen=True)
class AcousticAnalysis:
    estimated_key: str | None
    key_confidence: float
    tuning_offset_cents: float
    segments: tuple[AcousticChordSegment, ...]
    top_chords: tuple[str, ...]
    mean_confidence: float
    voiced_ratio: float
    notes: tuple[str, ...]
    warning: str | None = None


def _decode_to_float32_16k(path: Path, *, max_duration_s: int = 600):
    """Decode an audio/video file to a 16 kHz mono float32 numpy array."""

    import numpy as np

    if tool_path("ffmpeg") is None:
        return None, "falta 'ffmpeg' para decodificar el audio."

    with tempfile.TemporaryDirectory(prefix="songs-ac-") as tmp:
        wav_path = Path(tmp) / "audio.wav"
        res = run_tool(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(path),
                "-t",
                str(max_duration_s),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-sample_fmt",
                "s16",
                str(wav_path),
            ],
            timeout=180,
            check=False,
        )
        if res.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
            return None, "no se pudo extraer pista de audio decodificable."
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
    if not frames:
        return np.zeros(0, dtype=np.float32), None
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0, None


def _build_chord_templates():
    """Build normalized chord templates (12 major, 12 minor, 12 dom7) with harmonic weights."""

    import numpy as np

    names: list[str] = []
    rows: list[list[float]] = []

    def add_template(root: int, intervals: list[tuple[int, float]], label: str) -> None:
        vec = np.zeros(12, dtype=np.float64)
        for semitone, weight in intervals:
            pc = (root + semitone) % 12
            vec[pc] += weight
            # Include mild 3rd harmonic (+7 semitones, fifth) bleed typical of acoustic guitar strings.
            vec[(pc + 7) % 12] += weight * 0.22
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        names.append(label)
        rows.append(vec.tolist())

    for root in range(12):
        rname = _NOTE_NAMES[root]
        # Prefer standard guitar sharp names for F#, C#, G# minor keys.
        mname = _SHARP_NAMES[root] if root in {1, 6, 8} else rname
        add_template(root, [(0, 1.0), (4, 0.85), (7, 0.78)], rname)
        add_template(root, [(0, 1.0), (3, 0.85), (7, 0.78)], f"{mname}m")
        # Dominant 7th weighted slightly conservatively so clean triads don't false-trigger 7th.
        add_template(root, [(0, 1.0), (4, 0.80), (7, 0.70), (10, 0.72)], f"{rname}7")

    return names, np.array(rows, dtype=np.float64)


def _compute_chroma_frames(
    samples,
    *,
    sample_rate: int = 16000,
    n_fft: int = 8192,
    hop: int = 2048,
):
    """Compute tuning-adjusted 12-bin chroma, RMS energy, and spectral flatness per frame."""

    import numpy as np

    n_samples = len(samples)
    if n_samples < n_fft:
        if n_samples == 0:
            return np.zeros((0, 12)), np.zeros(0), np.zeros(0), 0.0
        samples = np.pad(samples, (0, n_fft - n_samples))
        n_samples = len(samples)

    n_frames = 1 + (n_samples - n_fft) // hop
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    # Guitar fundamental + lower harmonic band (E2 ≈ 82 Hz up to ~2200 Hz).
    band_mask = (freqs >= 75.0) & (freqs <= 2200.0)
    band_freqs = freqs[band_mask]
    midi_float = 69.0 + 12.0 * np.log2(band_freqs / 440.0)

    # First pass: compute magnitude spectra in band and estimate tuning deviation in cents.
    mags = np.empty((n_frames, len(band_freqs)), dtype=np.float64)
    rms = np.empty(n_frames, dtype=np.float64)
    flatness = np.empty(n_frames, dtype=np.float64)

    for i in range(n_frames):
        start = i * hop
        frame = samples[start : start + n_fft]
        rms[i] = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        spec = np.abs(np.fft.rfft(frame * window))[band_mask]
        mags[i] = spec
        power = spec * spec + 1e-12
        geom = math.exp(float(np.mean(np.log(power))))
        arith = float(np.mean(power))
        flatness[i] = geom / arith if arith > 0 else 1.0

    # Estimate global tuning deviation (-0.5..+0.5 semitones) from strong spectral peaks.
    mean_mag = np.mean(mags, axis=0)
    top_idx = np.argsort(mean_mag)[-40:]
    frac = (midi_float[top_idx] + 0.5) % 1.0 - 0.5  # in [-0.5, 0.5)
    weights = mean_mag[top_idx]
    tuning_semitones = float(np.sum(frac * weights) / (np.sum(weights) + 1e-12))
    tuning_semitones = max(-0.4, min(0.4, tuning_semitones))

    adjusted_midi = midi_float - tuning_semitones
    nearest_bin = np.rint(adjusted_midi).astype(np.int32)
    dist = np.abs(adjusted_midi - nearest_bin)
    # Gaussian weighting around exact semitone centers reduces off-pitch noise.
    bin_weight = np.exp(-0.5 * (dist / 0.28) ** 2)
    pitch_classes = nearest_bin % 12

    # Build sparse projection matrix [12, n_band_freqs] with mild high-freq rolloff.
    freq_weight = 1.0 / (1.0 + (band_freqs / 900.0) ** 1.5)
    proj = np.zeros((12, len(band_freqs)), dtype=np.float64)
    for pc in range(12):
        mask_pc = pitch_classes == pc
        proj[pc, mask_pc] = bin_weight[mask_pc] * freq_weight[mask_pc]

    # Power-compressed chroma (log1p reduces loudness dominance of single bass strings),
    # followed by per-frame floor subtraction so broad vocal/reverb energy does not
    # bias 4-note templates over clean 3-note triads.
    chroma = np.log1p(mags * 5.0) @ proj.T
    floor = np.percentile(chroma, 30, axis=1, keepdims=True)
    chroma = np.maximum(0.0, chroma - floor)
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma = np.divide(chroma, norms, out=np.zeros_like(chroma), where=norms > 1e-9)

    return chroma, rms, flatness, round(tuning_semitones * 100.0, 1)


def _viterbi_smooth(scores, *, stay_bonus: float = 0.28):
    """Smooth per-frame chord similarity scores using Viterbi decoding."""

    import numpy as np

    n_frames, n_states = scores.shape
    if n_frames == 0:
        return []

    dp = np.empty((n_frames, n_states), dtype=np.float64)
    back = np.zeros((n_frames, n_states), dtype=np.int32)
    dp[0] = scores[0]

    for t in range(1, n_frames):
        prev = dp[t - 1]
        best_any_idx = int(np.argmax(prev))
        best_any_val = prev[best_any_idx]
        for s in range(n_states):
            stay_val = prev[s] + stay_bonus
            switch_val = best_any_val
            if stay_val >= switch_val:
                dp[t, s] = stay_val + scores[t, s]
                back[t, s] = s
            else:
                dp[t, s] = switch_val + scores[t, s]
                back[t, s] = best_any_idx

    path = [0] * n_frames
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n_frames - 2, -1, -1):
        path[t] = int(back[t + 1, path[t + 1]])
    return path


def _estimate_key(mean_chroma) -> tuple[str | None, float]:
    import numpy as np

    if float(np.linalg.norm(mean_chroma)) < 1e-6:
        return None, 0.0

    best_key: str | None = None
    best_corr = -2.0
    second_corr = -2.0
    mc = mean_chroma - np.mean(mean_chroma)
    mc_norm = float(np.linalg.norm(mc))
    if mc_norm < 1e-9:
        return None, 0.0

    for root in range(12):
        for profile, suffix, names in (
            (_KS_MAJOR, "", _NOTE_NAMES),
            (_KS_MINOR, "m", _SHARP_NAMES),
        ):
            prof = np.roll(np.array(profile, dtype=np.float64), root)
            prof = prof - np.mean(prof)
            corr = float(np.dot(mc, prof) / (mc_norm * float(np.linalg.norm(prof)) + 1e-12))
            if corr > best_corr:
                second_corr = best_corr
                best_corr = corr
                rlabel = names[root] if (suffix == "m" and root in {1, 6, 8}) else _NOTE_NAMES[root]
                best_key = f"{rlabel}{suffix}"
            elif corr > second_corr:
                second_corr = corr

    # Confidence combines correlation strength and margin over runner-up.
    margin = max(0.0, best_corr - second_corr)
    conf = max(0.0, min(1.0, 0.5 * max(0.0, best_corr) + 2.5 * margin))
    return best_key, round(conf, 3)


def analyze_audio_samples(
    samples,
    *,
    sample_rate: int = 16000,
    min_segment_s: float = 0.65,
    min_confidence: float = 0.52,
    speech_intervals: Sequence[tuple[float, float]] = (),
) -> AcousticAnalysis:
    """Estimate chords, key and tuning offset from a 16 kHz mono float32 array."""

    import numpy as np

    n_fft = 8192
    hop = 2048
    frame_dur = hop / sample_rate

    chroma, rms, flatness, tuning_cents = _compute_chroma_frames(
        samples, sample_rate=sample_rate, n_fft=n_fft, hop=hop
    )
    n_frames = len(rms)
    if n_frames == 0:
        return AcousticAnalysis(
            estimated_key=None,
            key_confidence=0.0,
            tuning_offset_cents=0.0,
            segments=(),
            top_chords=(),
            mean_confidence=0.0,
            voiced_ratio=0.0,
            notes=(),
            warning="audio vacío o demasiado corto para análisis armónico.",
        )

    # Active tonal frame mask: reject silence and noisy/unpitched bursts.
    rms_peak = float(np.percentile(rms, 95)) if n_frames >= 5 else float(np.max(rms))
    rms_thresh = max(0.004, rms_peak * 0.10)
    tonal_mask = (rms >= rms_thresh) & (flatness <= 0.42)
    voiced_ratio = float(np.mean(tonal_mask))

    if not np.any(tonal_mask):
        return AcousticAnalysis(
            estimated_key=None,
            key_confidence=0.0,
            tuning_offset_cents=tuning_cents,
            segments=(),
            top_chords=(),
            mean_confidence=0.0,
            voiced_ratio=0.0,
            notes=(),
            warning="no se detectaron pasajes armónicos estables (solo ruido o silencio).",
        )

    chord_names, templates = _build_chord_templates()
    # Cosine similarity [n_frames, 36] with mild parsimony prior on 4-note dom7 templates
    # so 7th chords only beat triads when the 7th pitch class is genuinely prominent.
    sim = chroma @ templates.T
    dom7_mask = np.array([name.endswith("7") for name in chord_names], dtype=bool)
    sim[:, dom7_mask] -= 0.055
    nc_col = np.where(tonal_mask, 0.50, 1.05)[:, None]
    scores = np.hstack([sim, nc_col])
    # Slightly penalize non-tonal frames on chord states.
    scores[~tonal_mask, :-1] *= 0.25

    # If we know speech intervals from ASR, mildly boost N.C. during dense speech
    # unless the guitar harmonic correlation is very strong (> 0.78).
    if speech_intervals:
        for i in range(n_frames):
            t_sec = i * frame_dur
            if any(s <= t_sec <= e for s, e in speech_intervals):
                if float(np.max(sim[i])) < 0.78:
                    scores[i, -1] += 0.12

    # 3-frame moving average of chroma similarity before Viterbi reduces strum transients.
    if n_frames >= 3:
        smoothed = scores.copy()
        smoothed[1:-1] = 0.25 * scores[:-2] + 0.5 * scores[1:-1] + 0.25 * scores[2:]
        scores = smoothed

    state_path = _viterbi_smooth(scores, stay_bonus=0.45)
    nc_state = len(chord_names)

    # Collapse consecutive identical states into timed segments.
    raw_segments: list[AcousticChordSegment] = []
    cur_state = state_path[0]
    seg_start = 0
    for idx in range(1, n_frames + 1):
        if idx == n_frames or state_path[idx] != cur_state:
            if cur_state != nc_state:
                dur = (idx - seg_start) * frame_dur
                if dur >= min_segment_s:
                    seg_scores = sim[seg_start:idx, cur_state]
                    conf = float(np.mean(seg_scores))
                    if conf >= min_confidence:
                        raw_segments.append(
                            AcousticChordSegment(
                                start=round(seg_start * frame_dur, 2),
                                end=round(idx * frame_dur, 2),
                                chord=chord_names[cur_state],
                                confidence=round(conf, 3),
                            )
                        )
            if idx < n_frames:
                cur_state = state_path[idx]
                seg_start = idx

    # Merge adjacent identical chords separated only by tiny gaps (< 0.5s).
    merged: list[AcousticChordSegment] = []
    for seg in raw_segments:
        if merged and merged[-1].chord == seg.chord and (seg.start - merged[-1].end) <= 0.5:
            prev = merged[-1]
            avg_conf = round((prev.confidence + seg.confidence) / 2.0, 3)
            merged[-1] = AcousticChordSegment(start=prev.start, end=seg.end, chord=seg.chord, confidence=avg_conf)
        else:
            merged.append(seg)

    # Key estimation using tonal frames only.
    mean_chroma = np.mean(chroma[tonal_mask], axis=0)
    est_key, key_conf = _estimate_key(mean_chroma)

    # Rank most prominent chords by total duration weighted by confidence.
    dur_by_chord: dict[str, float] = {}
    for seg in merged:
        dur_by_chord[seg.chord] = dur_by_chord.get(seg.chord, 0.0) + (seg.end - seg.start) * seg.confidence
    top_chords = tuple(
        ch for ch, _ in sorted(dur_by_chord.items(), key=lambda item: item[1], reverse=True)[:10]
    )
    mean_conf = round(
        sum(seg.confidence for seg in merged) / len(merged), 3
    ) if merged else 0.0

    notes: list[str] = []
    if est_key:
        notes.append(f"Tonalidad estimada por audio: {est_key} (confianza {int(key_conf * 100)}%).")
    if abs(tuning_cents) >= 12.0:
        notes.append(f"Desviación de afinación estimada: {tuning_cents:+.1f} cents.")
    if top_chords:
        notes.append(f"Acordes estimados por audio (por peso armónico): {', '.join(top_chords)}.")
    if merged:
        preview = " · ".join(
            f"[{int(s.start // 60):02d}:{int(s.start % 60):02d}] {s.chord}" for s in merged[:24]
        )
        if len(merged) > 24:
            preview += f" … (+{len(merged) - 24} segmentos)"
        notes.append(f"Timeline acústico estimado (revisar): {preview}")

    warning: str | None = None
    if not merged:
        warning = "el análisis acústico no encontró acordes con confianza suficiente (posible habla continua o ruido)."
    elif mean_conf < 0.65:
        warning = (
            f"análisis acústico con confianza baja ({int(mean_conf * 100)}%); "
            "útil solo como referencia orientativa junto a la transcripción u otras fuentes."
        )

    return AcousticAnalysis(
        estimated_key=est_key,
        key_confidence=key_conf,
        tuning_offset_cents=tuning_cents,
        segments=tuple(merged),
        top_chords=top_chords,
        mean_confidence=mean_conf,
        voiced_ratio=round(voiced_ratio, 3),
        notes=tuple(notes),
        warning=warning,
    )


def analyze_audio_file(
    path: Path,
    *,
    speech_intervals: Sequence[tuple[float, float]] = (),
    max_duration_s: int = 600,
) -> AcousticAnalysis | None:
    """Run local acoustic chord/key analysis on an audio or video file.

    Returns ``None`` cleanly if ``numpy`` is unavailable.
    """

    try:
        import numpy  # noqa: F401
    except ImportError:
        return None

    samples, err = _decode_to_float32_16k(Path(path), max_duration_s=max_duration_s)
    if err is not None or samples is None:
        return AcousticAnalysis(
            estimated_key=None,
            key_confidence=0.0,
            tuning_offset_cents=0.0,
            segments=(),
            top_chords=(),
            mean_confidence=0.0,
            voiced_ratio=0.0,
            notes=(),
            warning=err,
        )
    return analyze_audio_samples(samples, sample_rate=16000, speech_intervals=speech_intervals)
