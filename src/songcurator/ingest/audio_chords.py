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
_OPEN_STRING_MIDI = (40, 45, 50, 55, 59, 64)  # Standard tuning E2 A2 D3 G3 B3 E4
_NOTE_TO_PC = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "F": 5, "E#": 5, "F#": 6, "Gb": 6, "G": 7,
    "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
}

# Krumhansl-Schmuckler key profiles (major and minor, rotated for all 12 roots).
_KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


@dataclass(frozen=True)
class GuitarVoicing:
    chord: str
    frets: tuple[int | None, ...]  # 6 strings, low E -> high e (None = muted 'x')
    position_label: str
    midi_notes: tuple[int, ...]

    @property
    def frets_str(self) -> str:
        vals = ["x" if f is None else str(f) for f in self.frets]
        sep = "-" if any(f is not None and f >= 10 for f in self.frets) else ""
        return sep.join(vals)

    @property
    def base_fret(self) -> int:
        pressed = [f for f in self.frets if f is not None and f > 0]
        if not pressed:
            return 1
        max_f = max(pressed)
        return 1 if max_f <= 4 else min(pressed)

    def chordpro_define(self) -> str:
        bf = self.base_fret
        parts: list[str] = []
        for f in self.frets:
            if f is None:
                parts.append("x")
            elif f == 0:
                parts.append("0")
            else:
                parts.append(str(f - bf + 1))
        return f"{{define: {self.chord} base-fret {bf} frets {' '.join(parts)}}}"


@dataclass(frozen=True)
class VoicingMatch:
    voicing: GuitarVoicing
    score: float
    detected_pitches: tuple[str, ...]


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
    voicings: dict[str, tuple[VoicingMatch, ...]] | None = None


def _midi_to_name(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{_NOTE_NAMES[midi % 12]}{octave}"


def _frets_to_midi(frets: tuple[int | None, ...], *, capo: int = 0) -> tuple[int, ...]:
    return tuple(
        _OPEN_STRING_MIDI[i] + capo + f
        for i, f in enumerate(frets)
        if f is not None
    )


def _parse_chord_root_quality(chord: str) -> tuple[int, str] | None:
    import re

    head = chord.split("/")[0].strip()
    m = re.match(r"^([A-G][#b]?)(m7|maj7|m|7|5)?$", head)
    if not m:
        return None
    pc = _NOTE_TO_PC.get(m.group(1))
    if pc is None:
        return None
    return pc, (m.group(2) or "")


# Standard open guitar shapes (low E -> high e) where playable without barre.
_OPEN_VOICINGS: dict[tuple[int, str], tuple[int | None, ...]] = {
    (0, ""): (None, 3, 2, 0, 1, 0),       # C
    (0, "7"): (None, 3, 2, 3, 1, 0),      # C7
    (2, ""): (None, None, 0, 2, 3, 2),    # D
    (2, "m"): (None, None, 0, 2, 3, 1),   # Dm
    (2, "7"): (None, None, 0, 2, 1, 2),   # D7
    (4, ""): (0, 2, 2, 1, 0, 0),          # E
    (4, "m"): (0, 2, 2, 0, 0, 0),         # Em
    (4, "7"): (0, 2, 0, 1, 0, 0),         # E7
    (7, ""): (3, 2, 0, 0, 0, 3),          # G
    (7, "7"): (3, 2, 0, 0, 0, 1),         # G7
    (9, ""): (None, 0, 2, 2, 2, 0),       # A
    (9, "m"): (None, 0, 2, 2, 1, 0),      # Am
    (9, "7"): (None, 0, 2, 0, 2, 0),      # A7
    (11, "7"): (None, 2, 1, 2, 0, 2),     # B7
}

# Movable CAGED shape templates relative to barre fret f:
# (root_open_pc, label_prefix, offsets per string)
_MOVABLE_SHAPES: dict[str, tuple[tuple[int, str, tuple[int | None, ...]], ...]] = {
    "": (
        (4, "cejilla forma E", (0, 2, 2, 1, 0, 0)),
        (9, "cejilla forma A", (None, 0, 2, 2, 2, 0)),
        (2, "posición aguda forma D", (None, None, 0, 2, 3, 2)),
    ),
    "m": (
        (4, "cejilla forma Em", (0, 2, 2, 0, 0, 0)),
        (9, "cejilla forma Am", (None, 0, 2, 2, 1, 0)),
        (2, "posición aguda forma Dm", (None, None, 0, 2, 3, 1)),
    ),
    "7": (
        (4, "cejilla forma E7", (0, 2, 0, 1, 0, 0)),
        (9, "cejilla forma A7", (None, 0, 2, 0, 2, 0)),
        (2, "posición aguda forma D7", (None, None, 0, 2, 1, 2)),
        (0, "posición forma C7", (None, 3, 2, 3, 1, None)),
    ),
    "5": (
        (9, "power chord cuerda 5", (None, 0, 2, 2, None, None)),
        (4, "power chord cuerda 6", (0, 2, 2, None, None, None)),
    ),
}


def generate_voicings_for_chord(chord: str, *, capo: int = 0) -> list[GuitarVoicing]:
    """Generate distinct open and movable fretboard voicings (frets 0..12) for a chord.

    When ``capo > 0``, returned ``frets`` remain relative to the capo while
    ``midi_notes`` reflect the sounding pitch (+``capo`` semitones).
    """

    parsed = _parse_chord_root_quality(chord)
    if parsed is None:
        return []
    root_pc, qual = parsed
    if qual == "5":
        base_qual = "5"
    elif qual == "7":
        base_qual = "7"
    elif qual.startswith("m") and qual != "maj7":
        base_qual = "m"
    else:
        base_qual = ""

    voicings: list[GuitarVoicing] = []
    seen_frets: set[tuple[int | None, ...]] = set()

    open_shape = _OPEN_VOICINGS.get((root_pc, base_qual))
    if open_shape is not None:
        seen_frets.add(open_shape)
        voicings.append(
            GuitarVoicing(
                chord=chord,
                frets=open_shape,
                position_label="posición abierta",
                midi_notes=_frets_to_midi(open_shape, capo=capo),
            )
        )
    # Include the standard rock open G voicing (320033) alongside folk G (320003).
    if (root_pc, base_qual) == (7, ""):
        rock_g = (3, 2, 0, 0, 3, 3)
        seen_frets.add(rock_g)
        voicings.append(
            GuitarVoicing(
                chord=chord,
                frets=rock_g,
                position_label="posición abierta (rock)",
                midi_notes=_frets_to_midi(rock_g, capo=capo),
            )
        )

    for ref_pc, label, offsets in _MOVABLE_SHAPES.get(base_qual, ()):
        shift = (root_pc - ref_pc) % 12
        if shift == 0:
            # Avoid duplicating open shapes; optionally include octave at fret 12 only if reasonable.
            continue
        if shift > 10:
            continue
        frets = tuple(None if o is None else o + shift for o in offsets)
        if any(f is not None and f > 15 for f in frets):
            continue
        if frets in seen_frets:
            continue
        seen_frets.add(frets)
        min_f = min(f for f in frets if f is not None)
        voicings.append(
            GuitarVoicing(
                chord=chord,
                frets=frets,
                position_label=f"{label} (traste {min_f})",
                midi_notes=_frets_to_midi(frets, capo=capo),
            )
        )
    return voicings


def _compute_midi_pitch_profile(
    samples,
    *,
    sample_rate: int = 16000,
    tuning_semitones: float = 0.0,
    midi_min: int = 40,
    midi_max: int = 76,
):
    """Compute an octave-preserving MIDI pitch energy vector (E2=40 .. E5=76)."""

    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    n_fft = 8192
    hop = 2048
    n_samples = len(samples)
    if n_samples == 0:
        return np.zeros(midi_max - midi_min + 1, dtype=np.float64)
    if n_samples < n_fft:
        samples = np.pad(samples, (0, n_fft - n_samples))
        n_samples = len(samples)

    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    frames = sliding_window_view(samples, n_fft)[::hop]
    n_frames = len(frames)
    spec_acc = np.zeros(len(freqs), dtype=np.float64)
    chunk_size = 256
    for start in range(0, n_frames, chunk_size):
        chunk = frames[start : start + chunk_size]
        spec_acc += np.sum(np.abs(np.fft.rfft(chunk * window, axis=1)), axis=0)
    spec_mean = spec_acc / max(1, n_frames)

    profile = np.zeros(midi_max - midi_min + 1, dtype=np.float64)
    for idx, midi in enumerate(range(midi_min, midi_max + 1)):
        target_hz = 440.0 * (2.0 ** ((midi + tuning_semitones - 69.0) / 12.0))
        lo = target_hz * (2.0 ** (-0.35 / 12.0))
        hi = target_hz * (2.0 ** (0.35 / 12.0))
        mask = (freqs >= lo) & (freqs <= hi)
        if np.any(mask):
            profile[idx] = float(np.max(spec_mean[mask]))

    # Mild harmonic subtraction: real guitar strings produce a 2nd harmonic (+12 st)
    # and 3rd harmonic (+19 st). Discounting 30% of a strong lower fundamental's
    # overtone prevents an open chord from looking like a high-fret voicing.
    cleaned = profile.copy()
    for idx in range(len(profile)):
        if idx + 12 < len(profile):
            cleaned[idx + 12] = max(0.0, cleaned[idx + 12] - 0.35 * profile[idx])
        if idx + 19 < len(profile):
            cleaned[idx + 19] = max(0.0, cleaned[idx + 19] - 0.20 * profile[idx])

    norm = float(np.linalg.norm(cleaned))
    if norm > 1e-9:
        cleaned /= norm
    return cleaned


def _mask_speech_from_window(
    samples,
    start_s: float,
    end_s: float,
    speech_intervals: Sequence[tuple[float, float]],
    sample_rate: int,
):
    """Extract non-speech sub-segments within ``[start_s, end_s]`` when available."""

    import numpy as np

    s_idx = max(0, int(start_s * sample_rate))
    e_idx = min(len(samples), int(end_s * sample_rate))
    if e_idx <= s_idx:
        return samples[0:0]
    full_slice = samples[s_idx:e_idx]
    if not speech_intervals:
        return full_slice

    keep = np.ones(e_idx - s_idx, dtype=bool)
    for sp_s, sp_e in speech_intervals:
        if sp_e <= start_s or sp_s >= end_s:
            continue
        lo = max(0, int((sp_s - start_s) * sample_rate))
        hi = min(e_idx - s_idx, int((sp_e - start_s) * sample_rate))
        if hi > lo:
            keep[lo:hi] = False

    non_speech = full_slice[keep]
    # Use non-speech portion only if at least 0.30s of guitar audio remains.
    if len(non_speech) >= int(0.30 * sample_rate):
        return non_speech
    return full_slice


def estimate_voicing_for_segment(
    samples,
    start_s: float,
    end_s: float,
    chord: str,
    *,
    sample_rate: int = 16000,
    tuning_cents: float = 0.0,
    top_k: int = 3,
    capo: int = 0,
    speech_intervals: Sequence[tuple[float, float]] = (),
) -> tuple[VoicingMatch, ...]:
    """Rank fretboard voicings for ``chord`` using the exact octave/pitch register played."""

    import numpy as np

    voicings = generate_voicings_for_chord(chord, capo=capo)
    if not voicings:
        return ()
    segment_samples = _mask_speech_from_window(samples, start_s, end_s, speech_intervals, sample_rate)
    if len(segment_samples) == 0:
        return ()

    midi_min, midi_max = 40, 82 if capo > 0 else 76
    profile = _compute_midi_pitch_profile(
        segment_samples,
        sample_rate=sample_rate,
        tuning_semitones=tuning_cents / 100.0,
        midi_min=midi_min,
        midi_max=midi_max,
    )
    if float(np.linalg.norm(profile)) < 1e-6:
        return ()

    # Extract top active exact pitch names (e.g. C3, E3, Bb3, C4, E4).
    thresh = float(np.max(profile)) * 0.28
    active_midis = [midi_min + i for i, v in enumerate(profile) if v >= thresh]
    # Keep top 6 strongest exact pitches sorted low->high.
    top_midis = sorted(
        sorted(active_midis, key=lambda m: profile[m - midi_min], reverse=True)[:6]
    )
    detected_names = tuple(_midi_to_name(m) for m in top_midis)
    # Restrict register bounds to chord-compatible pitch classes so stray vocal
    # overtones (e.g. B4 over Am) do not skew high-fret vs open-chord scoring.
    chord_pcs = {(m % 12) for v in voicings for m in v.midi_notes}
    chord_midis = [m for m in top_midis if (m % 12) in chord_pcs] or top_midis
    obs_low = min(chord_midis) if chord_midis else None
    obs_high = max(chord_midis) if chord_midis else None

    matches: list[VoicingMatch] = []
    for voicing in voicings:
        vec = np.zeros(midi_max - midi_min + 1, dtype=np.float64)
        for m in voicing.midi_notes:
            if midi_min <= m <= midi_max:
                vec[m - midi_min] += 1.0
        vnorm = float(np.linalg.norm(vec))
        if vnorm < 1e-9:
            continue
        vec /= vnorm
        cos_sim = float(np.dot(profile, vec))
        # Reward matching bass note register and top note register!
        reg_bonus = 0.0
        if obs_low is not None and voicing.midi_notes:
            v_low = min(voicing.midi_notes)
            bass_diff = abs(v_low - obs_low)
            if bass_diff == 0:
                reg_bonus += 0.14
            elif bass_diff <= 2:
                reg_bonus += 0.06
            elif v_low - obs_low >= 5:
                # High-fret voicing missing genuine deep bass notes present in audio.
                reg_bonus -= 0.12
            elif obs_low - v_low >= 7 and v_low >= 45 + capo:
                # Only penalize a voicing for being too low when its bass is NOT
                # in the low 6th-string range (<45, E2..G#2) often rolled off by mics.
                reg_bonus -= 0.10
        if obs_high is not None and voicing.midi_notes:
            top_diff = abs(max(voicing.midi_notes) - obs_high)
            if top_diff <= 2:
                reg_bonus += 0.06
            elif top_diff >= 7:
                reg_bonus -= 0.06
        # Mild low-fret playability tie-breaker so high-fret duplicates only beat
        # open/low voicings when the higher pitch register is genuinely dominant.
        reg_bonus -= 0.015 * (voicing.base_fret - 1)
        score = max(0.0, min(1.0, cos_sim + reg_bonus))
        matches.append(VoicingMatch(voicing=voicing, score=round(score, 3), detected_pitches=detected_names))

    matches.sort(key=lambda item: item.score, reverse=True)
    return tuple(matches[:top_k])


def _probe_duration_s(path: Path) -> float | None:
    if tool_path("ffprobe") is None:
        return None
    res = run_tool(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        timeout=20,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        return float(res.stdout.strip())
    except ValueError:
        return None


def decode_audio_to_float32_16k(
    path: Path,
    *,
    max_duration_s: int | None = 1800,
):
    """Decode any audio/video file once to 16 kHz mono float32 numpy samples.

    Returns ``(samples, total_duration_s, truncated, error_message)``.
    """

    import numpy as np

    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2:
                    n_frames = wf.getnframes()
                    total_dur = n_frames / 16000.0
                    truncated = False
                    read_frames = n_frames
                    if max_duration_s is not None and n_frames > max_duration_s * 16000:
                        read_frames = max_duration_s * 16000
                        truncated = True
                    raw = wf.readframes(read_frames)
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    return arr, total_dur, truncated, None
        except (wave.Error, OSError):
            pass

    if tool_path("ffmpeg") is None:
        return None, 0.0, False, "falta 'ffmpeg' para decodificar el audio."

    probed_dur = _probe_duration_s(path)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(path)]
    if max_duration_s is not None:
        cmd.extend(["-t", str(max_duration_s)])
    with tempfile.TemporaryDirectory(prefix="songs-ac-") as tmp:
        wav_path = Path(tmp) / "audio.wav"
        res = run_tool(
            [
                *cmd,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-sample_fmt",
                "s16",
                str(wav_path),
            ],
            timeout=300,
            check=False,
        )
        if res.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
            return None, 0.0, False, "no se pudo extraer pista de audio decodificable."
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
    if not frames:
        return np.zeros(0, dtype=np.float32), probed_dur or 0.0, False, None
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    decoded_dur = len(samples) / 16000.0
    total_dur = probed_dur if probed_dur is not None else decoded_dur
    truncated = bool(max_duration_s is not None and total_dur > max_duration_s + 1.0)
    return samples, total_dur, truncated, None


def _decode_to_float32_16k(path: Path, *, max_duration_s: int | None = 1800):
    """Backwards-compatible wrapper returning ``(samples, error_message)``."""

    samples, _, _, err = decode_audio_to_float32_16k(path, max_duration_s=max_duration_s)
    return samples, err


def _build_chord_templates():
    """Build normalized chord templates (major, minor, dom7, m7, maj7, sus2, sus4, dim, power-5)."""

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
        add_template(root, [(0, 1.0), (4, 0.80), (7, 0.70), (10, 0.72)], f"{rname}7")
        add_template(root, [(0, 1.0), (3, 0.80), (7, 0.70), (10, 0.72)], f"{mname}m7")
        add_template(root, [(0, 1.0), (4, 0.80), (7, 0.70), (11, 0.72)], f"{rname}maj7")
        add_template(root, [(0, 1.0), (2, 0.85), (7, 0.80)], f"{rname}sus2")
        add_template(root, [(0, 1.0), (5, 0.85), (7, 0.80)], f"{rname}sus4")
        add_template(root, [(0, 1.0), (3, 0.88), (6, 0.85)], f"{mname}dim")
        add_template(root, [(0, 1.0), (7, 0.88)], f"{rname}5")

    return names, np.array(rows, dtype=np.float64)


def _build_logfreq_filterbank(freqs, midi_centers, *, sigma_st: float = 0.28):
    """Build a Gaussian-weighted log-frequency projection matrix [n_midi_bins, n_fft_bins]."""

    import numpy as np

    valid = freqs > 20.0
    f_valid = freqs[valid]
    midi_f = 69.0 + 12.0 * np.log2(f_valid / 440.0)
    # Distance matrix [n_midi_bins, n_valid_freqs] in semitones.
    diff = midi_f[None, :] - midi_centers[:, None]
    weights = np.where(np.abs(diff) <= 0.85, np.exp(-0.5 * (diff / sigma_st) ** 2), 0.0)
    row_sums = np.sum(weights, axis=1, keepdims=True)
    weights = np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums > 1e-12)
    return valid, weights


def _hpss_wiener_2d(spec, *, time_k: int = 5, freq_k: int = 9):
    """Lightweight 2D Harmonic-Percussive Source Separation with Wiener soft masking."""

    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    n_frames, n_bins = spec.shape
    if n_frames < time_k or n_bins < freq_k:
        return spec
    pad_t = time_k // 2
    pad_f = freq_k // 2
    h_est = np.median(
        sliding_window_view(np.pad(spec, ((pad_t, pad_t), (0, 0)), mode="edge"), time_k, axis=0),
        axis=-1,
    )
    p_est = np.median(
        sliding_window_view(np.pad(spec, ((0, 0), (pad_f, pad_f)), mode="edge"), freq_k, axis=1),
        axis=-1,
    )
    h2 = h_est * h_est
    p2 = p_est * p_est
    mask = h2 / (h2 + p2 + 1e-12)
    return spec * mask


def _compute_chroma_frames(
    samples,
    *,
    sample_rate: int = 16000,
    n_fft_low: int = 16384,
    n_fft_high: int = 4096,
    hop: int = 2048,
):
    """Compute multi-resolution CQT-like log-frequency chroma + 2D HPSS + bass chroma.

    Uses a long 16384-sample FFT (~0.98 Hz/bin) below 420 Hz for razor-sharp
    guitar/bass low-string separation and a 4096-sample FFT above 420 Hz for
    cleaner temporal localization, projected onto a 36-bin/octave (3 bins per
    semitone) log-frequency grid followed by 2D Wiener HPSS.

    Returns ``(chroma, bass_chroma, rms, flatness, tuning_cents)``.
    """

    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    n_samples = len(samples)
    if n_samples == 0:
        return np.zeros((0, 12)), np.zeros((0, 12)), np.zeros(0), np.zeros(0), 0.0

    # Frame centers spaced by ``hop`` across the signal.
    n_frames = max(1, 1 + max(0, n_samples - n_fft_high) // hop)
    centers = np.arange(n_frames) * hop + (n_fft_high // 2)

    # Pad signal so both 16384-pt low FFT and 4096-pt high FFT share exact centers.
    pad_low = n_fft_low // 2
    padded = np.pad(samples.astype(np.float32, copy=False), (pad_low, pad_low + n_fft_low), mode="constant")
    low_starts = centers  # center + pad_low - pad_low == centers
    high_starts = centers + (pad_low - n_fft_high // 2)

    # 36 bins/octave (3 bins per semitone) from MIDI 38 (D2 ~73.4 Hz) to MIDI 97.67 (~2217 Hz): 180 bins.
    # Split at MIDI 68 (~415 Hz): bins 0..89 (MIDI 38..67.67) from 16384-FFT, bins 90..179 from 4096-FFT.
    bins_per_st = 3
    midi_start = 38
    n_st = 60
    n_cqt = n_st * bins_per_st  # 180 bins
    midi_centers = midi_start + np.arange(n_cqt, dtype=np.float64) / bins_per_st
    split_idx = (68 - midi_start) * bins_per_st  # 90

    freqs_low = np.fft.rfftfreq(n_fft_low, d=1.0 / sample_rate)
    freqs_high = np.fft.rfftfreq(n_fft_high, d=1.0 / sample_rate)
    valid_low, fb_low = _build_logfreq_filterbank(freqs_low, midi_centers[:split_idx], sigma_st=0.26)
    valid_high, fb_high = _build_logfreq_filterbank(freqs_high, midi_centers[split_idx:], sigma_st=0.28)
    fb_low_t = fb_low.T
    fb_high_t = fb_high.T

    win_low = np.hanning(n_fft_low).astype(np.float32)
    win_high = np.hanning(n_fft_high).astype(np.float32)

    # Keep FFT band restricted to active support for speed.
    low_band = (freqs_low >= 65.0) & (freqs_low <= 460.0)
    high_band = (freqs_high >= 380.0) & (freqs_high <= 2450.0)
    # Re-index filterbanks to the tight bands.
    fb_low_band = fb_low[:, low_band[valid_low]].T
    fb_high_band = fb_high[:, high_band[valid_high]].T
    del fb_low_t, fb_high_t

    cqt_mag = np.empty((n_frames, n_cqt), dtype=np.float64)
    rms = np.empty(n_frames, dtype=np.float64)
    flatness = np.empty(n_frames, dtype=np.float64)

    chunk_size = 256
    for start in range(0, n_frames, chunk_size):
        end = min(n_frames, start + chunk_size)
        count = end - start
        low_batch = np.empty((count, n_fft_low), dtype=np.float32)
        high_batch = np.empty((count, n_fft_high), dtype=np.float32)
        for i in range(count):
            ls = int(low_starts[start + i])
            hs = int(high_starts[start + i])
            low_batch[i] = padded[ls : ls + n_fft_low]
            high_batch[i] = padded[hs : hs + n_fft_high]

        rms[start:end] = np.sqrt(np.mean(high_batch * high_batch, axis=1) + 1e-12)
        spec_l = np.abs(np.fft.rfft(low_batch * win_low, axis=1))[:, low_band] / (n_fft_low / n_fft_high)
        spec_h = np.abs(np.fft.rfft(high_batch * win_high, axis=1))[:, high_band]

        cqt_l = spec_l @ fb_low_band
        cqt_h = spec_h @ fb_high_band
        cqt_batch = np.hstack([cqt_l, cqt_h])
        cqt_mag[start:end] = cqt_batch

        power = cqt_batch * cqt_batch + 1e-12
        geom = np.exp(np.mean(np.log(power), axis=1))
        arith = np.mean(power, axis=1)
        flatness[start:end] = np.where(arith > 0.0, geom / arith, 1.0)

    # 2D HPSS with Wiener soft masking suppresses percussive strums/drums while keeping chords intact.
    harm_cqt = _hpss_wiener_2d(cqt_mag, time_k=5, freq_k=9)

    # Global tuning deviation (-0.4..+0.4 semitones) from the 3-bin/semitone peak distribution.
    mean_cqt = np.mean(harm_cqt, axis=0)
    top_idx = np.argsort(mean_cqt)[-36:]
    frac = (midi_centers[top_idx] + 0.5) % 1.0 - 0.5
    weights = mean_cqt[top_idx]
    tuning_semitones = float(np.sum(frac * weights) / (np.sum(weights) + 1e-12))
    tuning_semitones = max(-0.4, min(0.4, tuning_semitones))

    adjusted_midi = midi_centers - tuning_semitones
    nearest_st = np.rint(adjusted_midi).astype(np.int32)
    dist = np.abs(adjusted_midi - nearest_st)
    bin_weight = np.exp(-0.5 * (dist / 0.30) ** 2)
    pitch_classes = nearest_st % 12
    cqt_freqs = 440.0 * (2.0 ** ((midi_centers - 69.0) / 12.0))
    freq_weight = 1.0 / (1.0 + (cqt_freqs / 950.0) ** 1.4)

    proj = np.zeros((12, n_cqt), dtype=np.float64)
    bass_proj = np.zeros((12, n_cqt), dtype=np.float64)
    bass_mask = (adjusted_midi >= 38.0) & (adjusted_midi <= 59.5)  # D2 .. B3
    for pc in range(12):
        mask_pc = pitch_classes == pc
        proj[pc, mask_pc] = bin_weight[mask_pc] * freq_weight[mask_pc]
        bmask = mask_pc & bass_mask
        bass_proj[pc, bmask] = bin_weight[bmask]

    chroma = np.log1p(harm_cqt * 5.0) @ proj.T
    floor = np.percentile(chroma, 30, axis=1, keepdims=True)
    chroma = np.maximum(0.0, chroma - floor)
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma = np.divide(chroma, norms, out=np.zeros_like(chroma), where=norms > 1e-9)

    # Linear-energy bass chroma (without log compression) so the true lowest fundamental dominates.
    bass_chroma = harm_cqt @ bass_proj.T
    bnorms = np.sum(bass_chroma, axis=1, keepdims=True)
    bass_chroma = np.divide(bass_chroma, bnorms, out=np.zeros_like(bass_chroma), where=bnorms > 1e-9)

    return chroma, bass_chroma, rms, flatness, round(tuning_semitones * 100.0, 1)


def _viterbi_smooth(scores, *, stay_bonus: float = 0.28):
    """Smooth per-frame chord similarity scores using vectorized Viterbi decoding."""

    import numpy as np

    n_frames, n_states = scores.shape
    if n_frames == 0:
        return []

    dp = np.empty((n_frames, n_states), dtype=np.float64)
    back = np.zeros((n_frames, n_states), dtype=np.int32)
    dp[0] = scores[0]
    state_idx = np.arange(n_states, dtype=np.int32)

    for t in range(1, n_frames):
        prev = dp[t - 1]
        best_any_idx = int(np.argmax(prev))
        best_any_val = prev[best_any_idx]
        stay_vals = prev + stay_bonus
        take_stay = stay_vals >= best_any_val
        dp[t] = np.where(take_stay, stay_vals, best_any_val) + scores[t]
        back[t] = np.where(take_stay, state_idx, best_any_idx)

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


def _detect_slash_bass(chord: str, seg_bass_chroma) -> str:
    """Annotate clear bass inversions / pedal tones (e.g. ``C/G``, ``D/F#``, ``A/G``)."""

    import numpy as np

    parsed = _parse_chord_root_quality(chord)
    if parsed is None:
        return chord
    root_pc, qual = parsed
    if qual not in {"", "m"}:
        return chord
    mean_bass = np.mean(seg_bass_chroma, axis=0)
    total = float(np.sum(mean_bass))
    if total < 0.2:
        return chord
    dom_pc = int(np.argmax(mean_bass))
    if dom_pc == root_pc:
        return chord
    dom_share = float(mean_bass[dom_pc]) / total
    root_share = float(mean_bass[root_pc]) / total
    interval = (dom_pc - root_pc) % 12
    # Plausible guitar slash intervals: 3rd inversion (3/4), 5th inversion (7),
    # or descending bass line (b7=10, maj7=11). Require clear bass dominance over root.
    allowed_intervals = {4, 7, 10, 11} if qual == "" else {3, 7, 10}
    if interval in allowed_intervals and dom_share >= 0.48 and dom_share >= root_share * 2.2:
        bass_name = _SHARP_NAMES[dom_pc] if dom_pc in {1, 6, 8} else _NOTE_NAMES[dom_pc]
        return f"{chord}/{bass_name}"
    return chord


def analyze_audio_samples(
    samples,
    *,
    sample_rate: int = 16000,
    min_segment_s: float = 0.65,
    min_confidence: float = 0.52,
    speech_intervals: Sequence[tuple[float, float]] = (),
) -> AcousticAnalysis:
    """Estimate chords, slash-bass inversions, key and tuning offset from 16 kHz mono audio."""

    import numpy as np

    hop = 2048
    frame_dur = hop / sample_rate

    chroma, bass_chroma, rms, flatness, tuning_cents = _compute_chroma_frames(
        samples, sample_rate=sample_rate, hop=hop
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
    # Cosine similarity with parsimony priors so clean major/minor triads are not
    # hijacked by 7th, sus, dim or power-chord templates unless evidence is clear.
    sim = chroma @ templates.T
    dom7_mask = np.array([name.endswith("7") and not name.endswith(("m7", "maj7")) for name in chord_names], dtype=bool)
    ext7_mask = np.array([name.endswith(("m7", "maj7")) for name in chord_names], dtype=bool)
    sus_dim_mask = np.array([name.endswith(("sus2", "sus4", "dim")) for name in chord_names], dtype=bool)
    pow5_mask = np.array([name.endswith("5") for name in chord_names], dtype=bool)
    sim[:, dom7_mask] -= 0.055
    sim[:, ext7_mask] -= 0.068
    sim[:, sus_dim_mask] -= 0.048
    sim[:, pow5_mask] -= 0.095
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
                        label = _detect_slash_bass(chord_names[cur_state], bass_chroma[seg_start:idx])
                        raw_segments.append(
                            AcousticChordSegment(
                                start=round(seg_start * frame_dur, 2),
                                end=round(idx * frame_dur, 2),
                                chord=label,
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

    # Estimate fretboard voicings (exact pitch register) for the best segment of each top chord.
    voicings_map: dict[str, tuple[VoicingMatch, ...]] = {}
    for ch in top_chords[:8]:
        best_seg = max(
            (s for s in merged if s.chord == ch),
            key=lambda s: (s.end - s.start) * s.confidence,
            default=None,
        )
        if best_seg is not None:
            ranked_v = estimate_voicing_for_segment(
                samples,
                best_seg.start,
                best_seg.end,
                ch,
                sample_rate=sample_rate,
                tuning_cents=tuning_cents,
                top_k=2,
            )
            if ranked_v:
                voicings_map[ch] = ranked_v
                top_v = ranked_v[0]
                pitches_txt = ",".join(top_v.detected_pitches[:5])
                notes.append(
                    f"Voicing sugerido por pitch para {ch}: {top_v.voicing.frets_str} "
                    f"({top_v.voicing.position_label}, similitud {int(top_v.score * 100)}%, "
                    f"notas [{pitches_txt}]) · {top_v.voicing.chordpro_define()}"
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
        voicings=voicings_map or None,
    )


def _chord_root_pc(chord: str) -> int | None:
    parsed = _parse_chord_root_quality(chord)
    return parsed[0] if parsed is not None else None


def estimate_voicings_for_spoken_chords(
    path: Path,
    spoken_chords: Sequence[tuple[float, str]],
    *,
    window_s: float = 6.0,
    max_chords: int = 8,
    samples=None,
    tuning_cents: float = 0.0,
    speech_intervals: Sequence[tuple[float, float]] = (),
    acoustic: AcousticAnalysis | None = None,
    capo: int = 0,
) -> list[str]:
    """Estimate fretboard voicings right after each timestamp where a tutor names a chord.

    When a spoken tutorial says e.g. ``"hacemos un Do 7"`` at timestamp ``t``,
    focuses on the matching acoustic segment (or non-speech tonal audio in
    ``[t - 0.5, t + window_s]``) and accounts for ``tuning_cents`` and ``capo``
    to distinguish open vs barre vs high-fret voicings of that chord.
    """

    if not spoken_chords:
        return []
    try:
        import numpy  # noqa: F401
    except ImportError:
        return []
    if samples is None:
        samples, _, _, err = decode_audio_to_float32_16k(Path(path), max_duration_s=1800)
        if err is not None or samples is None or len(samples) == 0:
            return []
    elif len(samples) == 0:
        return []

    effective_tuning = tuning_cents
    if effective_tuning == 0.0 and acoustic is not None:
        effective_tuning = acoustic.tuning_offset_cents

    seen: set[str] = set()
    notes: list[str] = []
    for ts, chord in spoken_chords:
        if chord in seen:
            continue
        seen.add(chord)
        if len(seen) > max_chords:
            break

        win_start = max(0.0, ts - 0.5)
        win_end = ts + window_s
        use_speech = speech_intervals
        # If acoustic segmentation found the matching (transposed) chord in this window,
        # zoom into that exact segment instead of averaging speech + unrelated chords.
        if acoustic is not None and acoustic.segments:
            spoken_pc = _chord_root_pc(chord)
            expected_pc = (spoken_pc + capo) % 12 if spoken_pc is not None else None
            if expected_pc is not None:
                matching = [
                    seg
                    for seg in acoustic.segments
                    if seg.end > win_start
                    and seg.start < win_end
                    and _chord_root_pc(seg.chord) == expected_pc
                ]
                if matching:
                    best_seg = max(matching, key=lambda s: (s.end - s.start) * s.confidence)
                    win_start = best_seg.start
                    win_end = best_seg.end
                    use_speech = ()

        matches = estimate_voicing_for_segment(
            samples,
            win_start,
            win_end,
            chord,
            sample_rate=16000,
            tuning_cents=effective_tuning,
            top_k=2,
            capo=capo,
            speech_intervals=use_speech,
        )
        if not matches:
            continue
        best = matches[0]
        if best.score < 0.45:
            continue
        alt_txt = ""
        if len(matches) > 1 and matches[1].score >= 0.45:
            alt_txt = f" · alt: {matches[1].voicing.frets_str} ({matches[1].voicing.position_label})"
        pitches_txt = ",".join(best.detected_pitches[:5])
        capo_txt = f" [rel. capo {capo}]" if capo else ""
        notes.append(
            f"Trastes estimados por pitch para {chord}{capo_txt} (tras [{int(ts // 60):02d}:{int(ts % 60):02d}]): "
            f"{best.voicing.frets_str} ({best.voicing.position_label}, {int(best.score * 100)}%, "
            f"notas [{pitches_txt}]){alt_txt} · {best.voicing.chordpro_define()}"
        )
    return notes


def analyze_audio_file(
    path: Path,
    *,
    speech_intervals: Sequence[tuple[float, float]] = (),
    max_duration_s: int | None = 1800,
    samples=None,
    total_duration_s: float | None = None,
    truncated: bool = False,
) -> AcousticAnalysis | None:
    """Run local acoustic chord/key analysis on an audio or video file.

    Returns ``None`` cleanly if ``numpy`` is unavailable. Accepts optional
    pre-decoded 16 kHz mono ``samples`` to avoid re-running ``ffmpeg``.
    """

    try:
        import numpy  # noqa: F401
    except ImportError:
        return None

    if samples is None:
        samples, probed_dur, was_truncated, err = decode_audio_to_float32_16k(
            Path(path), max_duration_s=max_duration_s
        )
        total_duration_s = probed_dur
        truncated = was_truncated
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

    analysis = analyze_audio_samples(samples, sample_rate=16000, speech_intervals=speech_intervals)
    if truncated and max_duration_s is not None:
        dur_label = f"{int(total_duration_s // 60)}:{int(total_duration_s % 60):02d}" if total_duration_s else "?"
        trunc_msg = (
            f"análisis acústico acotado a los primeros {max_duration_s // 60} min "
            f"(duración total {dur_label}); secciones posteriores requieren revisión manual."
        )
        notes = (*analysis.notes, f"Aviso de duración: {trunc_msg}")
        warn = f"{analysis.warning} Además: {trunc_msg}" if analysis.warning else trunc_msg
        analysis = AcousticAnalysis(
            estimated_key=analysis.estimated_key,
            key_confidence=analysis.key_confidence,
            tuning_offset_cents=analysis.tuning_offset_cents,
            segments=analysis.segments,
            top_chords=analysis.top_chords,
            mean_confidence=analysis.mean_confidence,
            voiced_ratio=analysis.voiced_ratio,
            notes=notes,
            warning=warn,
            voicings=analysis.voicings,
        )
    return analysis
