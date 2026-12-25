from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from songcurator.cli import build_parser
from songcurator.ingest import IngestOptions, ingest_song
from songcurator.ingest.audio_chords import (
    AcousticAnalysis,
    AcousticChordSegment,
    analyze_audio_file,
    analyze_audio_samples,
    estimate_voicing_for_segment,
    estimate_voicings_for_spoken_chords,
)
from songcurator.ingest.audio_in import (
    TranscriptSegment,
    corroborate_spoken_and_acoustic,
    ingest_audio_file,
    parse_tutorial_transcript,
    parse_vtt_subtitles,
)
from songcurator.ingest.contract import LineDraft, normalize_match_key
from songcurator.ingest.tools import run_tool, tool_path
from songcurator.ingest.video_in import (
    FrameObservation,
    OcrWord,
    _invert_pgm_file,
    _merge_ocr_paired_lines,
    _pair_ocr_chord_and_lyric_line,
    analyze_ocr_tsv,
    ingest_local_video,
)
from songcurator.review import generate_review_proposal
from songcurator.sheet import ChordPlacement, parse_sheet

ROOT = Path(__file__).resolve().parents[1]
TSV_HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"


def _make_tsv(items: list[tuple[str, int, int, int, int, float]]) -> str:
    rows = [TSV_HEADER.rstrip("\n")]
    for idx, (text, left, top, width, height, conf) in enumerate(items, start=1):
        rows.append(f"5\t1\t1\t1\t1\t{idx}\t{left}\t{top}\t{width}\t{height}\t{conf}\t{text}")
    return "\n".join(rows) + "\n"


def _synth_midi(midis: list[int], *, dur_s: float = 2.0, sr: int = 16000):
    import numpy as np

    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    sig = np.zeros_like(t)
    for m in midis:
        f = 440.0 * (2.0 ** ((m - 69) / 12.0))
        sig += 0.55 * np.sin(2.0 * np.pi * f * t)
        sig += 0.25 * np.sin(2.0 * np.pi * 2.0 * f * t)
        sig += 0.10 * np.sin(2.0 * np.pi * 3.0 * f * t)
    return sig / (np.max(np.abs(sig)) + 1e-6) * 0.5


class SpokenAndVttOptimizationTests(unittest.TestCase):
    def test_youtube_rolling_vtt_deduplicates_progressive_and_freeze_cues(self) -> None:
        rolling_vtt = (
            "WEBVTT\n"
            "Kind: captions\n"
            "Language: es\n\n"
            "00:00:00.000 --> 00:00:02.119 align:start position:0%\n"
            " \n"
            "hola<00:00:00.570><c> amigos</c><00:00:00.900><c> bienvenidos</c>\n\n"
            "00:00:02.119 --> 00:00:02.129 align:start position:0%\n"
            "hola amigos bienvenidos\n"
            " \n\n"
            "00:00:02.129 --> 00:00:05.150 align:start position:0%\n"
            "hola amigos bienvenidos\n"
            "este<00:00:02.600><c> tema</c><00:00:03.100><c> lo</c><00:00:03.500><c> toco</c><00:00:04.000><c> en</c><00:00:04.500><c> mi</c><00:00:04.900><c> menor</c>\n\n"
            "00:00:05.150 --> 00:00:05.160 align:start position:0%\n"
            "este tema lo toco en mi menor\n"
            " \n\n"
            "00:00:05.160 --> 00:00:08.500 align:start position:0%\n"
            "este tema lo toco en mi menor\n"
            "lo<00:00:05.500><c> transportó</c><00:00:06.100><c> el</c><00:00:06.600><c> segundo</c><00:00:07.200><c> traste</c>\n"
        )
        segments = parse_vtt_subtitles(rolling_vtt)
        self.assertEqual(len(segments), 3)
        self.assertEqual(segments[0].start, 0.0)
        self.assertEqual(segments[0].text, "hola amigos bienvenidos")
        self.assertEqual(segments[1].text, "este tema lo toco en mi menor")
        self.assertEqual(segments[2].text, "lo transportó el segundo traste")

        tut = parse_tutorial_transcript(segments)
        self.assertEqual(tut.capo, 2)
        self.assertEqual([c for _, c in tut.chords], ["Em"])

    def test_la_quinta_string_references_do_not_false_trigger_a5(self) -> None:
        segments = [
            TranscriptSegment(0.0, 4.0, "Vamos a hacer un la menor y bajamos desde la quinta"),
            TranscriptSegment(5.0, 9.0, "Luego las tres juntas junto con la quinta al mismo tiempo"),
            TranscriptSegment(10.0, 14.0, "Ahora tocamos la quinta al aire y cerramos en si séptima"),
            TranscriptSegment(15.0, 19.0, "En el puente hacemos un si quinta y también un mi quinta"),
        ]
        tut = parse_tutorial_transcript(segments)
        chords = [c for _, c in tut.chords]
        self.assertNotIn("A5", chords)
        self.assertEqual(chords, ["Am", "B7", "B5", "E5"])

    def test_inline_whisper_chord_symbols_and_capo_transporto(self) -> None:
        segments = [
            TranscriptSegment(0.0, 4.0, "I Am ready at 6 Am to teach this song"),
            TranscriptSegment(5.0, 9.0, "Lo transporto al tercer traste y tocamos Em7, F#m, B7 y Cadd9"),
        ]
        tut = parse_tutorial_transcript(segments)
        self.assertEqual(tut.capo, 3)
        self.assertEqual([c for _, c in tut.chords], ["Em7", "F#m", "B7", "Cadd9"])

    def test_capo_aware_corroboration_and_undeclared_tuning_hint(self) -> None:
        # Case 1: Capo 2 declared -> Em/Am/B7 spoken matches F#m/Bm/C#7 sounding!
        tut_capo = parse_tutorial_transcript([
            TranscriptSegment(0.0, 4.0, "Transporto al segundo traste y tocamos mi menor, la menor y si séptima"),
        ])
        acoustic_fsm = AcousticAnalysis(
            estimated_key="F#m",
            key_confidence=0.82,
            tuning_offset_cents=0.0,
            segments=(),
            top_chords=("F#m", "Bm", "C#7"),
            mean_confidence=0.80,
            voiced_ratio=0.9,
            notes=(),
        )
        notes = corroborate_spoken_and_acoustic(tut_capo, acoustic_fsm)
        self.assertTrue(any("transpuestos +2 semitonos por cejilla 2" in n and "Em (→F#m)" in n for n in notes))
        self.assertFalse(any("solo nombrados en voz" in n for n in notes))

        # Case 2: No capo declared, guitar tuned D Standard (-2 semitones): Em/C/G/D spoken vs Dm/Bb/F/C sounding.
        tut_dstd = parse_tutorial_transcript([
            TranscriptSegment(0.0, 4.0, "Play E minor, C major, G major, D major"),
        ])
        acoustic_dm = AcousticAnalysis(
            estimated_key="Dm",
            key_confidence=0.85,
            tuning_offset_cents=0.0,
            segments=(),
            top_chords=("Dm", "Bb", "F", "C"),
            mean_confidence=0.82,
            voiced_ratio=0.9,
            notes=(),
        )
        notes_hint = corroborate_spoken_and_acoustic(tut_dstd, acoustic_dm)
        self.assertTrue(any("afinación 2 semitono(s) abajo (-2 semitonos)" in n for n in notes_hint))


class AcousticOptimizationTests(unittest.TestCase):
    def test_capo_aware_voicing_and_speech_masking(self) -> None:
        import numpy as np

        sr = 16000
        # Open Em shape (022000) played with Capo 2 sounds like F#m: F#2=42, C#3=49, F#3=54, A3=57, C#4=61, F#4=66.
        guitar = _synth_midi([42, 49, 54, 57, 61, 66], dur_s=2.0, sr=sr)
        # Prepend 1.5s of unrelated dissonant noise marked as speech interval.
        rng = np.random.default_rng(7)
        speech_noise = rng.normal(0.0, 0.3, size=int(sr * 1.5)).astype(np.float32)
        combined = np.concatenate([speech_noise, guitar])

        ranked = estimate_voicing_for_segment(
            combined,
            0.0,
            3.5,
            "Em",
            sample_rate=sr,
            capo=2,
            speech_intervals=[(0.0, 1.5)],
        )
        self.assertTrue(ranked)
        self.assertEqual(ranked[0].voicing.frets_str, "022000")
        self.assertEqual(ranked[0].voicing.position_label, "posición abierta")

    def test_analyze_audio_file_emits_explicit_truncation_warning(self) -> None:
        audio = _synth_midi([40, 47, 52, 55, 59], dur_s=2.2)
        res = analyze_audio_file(
            Path("long_tutorial.mp4"),
            samples=audio,
            total_duration_s=4200.0,
            truncated=True,
            max_duration_s=1800,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIsNotNone(res.warning)
        self.assertIn("acotado a los primeros 30 min", res.warning or "")
        self.assertTrue(any("70:00" in n for n in res.notes))

    def test_single_audio_decode_reused_in_audio_and_video_ingest(self) -> None:
        audio = _synth_midi([40, 47, 52, 55, 59], dur_s=2.2)
        fake_segs = [TranscriptSegment(0.0, 2.0, "Tocamos mi menor")]

        with tempfile.TemporaryDirectory() as tmp:
            mp3 = Path(tmp) / "demo.mp3"
            mp3.write_bytes(b"ID3")
            with mock.patch(
                "songcurator.ingest.audio_in.decode_audio_to_float32_16k",
                return_value=(audio, 2.2, False, None),
            ) as mock_dec, mock.patch(
                "songcurator.ingest.audio_in.transcribe_media",
                return_value=(fake_segs, []),
            ), mock.patch(
                "songcurator.ingest.audio_chords.decode_audio_to_float32_16k",
                side_effect=AssertionError("audio_chords no debió re-decodificar el archivo"),
            ):
                res = ingest_audio_file(mp3)
                self.assertEqual(mock_dec.call_count, 1)
                self.assertEqual(res.adapter, "audio")

            vid = Path(tmp) / "demo.mp4"
            vid.write_bytes(b"mp4")
            with mock.patch(
                "songcurator.ingest.video_in.decode_audio_to_float32_16k",
                return_value=(audio, 2.2, False, None),
            ) as mock_vdec, mock.patch(
                "songcurator.ingest.video_in.transcribe_media",
                return_value=(fake_segs, []),
            ), mock.patch(
                "songcurator.ingest.audio_chords.decode_audio_to_float32_16k",
                side_effect=AssertionError("audio_chords no debió re-decodificar el video"),
            ):
                vres = ingest_local_video(vid, video_ocr=False)
                self.assertEqual(mock_vdec.call_count, 1)
                self.assertEqual(vres.adapter, "video-spoken")

    def test_spoken_voicings_zooms_into_matching_acoustic_segment(self) -> None:
        import numpy as np

        sr = 16000
        # 0..2s: G chord, 2..4s: Open C7 (x32310) -> C3=48, E3=52, Bb3=58, C4=60, E4=64
        g_part = _synth_midi([43, 47, 50, 55, 59, 67], dur_s=2.0, sr=sr)
        c7_part = _synth_midi([48, 52, 58, 60, 64], dur_s=2.0, sr=sr)
        samples = np.concatenate([g_part, c7_part])
        fake_ac = AcousticAnalysis(
            estimated_key="C",
            key_confidence=0.8,
            tuning_offset_cents=0.0,
            segments=(
                AcousticChordSegment(0.0, 2.0, "G", 0.9),
                AcousticChordSegment(2.0, 4.0, "C7", 0.92),
            ),
            top_chords=("C7", "G"),
            mean_confidence=0.91,
            voiced_ratio=1.0,
            notes=(),
        )
        notes = estimate_voicings_for_spoken_chords(
            Path("unused.mp3"),
            [(0.5, "C7")],
            samples=samples,
            acoustic=fake_ac,
        )
        self.assertEqual(len(notes), 1)
        self.assertIn("x32310", notes[0])


class VideoOcrAndReconcileOptimizationTests(unittest.TestCase):
    def test_compound_section_header_is_rejected_as_lyric(self) -> None:
        items = [
            ("A", 100, 100, 30, 24, 95.0),
            ("B", 220, 100, 30, 24, 95.0),
            ("C#m", 340, 100, 55, 24, 95.0),
            ("Introducción", 100, 140, 140, 24, 95.0),
            ("-", 250, 140, 15, 24, 95.0),
            ("Introducción", 275, 140, 140, 24, 95.0),
        ]
        obs = analyze_ocr_tsv(_make_tsv(items), timestamp=16.0)
        self.assertEqual(obs.paired_lines, ())
        self.assertEqual(obs.chords, ("A", "B", "C#m"))

    def test_ocr_anchoring_uses_proportional_character_widths(self) -> None:
        # In "iiiimmmm" (width 160, left 100): in Arial, 4x 'i' = 0.8888 em, 4x 'm' = 3.332 em (total 4.2208 em).
        # The boundary between 'i' and 'm' (offset 4) sits at ~21% of the width (x ~ 133.7),
        # whereas uniform division would put offset 4 at 50% (x = 180) and place x=134 at offset 2!
        cword = OcrWord("B7", left=134, top=60, width=30, height=24, conf=95.0)
        lword = OcrWord("iiiimmmm", left=100, top=100, width=160, height=24, conf=95.0)
        line = _pair_ocr_chord_and_lyric_line([("B7", cword)], [lword], timestamp=10.0)
        self.assertEqual(line.chords[0].offset, 4)

    def test_temporal_fuzzy_consensus_merges_partial_and_noisy_ocr_lines(self) -> None:
        p1 = LineDraft(
            text="Perdona si te",
            chords=(ChordPlacement("E", 0, 0, 0, "Perdona"),),
            timestamp=38.0,
        )
        p2 = LineDraft(
            text="Perdona si te hago llorar",
            chords=(
                ChordPlacement("E", 0, 0, 0, "Perdona"),
                ChordPlacement("F#m", 20, 4, 0, "llorar"),
            ),
            timestamp=40.0,
        )
        p3 = LineDraft(
            text="Perdona si te hago lIorar",  # minor OCR typo l/I within 18s window
            chords=(ChordPlacement("E", 0, 0, 0, "Perdona"),),
            timestamp=42.0,
        )
        observations = [
            FrameObservation(38.0, (), (p1,), ()),
            FrameObservation(40.0, (), (p2,), ()),
            FrameObservation(42.0, (), (p3,), ()),
        ]
        merged = _merge_ocr_paired_lines(observations)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].text, "Perdona si te hago llorar")
        self.assertEqual([c.chord for c in merged[0].chords], ["E", "F#m"])
        self.assertEqual(merged[0].timestamp, 38.0)

    def test_pgm_inversion_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "dark.pgm"
            dst = Path(tmp) / "inv.pgm"
            src.write_bytes(b"P5\n2 2\n255\n" + bytes([0, 10, 200, 255]))
            _invert_pgm_file(src, dst)
            self.assertEqual(dst.read_bytes(), b"P5\n2 2\n255\n" + bytes([255, 245, 55, 0]))

    @unittest.skipUnless(tool_path("ffmpeg") and tool_path("tesseract"), "requires ffmpeg and tesseract")
    def test_two_pass_ocr_reads_white_text_on_dark_background(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "dark_overlay.mp4"
            run_tool(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=800x240:d=2:r=2",
                    "-vf", (
                        "drawtext=text='Am          G':x=80:y=60:fontsize=36:fontcolor=white,"
                        "drawtext=text='Canto para probar':x=80:y=120:fontsize=36:fontcolor=white"
                    ),
                    str(video),
                ],
                timeout=30,
            )
            res = ingest_local_video(video, ocr_interval=1.0, asr_fallback=False, acoustic_fallback=False)
            self.assertEqual(res.adapter, "video-overlay")
            chords = [c.chord for sec in res.document.sections for ln in sec.lines for c in ln.chords]
            self.assertIn("Am", chords)
            self.assertIn("G", chords)

    def test_reconcile_and_review_match_lines_across_accents_and_punctuation(self) -> None:
        self.assertEqual(normalize_match_key("¡Ódiame, por piedad!"), "odiame por piedad")
        sheet_a = "G               B7          Em\nQue tan sólo, se odia lo querido!\n"
        sheet_b = "C               B7          Em\nQue tan solo se odia lo querido\n"
        with tempfile.TemporaryDirectory() as tmp:
            a_path = Path(tmp) / "doc-a.txt"
            b_path = Path(tmp) / "ocr-b.txt"
            a_path.write_text(sheet_a, encoding="utf-8")
            b_path.write_text(sheet_b, encoding="utf-8")
            summary = ingest_song([str(a_path), str(b_path)], Path(tmp) / "songs", song_id="fuzzy-match")
            self.assertTrue(summary.draft.conflicts)
            self.assertIn("Conflicto de acordes", summary.draft.conflicts[0])
            proposal = generate_review_proposal(summary.song_dir)
            self.assertIn("Conflictos armónicos detectados", proposal)

    def test_sheet_parser_allows_trailing_parenthetical_note_and_double_slash(self) -> None:
        text = (
            "Em        B7  //  (rasgueo suave)\n"
            "Ódiame por piedad yo te lo pido\n"
        )
        sheet = parse_sheet(text, "monospace")
        self.assertEqual(len(sheet.blocks), 1)
        self.assertEqual([c.chord for c in sheet.blocks[0].chords], ["Em", "B7"])
        self.assertEqual(sheet.blocks[0].chords[0].column, 0)
        self.assertEqual(sheet.blocks[0].chords[1].column, 10)

    def test_cli_exposes_asr_model_option(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["ingest", "demo.mp4", "--asr-model", "medium"])
        self.assertEqual(args.asr_model, "medium")


if __name__ == "__main__":
    unittest.main()
