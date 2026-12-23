from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from unittest import mock

from songcurator.cli import main
from songcurator.ingest import IngestOptions, ingest_song
from songcurator.ingest.audio_chords import (
    AcousticAnalysis,
    AcousticChordSegment,
    analyze_audio_samples,
    estimate_voicing_for_segment,
    generate_voicings_for_chord,
)
from songcurator.ingest.audio_in import (
    TranscriptSegment,
    corroborate_spoken_and_acoustic,
    parse_tutorial_transcript,
)
from songcurator.ingest.tab_search import (
    build_search_queries,
    render_search_markdown,
    score_candidate,
    search_tabs,
)
from songcurator.ingest.video_in import _is_dark_frame, _parse_crop_spec, analyze_ocr_tsv
from songcurator.review import clean_reference_query, generate_review_proposal
from songcurator.tablature import (
    parse_ascii_tab,
    parse_pdf_tab_text,
    render_alphatex,
    render_ascii_tab,
)
from songcurator.validate import validate_chordpro

ROOT = Path(__file__).resolve().parents[1]
ODIAME = ROOT / "songs" / "odiame"


class TablatureLaneTests(unittest.TestCase):
    def test_ascii_tab_parses_chords_multidigit_frets_and_techniques(self) -> None:
        ascii_tab = (
            "Capo 2\n"
            "Tempo: 96\n"
            "e|---0---3h5---|---12---|\n"
            "B|---1---0-----|---10---|\n"
            "G|---0---------|--------|\n"
            "D|---2---------|--------|\n"
            "A|---3---------|--------|\n"
            "E|---x---------|--------|\n"
        )
        track = parse_ascii_tab(ascii_tab, title="Demo Solo", artist="Guitarrista")
        self.assertEqual(track.capo, 2)
        self.assertEqual(track.tempo, 96)
        self.assertEqual(len(track.measures), 2)
        atex = render_alphatex(track)
        self.assertIn('\\title "Demo Solo"', atex)
        self.assertIn("\\capo 2", atex)
        self.assertIn("\\tempo 96", atex)
        self.assertIn("(0.1 1.2 0.3 2.4 3.5 x.6)", atex)
        self.assertIn("3.1{h}", atex)
        self.assertIn("(12.1 10.2)", atex)

        re_ascii = render_ascii_tab(track)
        self.assertIn("e|", re_ascii)
        self.assertIn("12", re_ascii)
        self.assertEqual(validate_chordpro(f"{{start_of_tab: Solo}}\n{re_ascii}{{end_of_tab}}\n"), [])

    def test_pdf_numeric_staff_parses_to_alphatex(self) -> None:
        pdf_sample = (
            "      Home\n"
            "   Mac DeMarco\n"
            "  Capo. fret 2\n"
            "       0   0   0   0                2   2\n"
            "       1   1   1   1                2   4\n"
            "s.guit.0   0   0   0                2   2\n"
            "       2   2   2   2                2   4\n"
            "       0   0   0   0                4   2\n"
            "                                    2   2\n"
        )
        track = parse_pdf_tab_text(pdf_sample)
        self.assertEqual(track.title, "Home")
        self.assertEqual(track.artist, "Mac DeMarco")
        self.assertEqual(track.capo, 2)
        self.assertGreaterEqual(len(track.measures), 2)
        atex = render_alphatex(track)
        self.assertIn("(0.1 1.2 0.3 2.4 0.5)", atex)

    def test_cli_tab_export_writes_alphatex_and_chordpro(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "solo.txt"
            src.write_text(
                "e|---0---2---3---|\n"
                "B|---1---3---0---|\n"
                "G|---0---2---0---|\n"
                "D|---2---0---0---|\n"
                "A|---3-------2---|\n"
                "E|-----------3---|\n",
                encoding="utf-8",
            )
            out_atex = Path(tmp) / "solo.atex"
            out_cho = Path(tmp) / "solo.cho"
            self.assertEqual(main(["tab-export", str(src), "--format", "alphatex", "--out", str(out_atex)]), 0)
            self.assertEqual(main(["tab-export", str(src), "--format", "chordpro", "--out", str(out_cho)]), 0)
            self.assertIn("\\tuning E4 B3 G3 D3 A2 E2", out_atex.read_text(encoding="utf-8"))
            self.assertEqual(validate_chordpro(out_cho.read_text(encoding="utf-8")), [])


class TabSearchTests(unittest.TestCase):
    def test_query_generation_and_candidate_scoring(self) -> None:
        queries = build_search_queries("Cuando Llora Mi Guitarra", artist="Augusto Polo Campos", kind="tab")
        self.assertTrue(any("tablatura" in q for q in queries))
        s1, _ = score_candidate(
            "Cuando Llora Mi Guitarra tab solo guitarra",
            "https://acordes.lacuerda.net/augusto/cuando_llora_mi_guitarra.shtml",
            "tablatura punteo guitarra",
            song_title="Cuando Llora Mi Guitarra",
            kind="tab",
        )
        s2, _ = score_candidate(
            "Receta de pasta",
            "https://example.org/pasta",
            "cocina italiana",
            song_title="Cuando Llora Mi Guitarra",
            kind="tab",
        )
        self.assertGreater(s1, s2)

    def test_search_tabs_ranks_mocked_html_and_detects_captcha_without_bypass(self) -> None:
        fake_html = (
            '<html><body>'
            '<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Facordes.lacuerda.net%2Fd%2Fdemo">'
            'Cuando Llora Mi Guitarra - Acordes y Tab</a>'
            '<a class="result__snippet">Tablatura y punteo de guitarra</a>'
            '</body></html>'
        )
        report = search_tabs(
            "Cuando Llora Mi Guitarra",
            kind="tab",
            check_robots=False,
            fetcher=lambda _url: fake_html,
        )
        self.assertEqual(len(report.candidates), 1)
        self.assertEqual(report.candidates[0].domain, "acordes.lacuerda.net")
        md = render_search_markdown(report)
        self.assertIn("Aprobación humana requerida", md)
        self.assertIn("acordes.lacuerda.net", md)

        # Anti-bot / CAPTCHA gate must stop cleanly and report a warning.
        blocked = search_tabs(
            "Cuando Llora Mi Guitarra",
            kind="tab",
            check_robots=False,
            fetcher=lambda _url: "<html>Please verify you are human - CAPTCHA</html>",
        )
        self.assertEqual(blocked.candidates, ())
        self.assertTrue(any("CAPTCHA" in w for w in blocked.warnings))


class ReviewAndSkillsTests(unittest.TestCase):
    def test_review_proposal_is_readonly_and_reports_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.txt"
            b = Path(tmp) / "b.txt"
            a.write_text("G               B7          Em\nQue tan sólo se odia lo querido\n", encoding="utf-8")
            b.write_text("C               B7          Em\nQue tan sólo se odia lo querido\n", encoding="utf-8")
            summary = ingest_song([str(a), str(b)], Path(tmp) / "songs", song_id="rev-demo")
            before_ver = (summary.song_dir / "versions" / "principal.yaml").read_text(encoding="utf-8")

            proposal = generate_review_proposal(summary.song_dir)
            self.assertIn("Propuesta de revisión y fusión", proposal)
            self.assertIn("Conflictos armónicos detectados", proposal)
            self.assertIn("Que tan sólo se odia lo querido", proposal)
            # Rule 4: review MUST NOT modify canonical YAML!
            self.assertEqual((summary.song_dir / "versions" / "principal.yaml").read_text(encoding="utf-8"), before_ver)

            out_md = Path(tmp) / "proposal.md"
            self.assertEqual(main(["review", str(summary.song_dir), "--out", str(out_md)]), 0)
            self.assertTrue(out_md.is_file())

    def test_video_crop_presets_and_dark_frame_detection(self) -> None:
        self.assertEqual(_parse_crop_spec("bottom"), "crop=iw:ih*0.42:0:ih*0.58")
        self.assertEqual(_parse_crop_spec("640:140:0:220"), "crop=640:140:0:220")
        self.assertIsNone(_parse_crop_spec("full"))
        self.assertTrue(_is_dark_frame(bytes([10] * 100)))
        self.assertFalse(_is_dark_frame(bytes([240] * 100)))

    def test_video_ocr_rejects_beat_counts_tab_frets_and_section_headers_as_lyrics(self) -> None:
        header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        cases = [
            # Beat count under chords (Play The Part style)
            ["1", "2", "3", "4", "1", "2", "3", "4"],
            # TAB frets + hammer-on / pull-off (Bother / Innuendo style)
            ["21", "H", "H", "P", "P", "2", "H", "P", "P"],
            ["11", "13", "&", "15", "16", "17"],
            # Staff OCR noise
            ["I=====I", "\\_", "/", "=", "="],
            # Section heading
            ["PRE-CHORUS"],
            # Watermark
            ["Created", "with", "Guitar", "Pro"],
            # Guitar Pro pick strokes (up/down arrows read as v / n / mynm)
            ["v", "n", "v", "n", "nynm", "v", "n", "v"],
        ]
        for tokens in cases:
            rows = ["5\t1\t1\t1\t1\t1\t100\t100\t40\t24\t95\tD", "5\t1\t1\t1\t1\t2\t200\t100\t45\t24\t94\tG6"]
            for i, tok in enumerate(tokens, start=1):
                rows.append(f"5\t1\t1\t1\t2\t{i}\t{80 + i * 30}\t140\t25\t24\t90\t{tok}")
            obs = analyze_ocr_tsv(header + "\n".join(rows), timestamp=14.0)
            self.assertEqual(obs.paired_lines, (), f"No debió emparejar como letra: {tokens}")
            self.assertEqual(obs.chords, ("D", "G6"), f"Debió conservar los acordes limpios para: {tokens}")

    def test_four_curation_skills_exist(self) -> None:
        for name in ("curar-lote", "buscar-tablatura", "leer-tutorial-hablado", "revisar-overlay", "proponer-fusion"):
            skill_file = ROOT / "skills" / name / "SKILL.md"
            self.assertTrue(skill_file.is_file(), f"Falta skill {name}")

    def test_spoken_only_video_falls_back_to_audio_asr_and_builds_draft(self) -> None:
        fake_segments = [
            TranscriptSegment(0.0, 5.0, "Para la mano derecha tocamos un bajo, puede ser la sexta, la quinta o la cuarta"),
            TranscriptSegment(5.0, 10.0, "En la estrofa ponemos cejilla en el traste 2 en tres cuartos"),
            TranscriptSegment(11.0, 16.0, "Mi menor, si 7, mi 7, la menor, re 7, sol. Y luego F sharp minor"),
            TranscriptSegment(17.0, 22.0, "Para el estribillo pasamos a Do mayor"),
        ]
        analysis = parse_tutorial_transcript(fake_segments)
        self.assertEqual(analysis.capo, 2)
        self.assertEqual(analysis.time, "3/4")
        # Must NOT misread "la sexta" (6th string) as A6, and MUST capture bare ", sol." as G.
        self.assertEqual([ch for _, ch in analysis.chords], ["Em", "B7", "E7", "Am", "D7", "G", "F#m", "C"])
        self.assertEqual([cue for _, cue in analysis.section_cues], ["estrofa", "estribillo"])

        with tempfile.TemporaryDirectory() as tmp:
            fake_vid = Path(tmp) / "tutorial_hablado.mp4"
            fake_vid.write_bytes(b"dummy-mp4")
            with mock.patch("songcurator.ingest.video_in.transcribe_media", return_value=(fake_segments, [])):
                summary = ingest_song(
                    [str(fake_vid)],
                    Path(tmp) / "songs",
                    song_id="tutorial-hablado",
                    options=IngestOptions(video_ocr=False),
                    build=True,
                )
            self.assertEqual(summary.extractions[0].adapter, "video-spoken")
            self.assertIsNotNone(summary.build_result)
            self.assertTrue((summary.song_dir / "extracted" / "tutorial-hablado.transcript.txt").is_file())
            cho = next((summary.song_dir / "exports").glob("*.cho")).read_text(encoding="utf-8")
            self.assertIn("{capo: 2}", cho)
            self.assertIn("{time: 3/4}", cho)
            self.assertIn("[Em] [B7] [E7] [Am] [D7] [G] [F#m] [C]", cho)
            proposal = generate_review_proposal(summary.song_dir)
            self.assertIn("Evidencia hablada y análisis acústico", proposal)

    def test_acoustic_chord_estimator_identifies_guitar_chords_and_rejects_noise(self) -> None:
        import numpy as np

        sr = 16000

        def synth_chord(freqs_hz: list[float], dur_s: float = 2.0) -> np.ndarray:
            t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
            sig = np.zeros_like(t)
            for f in freqs_hz:
                # Guitar-like additive harmonics (fundamental + 2nd + 3rd)
                sig += 0.50 * np.sin(2.0 * np.pi * f * t)
                sig += 0.25 * np.sin(2.0 * np.pi * 2.0 * f * t)
                sig += 0.12 * np.sin(2.0 * np.pi * 3.0 * f * t)
            return sig / (np.max(np.abs(sig)) + 1e-6) * 0.5

        # Em (E2, B2, E3, G3, B3), Am (A2, E3, A3, C4, E4), G (G2, B2, D3, G3, D4), Em
        em = synth_chord([82.41, 123.47, 164.81, 196.00, 246.94], 2.2)
        am = synth_chord([110.00, 164.81, 220.00, 261.63, 329.63], 2.2)
        g_maj = synth_chord([98.00, 123.47, 146.83, 196.00, 293.66], 2.2)
        audio = np.concatenate([em, am, g_maj, em])

        res = analyze_audio_samples(audio, sample_rate=sr)
        detected = [seg.chord for seg in res.segments]
        self.assertEqual(detected, ["Em", "Am", "G", "Em"])
        self.assertGreater(res.mean_confidence, 0.70)
        self.assertIn(res.estimated_key, {"Em", "G"})

        # Pure white noise must be gated out cleanly with a warning.
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 0.1, size=sr * 3).astype(np.float32)
        noise_res = analyze_audio_samples(noise, sample_rate=sr)
        self.assertEqual(noise_res.segments, ())
        self.assertIsNotNone(noise_res.warning)

    def test_exact_pitch_distinguishes_c7_open_vs_high_fret_voicing(self) -> None:
        import numpy as np

        sr = 16000

        def midi_to_hz(m: int) -> float:
            return 440.0 * (2.0 ** ((m - 69) / 12.0))

        def synth_midi(midis: list[int], dur_s: float = 2.0) -> np.ndarray:
            t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
            sig = np.zeros_like(t)
            for m in midis:
                f = midi_to_hz(m)
                sig += 0.60 * np.sin(2.0 * np.pi * f * t)
                sig += 0.20 * np.sin(2.0 * np.pi * 2.0 * f * t)
            return sig / (np.max(np.abs(sig)) + 1e-6) * 0.5

        voicings = generate_voicings_for_chord("C7")
        self.assertGreaterEqual(len(voicings), 3)

        # Open C7 (x32310): C3=48, E3=52, Bb3=58, C4=60, E4=64
        open_c7_audio = synth_midi([48, 52, 58, 60, 64])
        open_ranked = estimate_voicing_for_segment(open_c7_audio, 0.0, 2.0, "C7", sample_rate=sr)
        self.assertEqual(open_ranked[0].voicing.frets_str, "x32310")
        self.assertIn("{define: C7 base-fret 1 frets x 3 2 3 1 0}", open_ranked[0].voicing.chordpro_define())

        # High D7-shape C7 at fret 10 (xx-10-12-11-12): C4=60, G4=67, Bb4=70, E5=76
        high_c7_audio = synth_midi([60, 67, 70, 76])
        high_ranked = estimate_voicing_for_segment(high_c7_audio, 0.0, 2.0, "C7", sample_rate=sr)
        self.assertEqual(high_ranked[0].voicing.frets_str, "x-x-10-12-11-12")
        self.assertIn("traste 10", high_ranked[0].voicing.position_label)

    def test_spoken_slash_voicing_and_acoustic_corroboration(self) -> None:
        segs = [
            TranscriptSegment(0.0, 4.0, "Ponemos si quinta y el acorde de Sol con bajo en Fa sostenido"),
            TranscriptSegment(5.0, 9.0, "Dedo 1 en la segunda cuerda traste 1 para La menor"),
            TranscriptSegment(10.0, 14.0, "Y luego pasamos a Do mayor séptima"),
        ]
        tut = parse_tutorial_transcript(segs)
        self.assertEqual([c for _, c in tut.chords], ["B5", "G/F#", "Am", "Cmaj7"])
        self.assertEqual(len(tut.voicing_cues), 1)

        fake_acoustic = AcousticAnalysis(
            estimated_key="Em",
            key_confidence=0.8,
            tuning_offset_cents=0.0,
            segments=(AcousticChordSegment(0.0, 3.0, "G", 0.85), AcousticChordSegment(3.0, 6.0, "Am", 0.82)),
            top_chords=("G", "Am", "Em"),
            mean_confidence=0.83,
            voiced_ratio=0.9,
            notes=("Tonalidad estimada por audio: Em (confianza 80%).",),
        )
        notes = corroborate_spoken_and_acoustic(tut, fake_acoustic)
        self.assertTrue(any("Acordes corroborados (voz + audio): G/F#, Am." in n for n in notes))
        self.assertTrue(any("Solo nombrados" in n or "solo nombrados" in n for n in notes))
        self.assertEqual(clean_reference_query("Ódiame - Julio Jaramillo tutorial guitarra 🎶"), "Ódiame Julio Jaramillo")


if __name__ == "__main__":
    unittest.main()
