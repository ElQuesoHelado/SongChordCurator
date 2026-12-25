from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from songcurator.cli import build_parser
from songcurator.ingest import ingest_song
from songcurator.ingest.audio_chords import analyze_audio_samples
from songcurator.ingest.gp_in import ingest_gp_file, parse_gpif_xml
from songcurator.ingest.layout_detect import _map_font_family, choose_layout
from songcurator.ingest.tools import tool_path
from songcurator.ingest.video_in import (
    _enhance_pgm_contrast,
    _rapidocr_results_to_words,
    analyze_ocr_words,
)
from songcurator.metrics import ARIAL_BOLD, CALIBRI, TIMES_NEW_ROMAN, get_layout, load_ttf_layout
from songcurator.tablature import parse_pdf_bbox_xml, parse_tablature_file, render_alphatex, render_ascii_tab

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_GPIF = """<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score>
    <Title>Demo Solo GP</Title>
    <Artist>Test Guitarist</Artist>
    <WordsAndMusic>Composer Name</WordsAndMusic>
  </Score>
  <MasterTrack>
    <Automations>
      <Automation>
        <Type>Tempo</Type>
        <Value>112 2</Value>
      </Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0">
      <Name>Lead Guitar</Name>
      <Properties>
        <Property name="Tuning">
          <Pitches>40 45 50 55 59 64</Pitches>
        </Property>
        <Property name="CapoFret">
          <Fret>2</Fret>
        </Property>
        <Property name="DiagramCollection">
          <Items>
            <Item id="c1" name="Em">
              <Diagram stringCount="6" baseFret="1">
                <Fret string="0" fret="0"/>
                <Fret string="1" fret="2"/>
                <Fret string="2" fret="2"/>
                <Fret string="3" fret="0"/>
                <Fret string="4" fret="0"/>
                <Fret string="5" fret="0"/>
              </Diagram>
            </Item>
          </Items>
        </Property>
      </Properties>
    </Track>
  </Tracks>
  <MasterBars>
    <MasterBar>
      <Time>4/4</Time>
      <Bars>0</Bars>
    </MasterBar>
    <MasterBar>
      <Time>4/4</Time>
      <Bars>1</Bars>
    </MasterBar>
  </MasterBars>
  <Bars>
    <Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar>
    <Bar id="1"><Voices>1 -1 -1 -1</Voices></Bar>
  </Bars>
  <Voices>
    <Voice id="0"><Beats>0 1</Beats></Voice>
    <Voice id="1"><Beats>2</Beats></Voice>
  </Voices>
  <Beats>
    <Beat id="0"><Rhythm ref="r4"/><Chord>c1</Chord><Notes>0 1</Notes></Beat>
    <Beat id="1"><Rhythm ref="r8"/><Notes>2</Notes></Beat>
    <Beat id="2"><Rhythm ref="r2"/><Notes>3</Notes></Beat>
  </Beats>
  <Notes>
    <Note id="0">
      <Properties>
        <Property name="String"><String>0</String></Property>
        <Property name="Fret"><Fret>0</Fret></Property>
      </Properties>
    </Note>
    <Note id="1">
      <Properties>
        <Property name="String"><String>5</String></Property>
        <Property name="Fret"><Fret>12</Fret></Property>
        <Property name="Bended"><Enable/></Property>
      </Properties>
    </Note>
    <Note id="2">
      <Properties>
        <Property name="String"><String>4</String></Property>
        <Property name="Fret"><Fret>10</Fret></Property>
        <Property name="HopoOrigin"><Enable/></Property>
      </Properties>
    </Note>
    <Note id="3">
      <Properties>
        <Property name="String"><String>3</String></Property>
        <Property name="Fret"><Fret>9</Fret></Property>
        <Property name="Muted"><Enable/></Property>
      </Properties>
    </Note>
  </Notes>
  <Rhythms>
    <Rhythm id="r2"><NoteValue>Half</NoteValue></Rhythm>
    <Rhythm id="r4"><NoteValue>Quarter</NoteValue></Rhythm>
    <Rhythm id="r8"><NoteValue>Eighth</NoteValue></Rhythm>
  </Rhythms>
</GPIF>
"""


def _synth_midi(midis: list[int], *, dur_s: float = 2.0, sr: int = 16000, bass_boost: float = 1.0):
    import numpy as np

    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    sig = np.zeros_like(t)
    low_m = min(midis)
    for m in midis:
        f = 440.0 * (2.0 ** ((m - 69) / 12.0))
        amp = 0.55 * (bass_boost if m == low_m else 1.0)
        sig += amp * np.sin(2.0 * np.pi * f * t)
        sig += 0.22 * np.sin(2.0 * np.pi * 2.0 * f * t)
        sig += 0.10 * np.sin(2.0 * np.pi * 3.0 * f * t)
    return sig / (np.max(np.abs(sig)) + 1e-6) * 0.5


class PdfBboxAndGuitarProTests(unittest.TestCase):
    def test_pdf_bbox_xml_recovers_exact_strings_empty_measure_tied_and_bends(self) -> None:
        bbox_xml = """<html xmlns="http://www.w3.org/1999/xhtml"><body><doc>
        <page width="595" height="842">
          <word xMin="150" yMin="40" xMax="260" yMax="68">Solo Demo</word>
          <word xMin="260" yMin="70" xMax="330" yMax="83">Guitarist</word>
          <word xMin="80" yMin="100" xMax="86" yMax="111">=</word>
          <word xMin="88" yMin="100" xMax="104" yMax="111">120</word>
          <!-- Measure numbers 1, 2, 3 (height 6.6) -->
          <word xMin="52" yMin="126.6" xMax="55" yMax="133.2">1</word>
          <word xMin="150" yMin="126.6" xMax="153" yMax="133.2">2</word>
          <word xMin="270" yMin="126.6" xMax="273" yMax="133.2">3</word>
          <!-- Bend annotation above measure 2 -->
          <word xMin="218" yMin="114.0" xMax="228" yMax="121.5">full</word>
          <!-- String 1..6 spaced by dy=6.4 starting at y=130.2 (0.56*dy below 126.6) -->
          <!-- Measure 1 is intentionally empty (rest) -->
          <!-- Measure 2: fret 12 on string 1 (e), fret 15 bend on string 2 (B), fret 7 on string 3 (G) -->
          <word xMin="170" yMin="130.2" xMax="178" yMax="138.0">12</word>
          <word xMin="220" yMin="136.6" xMax="228" yMax="144.4">15</word>
          <word xMin="240" yMin="143.0" xMax="244" yMax="150.8">7</word>
          <!-- Measure 3: tied (7) on string 3, fret 9 on string 4, dead x on string 5, 0 on string 6 -->
          <word xMin="290" yMin="143.0" xMax="298" yMax="150.8">(7)</word>
          <word xMin="320" yMin="149.4" xMax="324" yMax="157.2">9</word>
          <word xMin="350" yMin="155.8" xMax="354" yMax="163.6">x</word>
          <word xMin="350" yMin="162.2" xMax="354" yMax="170.0">0</word>
        </page>
        </doc></body></html>"""

        track = parse_pdf_bbox_xml(bbox_xml)
        self.assertEqual(track.tempo, 120)
        self.assertEqual(len(track.measures), 3)
        # Measure 1 is empty rest
        self.assertEqual(track.measures[0].beats, ())
        # Measure 2: string 1=12, string 2=15 with bend, string 3=7
        m2_notes = [b.notes[0] for b in track.measures[1].beats]
        self.assertEqual([(n.string, n.fret, n.technique) for n in m2_notes], [(1, 12, None), (2, 15, "b"), (3, 7, None)])
        # Measure 3: tied (7) on string 3, 9 on string 4, simultaneous x on string 5 + 0 on string 6
        self.assertTrue(track.measures[2].beats[0].notes[0].tied)
        self.assertEqual(track.measures[2].beats[2].notes[0].dead, True)
        self.assertEqual(track.measures[2].beats[2].notes[1].string, 6)

        atex = render_alphatex(track)
        self.assertIn(":1 r |", atex)
        self.assertIn("15.2{b}", atex)
        self.assertIn("-.3", atex)
        self.assertIn("(x.5 0.6)", atex)

    @unittest.skipUnless(tool_path("pdftotext"), "requires pdftotext")
    def test_real_comfortably_numb_pdf_bbox_extracts_171_measures(self) -> None:
        pdf = ROOT / "songs" / "comfortably-numb-pulse-uncut" / "sources" / "comfortably-numb-pulse-uncut.pdf"
        if not pdf.is_file():
            self.skipTest("local PDF not present")
        track = parse_tablature_file(pdf)
        self.assertEqual(track.tempo, 120)
        self.assertEqual(len(track.measures), 171)
        # Measure 1 is rest, measure 2 has fret 16 on string 4 (D)
        self.assertEqual(track.measures[0].beats, ())
        self.assertEqual(track.measures[1].beats[0].notes[0].string, 4)
        self.assertEqual(track.measures[1].beats[0].notes[0].fret, 16)

    def test_native_guitar_pro_gp_zip_ingestion_and_alphatex_durations(self) -> None:
        track, meta = parse_gpif_xml(SAMPLE_GPIF)
        self.assertEqual(track.title, "Demo Solo GP")
        self.assertEqual(track.artist, "Test Guitarist")
        self.assertEqual(track.tempo, 112)
        self.assertEqual(track.capo, 2)
        self.assertEqual(track.tuning, ("E4", "B3", "G3", "D3", "A2", "E2"))
        self.assertEqual(len(track.measures), 2)
        self.assertEqual(meta["time"], "4/4")
        self.assertEqual(meta["chords"], ["Em"])
        self.assertIn("Em base-fret 1 frets 0 2 2 0 0 0", meta["defines"])

        atex = render_alphatex(track)
        self.assertIn(":4 (12.1{b} 0.6) :8 10.2{h} |", atex)
        self.assertIn(":2 x.3 |", atex)

        with tempfile.TemporaryDirectory() as tmp:
            gp_path = Path(tmp) / "demo_solo.gp"
            with zipfile.ZipFile(gp_path, "w") as zf:
                zf.writestr("Content/score.gpif", SAMPLE_GPIF)
            res = ingest_gp_file(gp_path)
            self.assertEqual(res.adapter, "guitar-pro")
            self.assertTrue(res.document.has_tabs)
            self.assertTrue(res.document.has_chords)

            summary = ingest_song([str(gp_path)], Path(tmp) / "songs", song_id="gp-demo", build=True)
            self.assertIsNotNone(summary.build_result)
            cho = next((summary.song_dir / "exports").glob("*.cho")).read_text(encoding="utf-8")
            self.assertIn("{start_of_tab:", cho)
            self.assertIn("{tempo: 112}", cho)
            self.assertIn("{capo: 2}", cho)
            self.assertIn("{define: Em base-fret 1 frets 0 2 2 0 0 0}", cho)


class TypographyMetricsTests(unittest.TestCase):
    def test_builtin_calibri_times_and_arial_bold_layouts(self) -> None:
        self.assertEqual(get_layout("Calibri"), CALIBRI)
        self.assertEqual(get_layout("Carlito"), CALIBRI)
        self.assertEqual(get_layout("Times New Roman"), TIMES_NEW_ROMAN)
        self.assertEqual(get_layout("Arial Bold"), ARIAL_BOLD)
        self.assertEqual(_map_font_family("Calibri"), "Calibri")
        self.assertEqual(_map_font_family("Times New Roman"), "Times New Roman")
        self.assertEqual(_map_font_family("Arial Bold"), "Arial Bold")
        # Unknown font like Roboto must NOT be silently coerced to Arial.
        self.assertIsNone(_map_font_family("Roboto"))

        # Calibri space is narrower than Arial space, so spaces measure differently.
        self.assertLess(CALIBRI.char_width(" "), get_layout("Arial").char_width(" "))
        # auto-detection chooses a valid supported layout without error.
        choice = choose_layout("Em        B7\nHola mundo bello\n")
        self.assertIn(choice.layout.name, {"monospace", "Arial", "Calibri", "Times New Roman"})

    def test_load_ttf_layout_from_system_font(self) -> None:
        ttf = Path("/usr/share/fonts/liberation/LiberationSans-Regular.ttf")
        if not ttf.is_file():
            self.skipTest("LiberationSans-Regular.ttf not present")
        loaded = load_ttf_layout(ttf)
        self.assertTrue(loaded.is_proportional)
        self.assertAlmostEqual(loaded.char_width("a"), 0.5562, places=3)
        self.assertAlmostEqual(loaded.char_width(" "), 0.2778, places=3)
        self.assertEqual(get_layout(str(ttf)), loaded)


class CqtHpssAndSlashBassTests(unittest.TestCase):
    def test_cqt_hpss_recognizes_sus4_dim_m7_and_resists_percussive_clicks(self) -> None:
        import numpy as np

        sr = 16000
        # Dsus4 (D3=50, A3=57, D4=62, G4=67), Bdim (B2=47, D3=50, F3=53, B3=59), Am7 (A2=45, E3=52, G3=55, C4=60, E4=64)
        dsus4 = _synth_midi([50, 57, 62, 67], dur_s=2.2, sr=sr)
        bdim = _synth_midi([47, 50, 53, 59], dur_s=2.2, sr=sr)
        am7 = _synth_midi([45, 52, 55, 60, 64], dur_s=2.2, sr=sr)
        audio = np.concatenate([dsus4, bdim, am7])
        # Inject brief broadband percussive impulses every 0.5s to verify 2D HPSS resilience.
        rng = np.random.default_rng(99)
        for pos in range(4000, len(audio) - 200, 8000):
            audio[pos : pos + 160] += rng.normal(0.0, 0.35, size=160).astype(np.float32)

        res = analyze_audio_samples(audio, sample_rate=sr)
        detected = [seg.chord for seg in res.segments]
        self.assertEqual(detected, ["Dsus4", "Bdim", "Am7"])

    def test_slash_bass_detection_identifies_c_over_g_and_d_over_f_sharp(self) -> None:
        import numpy as np

        sr = 16000
        # C/G: prominent G2=43 in bass + C4=60, E4=64, G4=67 in upper register
        c_over_g = _synth_midi([43, 60, 64, 67], dur_s=2.2, sr=sr, bass_boost=1.8)
        # D/F#: prominent F#2=42 in bass + D4=62, F#4=66, A4=69 in upper register
        d_over_fs = _synth_midi([42, 62, 66, 69], dur_s=2.2, sr=sr, bass_boost=1.8)
        audio = np.concatenate([c_over_g, d_over_fs])

        res = analyze_audio_samples(audio, sample_rate=sr)
        detected = [seg.chord for seg in res.segments]
        self.assertEqual(detected, ["C/G", "D/F#"])


class VideoOcrLevel2Tests(unittest.TestCase):
    def test_enhance_pgm_contrast_stretches_low_contrast_and_preserves_high_contrast(self) -> None:
        # Low-contrast pixels in [90..150] -> stretched across [0..255]
        low = bytes([90] * 100 + [120] * 100 + [150] * 100)
        stretched = _enhance_pgm_contrast(low)
        self.assertEqual(min(stretched), 0)
        self.assertEqual(max(stretched), 255)

        # Already high-contrast [0..255] -> returned unchanged (fast path)
        high = bytes([0] * 100 + [128] * 100 + [255] * 100)
        same = _enhance_pgm_contrast(high)
        self.assertIs(same, high)

    def test_rapidocr_polygon_adapter_pairs_chords_and_lyrics(self) -> None:
        detections = [
            ([[100, 100], [140, 100], [140, 124], [100, 124]], "Em", 0.96),
            ([[260, 100], [295, 100], [295, 124], [260, 124]], "B7", 0.94),
            ([[100, 140], [340, 140], [340, 164], [100, 164]], "Ódiame por piedad", 0.95),
        ]
        words = _rapidocr_results_to_words(detections)
        obs = analyze_ocr_words(words, timestamp=15.0)
        self.assertEqual(len(obs.paired_lines), 1)
        self.assertEqual(obs.paired_lines[0].text, "Ódiame por piedad")
        self.assertEqual([c.chord for c in obs.paired_lines[0].chords], ["Em", "B7"])

    def test_cli_exposes_ocr_engine_option(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["ingest", "demo.mp4", "--ocr-engine", "rapidocr"])
        self.assertEqual(args.ocr_engine, "rapidocr")

    def test_vtt_language_priority_prefers_requested_language_over_english(self) -> None:
        from songcurator.ingest.video_in import _select_preferred_vtt

        files = [Path("youtube.en.vtt"), Path("youtube.es.vtt")]
        self.assertEqual(_select_preferred_vtt(files, "es"), Path("youtube.es.vtt"))
        self.assertEqual(_select_preferred_vtt(files, "en"), Path("youtube.en.vtt"))

    def test_ocr_filters_sidebar_chords_diagram_mute_rows_and_trailing_noise(self) -> None:
        from songcurator.ingest.video_in import OcrWord

        # Right-hand chord badge 'A' at x=1984 sits outside lyric span (100..650) and must NOT be glued onto lyric.
        words = [
            OcrWord("Em", 120, 100, 40, 24, 95.0),
            OcrWord("B7", 450, 100, 38, 24, 94.0),
            OcrWord("A", 1984, 100, 25, 24, 92.0),
            OcrWord("Que", 120, 140, 60, 24, 96.0),
            OcrWord("los", 190, 140, 45, 24, 96.0),
            OcrWord("viajantes", 245, 140, 140, 24, 95.0),
            OcrWord("se", 395, 140, 35, 24, 96.0),
            OcrWord("van", 440, 140, 55, 24, 96.0),
            OcrWord("a", 505, 140, 20, 24, 96.0),
            OcrWord("atrasar", 535, 140, 115, 24, 96.0),
            OcrWord("-", 660, 140, 12, 24, 80.0),
            OcrWord("j", 680, 140, 12, 24, 70.0),
        ]
        obs = analyze_ocr_words(words, timestamp=162.0)
        self.assertEqual(len(obs.paired_lines), 1)
        self.assertEqual([c.chord for c in obs.paired_lines[0].chords], ["Em", "B7"])
        self.assertEqual(obs.paired_lines[0].text, "Que los viajantes se van a atrasar")

        # Diagram mute prefix + CTA ("x O o Busca al Final") must be rejected as lyric.
        cta_words = [
            OcrWord("Am", 1820, 100, 40, 24, 95.0),
            OcrWord("x", 1800, 140, 14, 22, 90.0),
            OcrWord("O", 1820, 140, 16, 22, 90.0),
            OcrWord("o", 1840, 140, 14, 22, 90.0),
            OcrWord("Busca", 1860, 140, 70, 22, 92.0),
            OcrWord("al", 1935, 140, 25, 22, 92.0),
            OcrWord("Final", 1965, 140, 60, 22, 92.0),
        ]
        obs2 = analyze_ocr_words(cta_words, timestamp=48.0)
        self.assertEqual(obs2.paired_lines, ())

    def test_english_spoken_context_extracts_bare_chords_without_article_false_positive(self) -> None:
        from songcurator.ingest.audio_in import TranscriptSegment, parse_tutorial_transcript

        segs = [
            TranscriptSegment(0.0, 4.0, "So we have a C chord, then we go back to D and move to G"),
            TranscriptSegment(5.0, 9.0, "Walk to a friend and then play A seven sus 4"),
        ]
        tut = parse_tutorial_transcript(segs)
        self.assertEqual([c for _, c in tut.chords], ["C", "D", "G", "A7sus4"])


if __name__ == "__main__":
    unittest.main()
