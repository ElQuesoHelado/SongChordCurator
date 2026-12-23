from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from songcurator.alignment import check_alignment
from songcurator.builder import check_song
from songcurator.chordpro import render_chordpro
from songcurator.cli import main
from songcurator.ingest import IngestError, IngestOptions, add_sources_to_song, classify_input, ingest_song
from songcurator.ingest.audio_in import ingest_audio_file, parse_tutorial_transcript, parse_vtt_subtitles
from songcurator.ingest.chordpro_in import extract_chordpro
from songcurator.ingest.chords_text import extract_text_sheet
from songcurator.ingest.docx_in import ingest_docx_file
from songcurator.ingest.pdf_in import _extract_score_pdf_chords, _is_score_or_tab_pdf
from songcurator.ingest.tools import run_tool, tool_path
from songcurator.ingest.video_in import analyze_ocr_tsv
from songcurator.ingest.web_in import extract_html_sheet, google_doc_id
from songcurator.model import ModelError, load_song
from songcurator.sheet import normalize_latin_chord, parse_sheet
from songcurator.validate import validate_chordpro

ROOT = Path(__file__).resolve().parents[1]
ODIAME = ROOT / "songs" / "odiame"


def _make_docx(path: Path, paragraphs: list[str], font: str = "Arial") -> None:
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:docDefaults><w:rPrDefault><w:rPr>"
        f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}"/>'
        "</w:rPr></w:rPrDefault></w:docDefaults></w:styles>"
    )
    body = "".join(
        f"<w:p><w:r><w:t>{p.replace('&', '&amp;').replace('<', '&lt;')}</w:t></w:r></w:p>"
        for p in paragraphs
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/styles.xml", styles_xml)
        archive.writestr("word/document.xml", doc_xml)


class CoreHardeningTests(unittest.TestCase):
    def test_model_rejects_boolean_as_int_and_unknown_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "odiame"
            shutil.copytree(ODIAME, song_dir, ignore=shutil.ignore_patterns("exports", "report.md"))
            ver = song_dir / "versions" / "rayna-cover.yaml"
            orig = ver.read_text(encoding="utf-8")

            ver.write_text(orig.replace("capo: 0", "capo: true"), encoding="utf-8")
            with self.assertRaises(ModelError):
                load_song(song_dir)

            ver.write_text(orig.replace("{sol: G, do: C}", "{sol: G, do: C, extra: Am}"), encoding="utf-8")
            with self.assertRaises(ModelError):
                load_song(song_dir)

    def test_subtitle_joins_multiple_parts_with_middle_dot(self) -> None:
        from dataclasses import replace

        song = load_song(ODIAME)
        v1 = song.versions[0]
        v2 = replace(v1, id="otra", label="Versión acústica")
        multi = replace(song, versions=[v1, v2])
        rendered = render_chordpro(multi, v1, "sol", "es")
        self.assertIn("{subtitle: Cover de Rayna (vals criollo) · Video · Sol}", rendered)

    def test_latin_chords_convert_without_false_positives(self) -> None:
        self.assertEqual(normalize_latin_chord("Mim"), "Em")
        self.assertEqual(normalize_latin_chord("Si7"), "B7")
        self.assertEqual(normalize_latin_chord("Fa#m"), "F#m")
        self.assertEqual(normalize_latin_chord("Re/Fa#"), "D/F#")
        sheet = parse_sheet("Mim      Si7      Mim\nMi vida, la noche si tú estás\n")
        self.assertEqual(len(sheet.blocks), 1)
        self.assertEqual([c.chord for c in sheet.blocks[0].chords], ["Em", "B7", "Em"])
        # Spanish lyric words alone must not be parsed as chord lines.
        lyric_only = parse_sheet("Mi la si\nOtra línea de letra\n")
        self.assertEqual(lyric_only.blocks, [])

    def test_blank_line_between_chords_and_lyrics_is_parsed(self) -> None:
        md = (
            "[Intro]\n\n"
            "G6 Em Am7 X2\n\n"
            "[Verse]\n\n"
            "G6               Em          Am7\n\n"
            "I'd say, see you later, if I thought i'd see you later\n"
        )
        sheet = parse_sheet(md, "monospace")
        self.assertEqual(len(sheet.instrumental_lines), 1)
        self.assertEqual(sheet.instrumental_lines[0].chords, ["G6", "Em", "Am7"])
        self.assertEqual(sheet.instrumental_lines[0].repeat, 2)
        self.assertEqual(len(sheet.blocks), 1)
        self.assertEqual(sheet.blocks[0].section_label, "Verse")
        self.assertEqual([c.chord for c in sheet.blocks[0].chords], ["G6", "Em", "Am7"])

    def test_alignment_does_not_crash_on_binary_pdf_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "demo"
            shutil.copytree(ODIAME, song_dir, ignore=shutil.ignore_patterns("exports", "report.md"))
            fake_pdf = song_dir / "sources" / "partitura.pdf"
            fake_pdf.write_bytes(b"%PDF-1.7\n\xff\xfe\x00\x80binary")
            sy = song_dir / "song.yaml"
            sy.write_text(
                sy.read_text(encoding="utf-8").replace(
                    "path: sources/texto-corregido.txt",
                    "path: sources/partitura.pdf",
                ).replace("kind: text", "kind: pdf"),
                encoding="utf-8",
            )
            song = load_song(song_dir)
            # Must not raise UnicodeDecodeError.
            issues = check_alignment(song, song_dir)
            self.assertIsInstance(issues, list)


class FormatAdaptersTests(unittest.TestCase):
    def test_classify_all_input_types(self) -> None:
        self.assertEqual(classify_input("https://www.youtube.com/watch?v=w5KkKteJK8o"), "youtube")
        self.assertEqual(classify_input("https://youtu.be/w5KkKteJK8o"), "youtube")
        self.assertEqual(classify_input("https://docs.google.com/document/d/abc123XYZ/edit"), "google-doc")
        self.assertEqual(classify_input("https://example.com/song.html"), "web")
        self.assertEqual(classify_input("demo.cho"), "chordpro")
        self.assertEqual(classify_input("demo.md"), "markdown")
        self.assertEqual(classify_input("demo.txt"), "text")
        self.assertEqual(classify_input("demo.docx"), "docx")
        self.assertEqual(classify_input("demo.pdf"), "pdf")
        self.assertEqual(classify_input("demo.mp4"), "video")
        self.assertEqual(classify_input("demo.mp3"), "audio")

    def test_ingest_odiame_text_auto_detects_arial_and_builds_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = ingest_song(
                [str(ODIAME / "sources" / "texto-corregido.txt")],
                Path(tmp),
                song_id="odiame-auto",
                build=True,
            )
            self.assertEqual(summary.extractions[0].source.layout, "Arial")
            self.assertEqual(summary.validation_issues, ())
            self.assertIsNotNone(summary.build_result)
            cho = (summary.song_dir / "exports" / "odiame-auto--principal--es--principal.cho").read_text(encoding="utf-8")
            self.assertIn("[Em]Ódiame por pie[B7]dad yo te lo [Em]pido", cho)
            self.assertIn("Porque el ren[B7]cor hiere menos que el o[Em]lvido", cho)
            self.assertTrue((summary.song_dir / "extracted" / "texto-corregido.json").is_file())

    def test_ingest_markdown_with_sections_tabs_and_capo(self) -> None:
        md = (
            "# Cancion Demo\n\n"
            "Capo 3\n\n"
            "G: 320003\n\n"
            "[Intro]\n\n"
            "Em B7 Em x2\n\n"
            "[Verse]\n\n"
            "Em        B7\n\n"
            "Hola a todos aquí\n\n"
            "[Solo]\n\n"
            "e|---0---2---3---|\n"
            "B|---0---0---0---|\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.md"
            src.write_text(md, encoding="utf-8")
            out_dir = Path(tmp) / "songs"
            summary = ingest_song([str(src)], out_dir, build=True)
            self.assertEqual(summary.song_id, "cancion-demo")
            self.assertEqual([i for i in summary.validation_issues if i.severity == "error"], [])
            cho = next((summary.song_dir / "exports").glob("*.cho")).read_text(encoding="utf-8")
            self.assertIn("{capo: 3}", cho)
            self.assertIn("{start_of_intro: Intro}", cho)
            self.assertIn("[Em] [B7] [Em]", cho)
            self.assertIn("{start_of_tab: Solo}", cho)
            self.assertEqual(validate_chordpro(cho), [])

    def test_ingest_chordpro_roundtrip_and_strict_alignment(self) -> None:
        cho_src = ODIAME / "exports" / "odiame--rayna-cover--es--sol.cho"
        with tempfile.TemporaryDirectory() as tmp:
            summary = ingest_song([str(cho_src)], Path(tmp), song_id="odiame-reimport", build=True)
            self.assertEqual(summary.validation_issues, ())
            self.assertIsNotNone(summary.build_result)
            exported = next((summary.song_dir / "exports").glob("*.cho")).read_text(encoding="utf-8")
            self.assertIn("[Em]Ódiame por pie[B7]dad yo te lo [Em]pido", exported)

    def test_ingest_docx_detects_font_from_styles_xml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = Path(tmp) / "prueba.docx"
            _make_docx(
                docx_path,
                [
                    "Em              B7               Em",
                    "Ódiame por piedad yo te lo pido",
                ],
                font="Arial",
            )
            res = ingest_docx_file(docx_path)
            self.assertEqual(res.adapter, "docx")
            self.assertEqual(res.layout, "Arial")
            self.assertEqual(len(res.document.lines), 1)
            self.assertEqual([c.chord for c in res.document.lines[0].chords], ["Em", "B7", "Em"])

            summary = ingest_song([str(docx_path)], Path(tmp) / "songs", song_id="prueba-docx", build=True)
            self.assertEqual([i for i in summary.validation_issues if i.severity == "error"], [])
            self.assertIsNotNone(summary.build_result)

    def test_score_pdf_extracts_chords_including_smufl_accidentals(self) -> None:
        sample = (
            "      Home\n"
            "   Mac DeMarco\n"
            "  Standard tuning\n"
            "  Capo. fret 2\n"
            "    Am7          G           \ue262\n"
            "                            F m7      B7\n"
            "    0 0 0 0 0 0\n"
            "    1 1 1 1 1 1\n"
            "    0 0 0 0 0 0\n"
            "    2 2 2 2 2 2\n"
            "    0 0 0 0 0 0\n"
            "    3 3 3 3 3 3\n"
        )
        self.assertTrue(_is_score_or_tab_pdf(["GPBravura", "ArialMT"], sample))
        doc = _extract_score_pdf_chords(sample, fallback_title="Home")
        self.assertEqual(doc.title, "Home")
        self.assertEqual(doc.artist, "Mac DeMarco")
        self.assertEqual(doc.capo, 2)
        chords = [c.chord for c in doc.lines[0].chords]
        self.assertEqual(chords, ["Am7", "G", "F#m7", "B7"])

    def test_html_extractor_reads_pre_chord_sheet(self) -> None:
        raw_html = (
            "<html><head><title>Mi Cancion - Acordes</title></head>"
            "<body><script>var x=1;</script><pre>\n"
            "Em        B7\n"
            "Hola a todos\n"
            "</pre></body></html>"
        )
        res = extract_html_sheet(raw_html, where="demo.html")
        self.assertEqual(res.title, "Mi Cancion - Acordes")
        self.assertTrue(res.document.has_chords)
        self.assertEqual([c.chord for c in res.document.lines[0].chords], ["Em", "B7"])
        self.assertEqual(google_doc_id("https://docs.google.com/document/d/1-2hsj84ddbD5UlJ/edit"), "1-2hsj84ddbD5UlJ")

    def test_video_ocr_tsv_pairs_chords_over_lyrics_and_standalone_boxes(self) -> None:
        # TSV format: level page block par line word left top width height conf text
        header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        paired_tsv = header + "\n".join([
            "5\t1\t1\t1\t1\t1\t100\t100\t40\t24\t95\tEm",
            "5\t1\t1\t1\t1\t2\t260\t100\t35\t24\t92\tB7",
            "5\t1\t1\t1\t2\t1\t100\t140\t70\t24\t96\tHola",
            "5\t1\t1\t1\t2\t2\t180\t140\t20\t24\t95\ta",
            "5\t1\t1\t1\t2\t3\t220\t140\t80\t24\t94\ttodos",
        ])
        obs = analyze_ocr_tsv(paired_tsv, timestamp=12.0)
        self.assertEqual(len(obs.paired_lines), 1)
        line = obs.paired_lines[0]
        self.assertEqual(line.text, "Hola a todos")
        self.assertEqual([c.chord for c in line.chords], ["Em", "B7"])
        self.assertEqual(line.chords[0].before, 0)
        self.assertEqual(line.chords[1].before, 2)

        badge_tsv = header + "5\t1\t1\t1\t1\t1\t50\t40\t60\t36\t90\tAm7\n"
        obs2 = analyze_ocr_tsv(badge_tsv, timestamp=24.0)
        self.assertEqual(obs2.chords, ("Am7",))

    @unittest.skipUnless(tool_path("ffmpeg") and tool_path("tesseract"), "requires ffmpeg and tesseract")
    def test_end_to_end_local_video_overlay_ocr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "overlay_demo.mp4"
            # Generate a 2-second white video with crisp black chords + lyrics rendered by ffmpeg.
            run_tool(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=white:s=800x240:d=2:r=2",
                    "-vf", (
                        "drawtext=text='Em          B7':x=80:y=60:fontsize=36:fontcolor=black,"
                        "drawtext=text='Hola a todos aqui':x=80:y=120:fontsize=36:fontcolor=black"
                    ),
                    str(video),
                ],
                timeout=30,
            )
            summary = ingest_song(
                [str(video)],
                Path(tmp) / "songs",
                song_id="video-demo",
                options=IngestOptions(ocr_interval=1.0),
                build=True,
            )
            self.assertTrue((summary.song_dir / "extracted" / "overlay-demo.json").is_file())
            extracted = json.loads((summary.song_dir / "extracted" / "overlay-demo.json").read_text(encoding="utf-8"))
            self.assertEqual(extracted["adapter"], "video-overlay")
            chords_found = [
                c["chord"]
                for sec in extracted["document"]["sections"]
                for ln in sec["lines"]
                for c in ln["chords"]
            ]
            self.assertIn("Em", chords_found)
            self.assertIn("B7", chords_found)

    def test_vtt_and_spoken_tutorial_transcript_analysis(self) -> None:
        vtt = (
            "WEBVTT\n\n"
            "00:00:05.000 --> 00:00:10.000\n"
            "Vamos a poner la cejilla en el traste 2 en compás de tres cuartos\n\n"
            "00:00:11.000 --> 00:00:16.000\n"
            "Empezamos con Mi menor luego Si séptima y Fa sostenido menor\n"
        )
        segments = parse_vtt_subtitles(vtt)
        self.assertEqual(len(segments), 2)
        analysis = parse_tutorial_transcript(segments)
        self.assertEqual(analysis.capo, 2)
        self.assertEqual(analysis.time, "3/4")
        self.assertEqual([ch for _, ch in analysis.chords], ["Em", "B7", "F#m"])

    def test_audio_without_asr_warns_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp3 = Path(tmp) / "demo.mp3"
            mp3.write_bytes(b"ID3dummy")
            with mock.patch.dict(sys.modules, {"faster_whisper": None}), mock.patch(
                "songcurator.ingest.audio_in.tool_path", return_value=None
            ):
                res = ingest_audio_file(mp3)
            self.assertEqual(res.adapter, "audio")
            self.assertTrue(any(i.code == "asr-missing-tool" for i in res.issues))


class ReconciliationAndCliTests(unittest.TestCase):
    def test_reconcile_conflicting_sources_creates_variants_and_review_items(self) -> None:
        sheet_a = "G               B7          Em\nQue tan sólo se odia lo querido\n"
        sheet_b = "C               B7          Em\nQue tan sólo se odia lo querido\n"
        with tempfile.TemporaryDirectory() as tmp:
            a_path = Path(tmp) / "fuente-a.txt"
            b_path = Path(tmp) / "fuente-b.txt"
            a_path.write_text(sheet_a, encoding="utf-8")
            b_path.write_text(sheet_b, encoding="utf-8")
            summary = ingest_song(
                [str(a_path), str(b_path)],
                Path(tmp) / "songs",
                song_id="conflicto-demo",
                build=True,
            )
            self.assertTrue(summary.draft.conflicts)
            self.assertIn("Conflicto de acordes", summary.draft.conflicts[0])
            song = load_song(summary.song_dir)
            self.assertEqual(len(song.sources), 2)
            # Both immutable originals preserved with SHA-256.
            self.assertTrue(all(src.sha256 for src in song.sources))
            # Two variants auto-created from the conflicting sources!
            self.assertEqual(len(song.versions[0].variants), 2)
            self.assertEqual(len(list((summary.song_dir / "exports").glob("*.cho"))), 2)

    def test_lyrics_only_ingest_does_not_invent_chords(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "letra.txt"
            txt.write_text("Solo texto sin acordes\nOtra línea cantada\n", encoding="utf-8")
            summary = ingest_song([str(txt)], Path(tmp) / "songs", song_id="solo-letra")
            self.assertIsNone(summary.draft.version_dict)
            self.assertTrue((summary.song_dir / "song.yaml").is_file())
            self.assertTrue((summary.song_dir / "extracted" / "letra.json").is_file())

    def test_add_source_preserves_existing_canonical_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "odiame"
            shutil.copytree(ODIAME, song_dir, ignore=shutil.ignore_patterns("exports", "report.md"))
            original_version = (song_dir / "versions" / "rayna-cover.yaml").read_text(encoding="utf-8")
            extra = Path(tmp) / "extra.cho"
            extra.write_text("{title: Ódiame}\n[Em]Ódiame por pie[B7]dad\n", encoding="utf-8")

            added = add_sources_to_song(song_dir, [str(extra)])
            self.assertEqual(len(added), 1)
            self.assertEqual(
                (song_dir / "versions" / "rayna-cover.yaml").read_text(encoding="utf-8"),
                original_version,
            )
            song = load_song(song_dir)
            self.assertIn(added[0].source.id, song.sources_by_id)
            self.assertTrue((song_dir / "extracted" / f"{added[0].source.id}.json").is_file())
            # Existing canonical song still checks cleanly!
            _, issues, _ = check_song(song_dir)
            self.assertEqual(issues, [])

    def test_cli_doctor_and_ingest_commands(self) -> None:
        self.assertEqual(main(["doctor"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mini.txt"
            src.write_text("Em       B7\nHola a todos\n", encoding="utf-8")
            rc = main(["ingest", str(src), "--id", "mini-demo", "--out", str(Path(tmp) / "songs"), "--build"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
