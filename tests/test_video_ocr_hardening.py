from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from songcurator.ingest.audio_chords import AcousticAnalysis, AcousticChordSegment
from songcurator.ingest.audio_in import TranscriptSegment
from songcurator.ingest.video_in import (
    OcrWord,
    _strip_vertical_string_labels,
    analyze_ocr_tsv,
    download_and_ingest_youtube,
    ingest_local_video,
)

TSV_HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"


def _make_tsv(items: list[tuple[str, int, int, int, int, float]]) -> str:
    rows = [TSV_HEADER.rstrip("\n")]
    for idx, (text, left, top, width, height, conf) in enumerate(items, start=1):
        rows.append(f"5\t1\t1\t1\t1\t{idx}\t{left}\t{top}\t{width}\t{height}\t{conf}\t{text}")
    return "\n".join(rows) + "\n"


class VideoOcrHardeningTests(unittest.TestCase):
    def test_horizontal_tuning_headers_are_not_parsed_as_chords(self) -> None:
        cases = [
            ["E", "A", "D", "G", "B", "e"],
            ["e", "B", "G", "D", "A", "E"],
            ["E", "A", "D", "G", "B", "E"],
            ["E", "B", "G", "D", "A", "E"],
            ["B", "G", "D", "A", "E"],
            ["E", "A", "D", "G"],
            ["D", "G", "B", "E"],
        ]
        for tokens in cases:
            items = [(tok, 60 + i * 45, 100, 20, 24, 95.0) for i, tok in enumerate(tokens)]
            obs = analyze_ocr_tsv(_make_tsv(items), timestamp=5.0)
            self.assertEqual(obs.chords, (), f"No debió detectar cuerdas horizontales como acordes: {tokens}")
            self.assertEqual(obs.paired_lines, (), f"No debió emparejar cuerdas horizontales: {tokens}")

    def test_horizontal_tuning_header_with_separators_is_rejected(self) -> None:
        tokens = ["E", "|", "A", "|", "D", "|", "G", "|", "B", "|", "E"]
        items = [(tok, 60 + i * 28, 100, 18, 24, 95.0) for i, tok in enumerate(tokens)]
        obs = analyze_ocr_tsv(_make_tsv(items), timestamp=6.0)
        self.assertEqual(obs.chords, ())

    def test_vertical_left_edge_diagram_labels_are_stripped_preserving_chords(self) -> None:
        # Left-edge vertical guitar diagram (e / B / G / D / A / E) with jittered left x within 25px,
        # plus real chord titles A7 above and Dm to the right on the same row as B.
        items = [
            ("A7", 150, 60, 48, 30, 96.0),
            ("e", 50, 100, 16, 22, 92.0),
            ("B", 54, 134, 16, 22, 94.0),
            ("Dm", 190, 134, 52, 26, 95.0),
            ("G", 48, 168, 16, 22, 93.0),
            ("D", 56, 202, 16, 22, 94.0),
            ("A", 51, 236, 16, 22, 95.0),
            ("E", 53, 270, 16, 22, 94.0),
        ]
        obs = analyze_ocr_tsv(_make_tsv(items), timestamp=10.0)
        self.assertEqual(obs.chords, ("A7", "Dm"))
        self.assertEqual(obs.raw_lines, ("A7", "Dm"))

    def test_vertical_low_to_high_and_partial_5_string_stacks_are_stripped(self) -> None:
        # Low-to-high stack (E / A / D / G / B / e)
        low_high = [
            ("E", 40, 100, 16, 20, 92.0),
            ("A", 42, 130, 16, 20, 92.0),
            ("D", 39, 160, 16, 20, 92.0),
            ("G", 41, 190, 16, 20, 92.0),
            ("B", 43, 220, 16, 20, 92.0),
            ("e", 40, 250, 16, 20, 92.0),
            ("C", 180, 90, 26, 28, 96.0),
        ]
        obs1 = analyze_ocr_tsv(_make_tsv(low_high), timestamp=12.0)
        self.assertEqual(obs1.chords, ("C",))

        # High 'e' missed (low confidence in OCR), leaving 5-string B / G / D / A / E stack.
        partial = [
            ("e", 40, 100, 16, 20, 30.0),  # filtered by parse_ocr_tsv confidence
            ("B", 42, 130, 16, 20, 92.0),
            ("G", 41, 160, 16, 20, 92.0),
            ("D", 39, 190, 16, 20, 92.0),
            ("A", 43, 220, 16, 20, 92.0),
            ("E", 40, 250, 16, 20, 92.0),
            ("Em", 170, 90, 48, 28, 96.0),
        ]
        obs2 = analyze_ocr_tsv(_make_tsv(partial), timestamp=14.0)
        self.assertEqual(obs2.chords, ("Em",))

    def test_vertical_diagram_next_to_paired_chord_lyric_line_does_not_pollute(self) -> None:
        items = [
            # Vertical diagram labels along x ~ 40
            ("e", 40, 100, 16, 20, 92.0),
            ("B", 42, 130, 16, 20, 92.0),
            ("G", 41, 160, 16, 20, 92.0),
            ("D", 39, 190, 16, 20, 92.0),
            ("A", 43, 220, 16, 20, 92.0),
            ("E", 40, 250, 16, 20, 92.0),
            # Real paired chord/lyric line to the right
            ("Em", 200, 160, 44, 24, 96.0),
            ("B7", 360, 160, 40, 24, 95.0),
            ("Ódiame", 200, 200, 90, 24, 96.0),
            ("por", 300, 200, 45, 24, 95.0),
            ("piedad", 355, 200, 85, 24, 95.0),
        ]
        obs = analyze_ocr_tsv(_make_tsv(items), timestamp=20.0)
        self.assertEqual(obs.chords, ())
        self.assertEqual(len(obs.paired_lines), 1)
        self.assertEqual(obs.paired_lines[0].text, "Ódiame por piedad")
        self.assertEqual([c.chord for c in obs.paired_lines[0].chords], ["Em", "B7"])

    def test_normal_chord_lines_are_not_falsely_rejected(self) -> None:
        cases = [
            ["E", "A", "B", "E"],
            ["Dm", "G", "C", "F"],
            ["E", "A", "D"],
            ["G", "D", "A"],
            ["C", "G", "Am", "F"],
        ]
        for tokens in cases:
            items = [(tok, 60 + i * 70, 100, 35, 24, 95.0) for i, tok in enumerate(tokens)]
            obs = analyze_ocr_tsv(_make_tsv(items), timestamp=8.0)
            self.assertEqual(list(obs.chords), tokens, f"No debió rechazar línea real de acordes: {tokens}")

    def test_unrelated_chord_far_above_vertical_diagram_is_preserved(self) -> None:
        words = [
            OcrWord("E", 50, 10, 18, 22, 95.0),
            OcrWord("B", 50, 300, 16, 22, 95.0),
            OcrWord("G", 52, 332, 16, 22, 95.0),
            OcrWord("D", 49, 364, 16, 22, 95.0),
            OcrWord("A", 51, 396, 16, 22, 95.0),
            OcrWord("E", 50, 428, 16, 22, 95.0),
        ]
        kept = _strip_vertical_string_labels(words)
        self.assertEqual([(w.text, w.top) for w in kept], [("E", 10)])

    def test_local_spoken_video_always_emits_video_spoken_draft_warning(self) -> None:
        fake_segments = [
            TranscriptSegment(0.0, 5.0, "Empezamos en Mi menor y luego Si séptima"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "tutorial.mp4"
            vid.write_bytes(b"dummy")
            with mock.patch("songcurator.ingest.video_in.transcribe_media", return_value=(fake_segments, [])), mock.patch(
                "songcurator.ingest.video_in.analyze_audio_file", return_value=None
            ):
                res = ingest_local_video(vid, video_ocr=False)
            self.assertEqual(res.adapter, "video-spoken")
            self.assertTrue(any(i.code == "video-spoken-draft" and i.severity == "warning" for i in res.issues))

    def test_local_video_acoustic_only_emits_video_spoken_draft_warning(self) -> None:
        fake_acoustic = AcousticAnalysis(
            estimated_key="Em",
            key_confidence=0.82,
            tuning_offset_cents=0.0,
            segments=(AcousticChordSegment(0.0, 2.0, "Em", 0.9),),
            top_chords=("Em",),
            mean_confidence=0.9,
            voiced_ratio=0.8,
            notes=(),
            warning=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "audio_only.mp4"
            vid.write_bytes(b"dummy")
            with mock.patch("songcurator.ingest.video_in.transcribe_media", return_value=([], [])), mock.patch(
                "songcurator.ingest.video_in.analyze_audio_file", return_value=fake_acoustic
            ):
                res = ingest_local_video(vid, video_ocr=False)
            self.assertEqual(res.adapter, "video-spoken")
            self.assertTrue(any(i.code == "video-spoken-draft" and i.severity == "warning" for i in res.issues))

    def test_youtube_spoken_video_always_emits_video_spoken_draft_warning(self) -> None:
        fake_info = json.dumps({"title": "Tutorial Demo", "uploader": "Canal", "description": ""})
        fake_segments = [TranscriptSegment(0.0, 4.0, "Cejilla en el traste 2 con La menor")]
        with tempfile.TemporaryDirectory() as tmp:
            sources_dir = Path(tmp) / "sources"
            sources_dir.mkdir()
            (sources_dir / "yt-abc123.mp4").write_bytes(b"dummy")
            fake_proc = mock.Mock(stdout=fake_info, returncode=0)
            with mock.patch("songcurator.ingest.video_in.require_tool"), mock.patch(
                "songcurator.ingest.video_in.run_tool", return_value=fake_proc
            ), mock.patch("songcurator.ingest.video_in.transcribe_media", return_value=(fake_segments, [])), mock.patch(
                "songcurator.ingest.video_in.analyze_audio_file", return_value=None
            ), mock.patch(
                "songcurator.ingest.video_in.estimate_voicings_for_spoken_chords", return_value=[]
            ):
                _, _, res = download_and_ingest_youtube(
                    "https://www.youtube.com/watch?v=abc123",
                    sources_dir,
                    video_ocr=False,
                )
            self.assertEqual(res.adapter, "youtube-spoken")
            self.assertTrue(any(i.code == "video-spoken-draft" and i.severity == "warning" for i in res.issues))


if __name__ == "__main__":
    unittest.main()
