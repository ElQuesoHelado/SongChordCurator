from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from songcurator.chordpro import render_chordpro
from songcurator.ingest.contract import (
    ExtractedDocument,
    IngestIssue,
    LineDraft,
    SectionDraft,
    SourceExtraction,
    SourceMeta,
)
from songcurator.ingest.pdf_in import _extract_score_pdf_chords
from songcurator.ingest.reconcile import _score_extraction, reconcile_extractions
from songcurator.model import load_song
from songcurator.sheet import ChordPlacement
from songcurator.tablature import _is_measure_number_row, parse_pdf_tab_text, render_alphatex


def _make_source_ext(
    source_id: str,
    adapter: str,
    sections: tuple[SectionDraft, ...],
    *,
    kind: str = "text",
    issues: tuple[IngestIssue, ...] = (),
) -> SourceExtraction:
    return SourceExtraction(
        source=SourceMeta(
            id=source_id,
            kind=kind,
            title=f"Fuente {source_id}",
            roles=("chords", "lyrics") if kind == "text" else ("chords", "tab"),
            path=f"sources/{source_id}.{'pdf' if kind == 'pdf' else 'mp3' if kind == 'audio' else 'txt'}",
        ),
        adapter=adapter,
        document=ExtractedDocument(title="Demo", sections=sections),
        issues=issues,
    )


def _chord_line(text: str, chords: list[str]) -> LineDraft:
    placements = tuple(
        ChordPlacement(chord=ch, column=i, before=min(i, len(text.split()) - 1), offset=0, token="")
        for i, ch in enumerate(chords)
    )
    return LineDraft(text=text, chords=placements)


class TabPreservationTests(unittest.TestCase):
    def test_reconcile_preserves_secondary_tab_when_primary_has_chords_and_deduplicates(self) -> None:
        tab_lines = (
            "e|---0---2---3---|",
            "B|---1---3---0---|",
            "G|---0---2---0---|",
            "D|---2---0---0---|",
            "A|---3-------2---|",
            "E|-----------3---|",
        )
        vocal_ext = _make_source_ext(
            "hoja-texto",
            "text",
            (
                SectionDraft(
                    label="Verso 1",
                    kind="verse",
                    lines=(_chord_line("Hola mundo feliz", ["C", "G"]),),
                ),
            ),
        )
        tab_ext = _make_source_ext(
            "solo-pdf",
            "pdf-score",
            (
                SectionDraft(
                    label="Progresión PDF",
                    kind="instrumental",
                    lines=(
                        LineDraft(
                            text="",
                            chords=(ChordPlacement(chord="C", column=0, before=0, offset=0, token=""),),
                        ),
                    ),
                    instrumental=True,
                ),
                SectionDraft(label="Solo Guitarra", kind="tab", tab=tab_lines),
            ),
            kind="pdf",
        )
        dup_tab_ext = _make_source_ext(
            "solo-copia",
            "text",
            (SectionDraft(label="Solo Guitarra", kind="tab", tab=tab_lines),),
        )

        draft = reconcile_extractions(
            [vocal_ext, tab_ext, dup_tab_ext],
            song_id="demo-tab",
            title="Demo Tab",
            language="es",
        )
        self.assertEqual(draft.primary_source_id, "hoja-texto")
        assert draft.version_dict is not None
        sections = draft.version_dict["sections"]
        tab_sections = [s for s in sections.values() if s["kind"] == "tab"]
        verse_sections = [s for s in sections.values() if s["kind"] == "verse"]
        self.assertEqual(len(verse_sections), 1)
        self.assertEqual(len(tab_sections), 1, "Duplicate tab section should be deduplicated")
        self.assertEqual(tab_sections[0]["tab"], list(tab_lines))
        # Verify rendered ChordPro includes BOTH the vocal chord+lyric section AND {start_of_tab}.
        order_ids = [item["section"] for item in draft.version_dict["order"]]
        tab_id = next(k for k, v in sections.items() if v["kind"] == "tab")
        self.assertIn(tab_id, order_ids)
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "demo-tab"
            (song_dir / "versions").mkdir(parents=True)
            (song_dir / "song.yaml").write_text(
                yaml.safe_dump(draft.song_dict, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            (song_dir / "versions" / "principal.yaml").write_text(
                yaml.safe_dump(draft.version_dict, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            song = load_song(song_dir)
            version = song.versions[0]
            cho = render_chordpro(song, version, version.default_variant, "es")
            self.assertIn("[C]Hola [G]mundo feliz", cho)
            self.assertIn("{start_of_tab: Solo Guitarra}", cho)
            self.assertIn("{end_of_tab}", cho)

    def test_reconcile_ranks_pdf_score_ahead_of_audio_and_preserves_tab(self) -> None:
        estimated_chords = tuple(
            ChordPlacement(chord="Am" if i % 2 == 0 else "G", column=i, before=0, offset=0, token="")
            for i in range(64)
        )
        audio_ext = _make_source_ext(
            "mp3-acustico",
            "audio",
            (
                SectionDraft(
                    label="Acordes estimados",
                    kind="instrumental",
                    lines=(LineDraft(text="", chords=estimated_chords),),
                    instrumental=True,
                ),
            ),
            kind="audio",
            issues=(IngestIssue("warning", "asr-draft", "borrador acústico", "demo.mp3"),),
        )
        tab_lines = (
            "e|--5--7--8--|",
            "B|--5--7--8--|",
            "G|--5--7--9--|",
            "D|-----------|",
            "A|-----------|",
            "E|-----------|",
        )
        pdf_ext = _make_source_ext(
            "partitura-gp",
            "pdf-score",
            (
                SectionDraft(
                    label="Progresión extraída del PDF",
                    kind="instrumental",
                    lines=(
                        LineDraft(
                            text="",
                            chords=(ChordPlacement(chord="Am", column=0, before=0, offset=0, token=""),),
                        ),
                    ),
                    instrumental=True,
                ),
                SectionDraft(label="Tablatura extraída del PDF", kind="tab", tab=tab_lines),
            ),
            kind="pdf",
        )

        self.assertGreater(_score_extraction(pdf_ext), _score_extraction(audio_ext))
        draft = reconcile_extractions([audio_ext, pdf_ext], song_id="demo-pdf-audio", title="Demo")
        self.assertEqual(draft.primary_source_id, "partitura-gp")
        assert draft.version_dict is not None
        tab_sections = [s for s in draft.version_dict["sections"].values() if s["kind"] == "tab"]
        self.assertEqual(len(tab_sections), 1)
        self.assertEqual(tab_sections[0]["tab"], list(tab_lines))

    def test_sheet_with_vocal_chords_beats_all_lower_priority_adapters(self) -> None:
        sheet_ext = _make_source_ext(
            "cifra-txt",
            "text",
            (
                SectionDraft(
                    label="Verso",
                    kind="verse",
                    lines=(_chord_line("Una sola linea", ["Em", "B7"]),),
                ),
            ),
        )
        for adapter in ("audio", "youtube-spoken", "video-spoken", "youtube-video", "pdf-score"):
            other_ext = _make_source_ext(
                f"src-{adapter}",
                adapter,
                (
                    SectionDraft(
                        label="Muchas lineas",
                        kind="verse",
                        lines=tuple(_chord_line(f"Linea numero {i}", ["C", "G"]) for i in range(40)),
                    ),
                ),
            )
            self.assertGreater(
                _score_extraction(sheet_ext),
                _score_extraction(other_ext),
                f"text sheet with vocal chords must beat {adapter}",
            )

    def test_measure_number_header_detection_and_pdf_tab_stripping(self) -> None:
        self.assertTrue(_is_measure_number_row("   21        22        23        24"))
        self.assertTrue(_is_measure_number_row("1      2      3      4"))
        self.assertFalse(_is_measure_number_row("0   0   0   0        2   2"))
        self.assertFalse(_is_measure_number_row("1 2 3 4"))
        self.assertFalse(_is_measure_number_row("21        23        24"))
        self.assertFalse(_is_measure_number_row("s.guit. 1        2        3"))

        # 7-row block: measure numbers on row 0 + 6 real guitar string rows.
        pdf_7_rows = (
            "Demo Song\n"
            "Test Artist\n"
            "   21        22        23        24\n"
            "    0         0         0         0\n"
            "    1         3         1         0\n"
            "    0         2         2         0\n"
            "    2         0         2         2\n"
            "    3         0         0         2\n"
            "    0         0         0         0\n"
        )
        track = parse_pdf_tab_text(pdf_7_rows)
        atex = render_alphatex(track)
        for bad in ("21.1", "22.1", "23.1", "24.1"):
            self.assertNotIn(bad, atex)
        # All 6 real strings should be preserved.
        self.assertIn("(0.1 1.2 0.3 2.4 3.5 0.6)", atex)

        # 5-row block: measure numbers on row 0 + 4 real rows.
        pdf_5_rows = (
            "Demo Bass\n"
            "Test Artist\n"
            "   13          14          15          16\n"
            "    5           7           5           3\n"
            "    5           7           5           3\n"
            "    7           7           5           3\n"
            "    5           5           3           1\n"
        )
        track5 = parse_pdf_tab_text(pdf_5_rows)
        atex5 = render_alphatex(track5)
        for bad in ("13.1", "14.1", "15.1", "16.1"):
            self.assertNotIn(bad, atex5)
        self.assertIn("(5.1 5.2 7.3 5.4)", atex5)

    def test_extract_score_pdf_chords_emits_both_chords_and_tab_section(self) -> None:
        sample = (
            "      Solo Study\n"
            "   Artist Name\n"
            "  Standard tuning\n"
            "    Am7          G           \ue262\n"
            "                            F m7      B7\n"
            "   21        22        23        24\n"
            "    0         0         0         0\n"
            "    1         1         1         1\n"
            "    0         0         0         0\n"
            "    2         2         2         2\n"
            "    0         0         0         0\n"
            "    3         3         3         3\n"
        )
        doc = _extract_score_pdf_chords(sample, fallback_title="Solo Study")
        inst_secs = [s for s in doc.sections if s.instrumental]
        tab_secs = [s for s in doc.sections if s.kind == "tab"]
        self.assertEqual(len(inst_secs), 1)
        self.assertEqual([c.chord for c in inst_secs[0].lines[0].chords], ["Am7", "G", "F#m7", "B7"])
        self.assertEqual(len(tab_secs), 1)
        self.assertTrue(any(ln.startswith("e|") for ln in tab_secs[0].tab))
        self.assertFalse(any("21" in ln or "22" in ln for ln in tab_secs[0].tab))

    def test_real_repo_pdfs_strip_measure_number_headers(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        for rel in (
            "songs/mother-the-wall-live/sources/mother-the-wall-live.pdf",
            "songs/shine-on-you-crazy-diamond-full/sources/shine-on-you-crazy-diamond-full.pdf",
        ):
            pdf_path = repo_root / rel
            if not pdf_path.is_file():
                continue
            text = subprocess.run(
                ["pdftotext", "-layout", str(pdf_path), "-"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            track = parse_pdf_tab_text(text)
            self.assertGreater(len(track.measures), 0)
            atex = render_alphatex(track)
            for bad in ("21.1", "22.1", "23.1", "24.1"):
                self.assertNotIn(bad, atex, f"{rel} should not emit {bad}")


if __name__ == "__main__":
    unittest.main()
