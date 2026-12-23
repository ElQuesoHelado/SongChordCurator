from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from songcurator.builder import SongValidationError, build_song, check_song
from songcurator.chordpro import render_chordpro, strip_chords_and_directives
from songcurator.cli import main
from songcurator.metrics import LayoutError, get_layout
from songcurator.model import load_song
from songcurator.sheet import is_chord, parse_sheet
from songcurator.validate import validate_chordpro, validate_song

ROOT = Path(__file__).resolve().parents[1]
ODIAME = ROOT / "songs" / "odiame"


class ChordVocabularyTests(unittest.TestCase):
    def test_accepts_common_chords(self) -> None:
        for chord in [
            "Em", "B7", "F#m7b5", "C/G", "Dsus4", "Amaj7", "G6", "N.C.", "NC",
            "C6/9", "Cm7(b5)", "C(add9)", "B7alt", "E7+", "Dm9", "A#maj7", "F#ø7",
        ]:
            self.assertTrue(is_chord(chord), chord)

    def test_rejects_non_chords(self) -> None:
        for token in ["Hola", "x", "[Em]", "Em]", "Em/G/H", "", "C(hola)", "X2", "Intro"]:
            self.assertFalse(is_chord(token), token)


class SheetParserTests(unittest.TestCase):
    def test_parses_chord_columns_onto_tokens(self) -> None:
        chord_line = f"{'Em':<7}{'B7':<10}Em"  # columns 0, 7 ('todos'), 17 ('amigos')
        sheet = parse_sheet(chord_line + "\nHola a todos mis amigos\n")
        self.assertEqual(len(sheet.blocks), 1)
        block = sheet.blocks[0]
        self.assertEqual(block.text, "Hola a todos mis amigos")
        self.assertEqual(
            [(c.chord, c.before, c.offset, c.token) for c in block.chords],
            [("Em", 0, 0, "Hola"), ("B7", 2, 0, "todos"), ("Em", 4, 0, "amigos")],
        )
        self.assertEqual(block.warnings, [])

    def test_column_past_the_end_anchors_after_last_word(self) -> None:
        sheet = parse_sheet("G                    B7                        Em\nQue tan solo se odia lo querido\n")
        block = sheet.blocks[0]
        self.assertEqual(block.chords[-1].token, "querido")
        self.assertEqual(block.chords[-1].offset, len("querido"))

    def test_chord_inside_word_keeps_character_offset(self) -> None:
        sheet = parse_sheet("Em       B7\nHola a todos\n")  # B7 at column 9, inside 'todos'
        block = sheet.blocks[0]
        self.assertEqual((block.chords[1].before, block.chords[1].offset, block.chords[1].token), (2, 2, "todos"))

    def test_duplicate_column_warns_and_keeps_first(self) -> None:
        sheet = parse_sheet("     G G\nHola\n")  # both chords fall past the line and anchor after 'Hola'
        block = sheet.blocks[0]
        self.assertEqual(len(block.chords), 2)
        self.assertEqual(
            (block.chords[0].before, block.chords[0].offset),
            (block.chords[1].before, block.chords[1].offset),
        )
        self.assertTrue(any("compite" in warning for warning in block.warnings))

    def test_far_chord_warns_but_keeps_anchor(self) -> None:
        sheet = parse_sheet("G" + " " * 30 + "B7\nHola\n")
        block = sheet.blocks[0]
        self.assertEqual((block.chords[1].token, block.chords[1].offset), ("Hola", 4))
        self.assertTrue(any("queda a" in warning for warning in block.warnings))

    def test_arial_detects_unknown_character_metrics(self) -> None:
        sheet = parse_sheet("G\nHola \u6f22\n", "Arial")
        self.assertTrue(any("sin métrica" in warning for warning in sheet.blocks[0].warnings))

    def test_layout_aliases_and_rejection(self) -> None:
        self.assertIs(get_layout("Arial"), get_layout("Liberation Sans"))
        self.assertIs(get_layout("monospace"), get_layout(None))
        with self.assertRaises(LayoutError):
            get_layout("Comic Sans")

    def test_parses_the_real_odiame_sheet_with_arial_metrics(self) -> None:
        sheet = parse_sheet(
            (ODIAME / "sources" / "texto-corregido.txt").read_text(encoding="utf-8"),
            "Arial",
        )
        self.assertEqual(len(sheet.blocks), 20)
        first = sheet.blocks[0]
        self.assertEqual(first.text, "Ódiame por piedad yo te lo pido")
        self.assertEqual([c.chord for c in first.chords], ["Em", "B7", "Em"])
        self.assertTrue(all(not block.warnings for block in sheet.blocks))
        self.assertIn("(Repite toda la estrofa anterior)", sheet.notes)

        expected = {
            "Ódiame por piedad yo te lo pido": [("Em", 0, 0), ("B7", 2, 3), ("Em", 6, 0)],
            "Odiame sin medida ni clemencia": [("E7", 0, 0), ("Am", 4, 3)],
            "Odio quiero más que indiferencia": [("D7", 0, 0), ("G", 4, 6)],
            "Porque el rencor hiere menos que el olvido": [("B7", 2, 3), ("Em", 7, 1)],
            "Si tú me odias quedaré yo convencido": [("D7", 3, 0), ("G", 6, 6)],
            "De que me amaste mujer con insistencia": [("D7", 3, 1), ("G", 6, 5)],
            "Que tan sólo se odia lo querido": [("G", 0, 0), ("B7", 4, 0), ("Em", 6, 3)],
            "Qué vale más yo humilde y tú orgullosa": [("Em", 2, 0), ("B7", 4, 2), ("Em", 7, 4)],
            "O vale más tu débil hermosura": [("E7", 2, 0), ("Am", 5, 5)],
            "Piensa que en el fondo de la fosa": [("D7", 0, 0), ("G", 7, 0)],
            "Llevaremos la misma vestidura": [("B7", 0, 5), ("Em", 3, 5)],
        }
        for block in sheet.blocks:
            actual = [(c.chord, c.before, c.offset) for c in block.chords]
            if block.text == "Pero ten presente de acuerdo a la experiencia":
                self.assertEqual(
                    [(chord, before) for chord, before, _ in actual],
                    [("B7", 2), ("Em", 7)],
                )
                self.assertIn(actual[0][2], (3, 4))
                self.assertEqual(actual[1][2], 4)
            else:
                self.assertEqual(actual, expected[block.text], block.text)
            self.assertTrue(all(c.distance <= 0.75 for c in block.chords))


class ChordProValidationTests(unittest.TestCase):
    def test_valid_export_passes(self) -> None:
        song = load_song(ODIAME)
        text = render_chordpro(song, song.versions[0], "sol", "es")
        self.assertEqual(validate_chordpro(text), [])

    def test_unclosed_directive_is_reported(self) -> None:
        issues = validate_chordpro("{start_of_verse}\n[Em]Hola\n")
        self.assertEqual([issue.code for issue in issues], ["unclosed-section"])

    def test_invalid_chord_and_stray_bracket_are_reported(self) -> None:
        issues = validate_chordpro("[Hola]texto [Em\n")
        codes = {issue.code for issue in issues}
        self.assertIn("invalid-chord", codes)
        self.assertIn("unclosed-bracket", codes)

    def test_unknown_directive_is_reported(self) -> None:
        issues = validate_chordpro("{start_of_unknown}\n")
        self.assertEqual([issue.code for issue in issues], ["unknown-directive"])

    def test_campfire_sections_and_tabs_pass_validation(self) -> None:
        sample = (
            "{title: Demo}\n"
            "{artist: Artista}\n"
            "{start_of_intro: Intro}\n"
            "[G6] [Em] [Am7]\n"
            "{end_of_intro}\n"
            "{start_of_bridge: Puente}\n"
            "[C(add9)]Texto [Cm7(b5)]demo\n"
            "{end_of_bridge}\n"
            "{start_of_tab: Riff}\n"
            "e|---0---3---|\n"
            "B|---1---0---|\n"
            "{end_of_tab}\n"
        )
        self.assertEqual(validate_chordpro(sample), [])


class OdiameBuildTests(unittest.TestCase):
    def test_canonical_song_is_valid(self) -> None:
        song, issues, _ = check_song(ODIAME)
        self.assertEqual(issues, [])
        self.assertEqual(song.id, "odiame")
        self.assertEqual([version.id for version in song.versions], ["rayna-cover"])

    def test_import_checks_report_alignment_drift_and_text_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "odiame"
            shutil.copytree(ODIAME, song_dir, ignore=shutil.ignore_patterns("exports", "report.md"))
            version_file = song_dir / "versions" / "rayna-cover.yaml"
            original = version_file.read_text(encoding="utf-8")
            version_file.write_text(
                original.replace(
                    "- {event: v1-l4-b7, before: 2, offset: 3}",
                    "- {event: v1-l4-b7, before: 4, offset: 0}",
                ),
                encoding="utf-8",
            )
            _, issues, _ = check_song(song_dir)
            drift = [issue for issue in issues if issue.code == "alignment-drift"]
            self.assertEqual([issue.severity for issue in drift], ["error"])

            version_file.write_text(
                original.replace(
                    "- text: Odiame sin medida ni clemencia",
                    "- text: Ódiame sin medida ni clemencia",
                ),
                encoding="utf-8",
            )
            _, issues, _ = check_song(song_dir)
            missing = [issue for issue in issues if issue.code == "alignment-missing-line"]
            self.assertEqual([issue.severity for issue in missing], ["error"])
            with self.assertRaises(SongValidationError):
                build_song(song_dir)

    def test_variants_differ_only_on_the_documented_line(self) -> None:
        song = load_song(ODIAME)
        version = song.versions[0]
        sol = render_chordpro(song, version, "sol", "es")
        do = render_chordpro(song, version, "do", "es")
        self.assertEqual(strip_chords_and_directives(sol), strip_chords_and_directives(do))
        sol_lyrics = [line for line in sol.splitlines() if "[" in line]
        do_lyrics = [line for line in do.splitlines() if "[" in line]
        differences = [(a, b) for a, b in zip(sol_lyrics, do_lyrics) if a != b]
        self.assertEqual(
            differences,
            [
                (
                    "[G]Que tan sólo se [B7]odia lo que[Em]rido",
                    "[C]Que tan sólo se [B7]odia lo que[Em]rido",
                ),
                (
                    "[G]Que tan sólo se [B7]odia lo que[Em]rido",
                    "[C]Que tan sólo se [B7]odia lo que[Em]rido",
                ),
            ],
        )
        self.assertIn("{subtitle: Video · Sol}", sol)
        self.assertIn("{subtitle: Original · Do}", do)
        self.assertIn("{comment: Video · Sol:", sol)
        self.assertIn("{comment: Original · Do:", do)
        self.assertIn("Porque el ren[B7]cor hiere menos que el o[Em]lvido", sol)
        self.assertIn("[Em]Ódiame por pie[B7]dad yo te lo [Em]pido", sol)

    def test_build_writes_exports_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "odiame"
            shutil.copytree(ODIAME, song_dir, ignore=shutil.ignore_patterns("exports", "report.md"))
            result = build_song(song_dir)
            names = sorted(record.path.name for record in result.exports)
            self.assertEqual(
                names,
                ["odiame--rayna-cover--es--do.cho", "odiame--rayna-cover--es--sol.cho"],
            )
            for name in names:
                self.assertTrue((song_dir / "exports" / name).is_file())
            report = (song_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("Pendiente de revisión", report)
            self.assertIn("Errores: **0**", report)

    def test_build_removes_stale_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "odiame"
            shutil.copytree(ODIAME, song_dir, ignore=shutil.ignore_patterns("exports", "report.md"))
            exports = song_dir / "exports"
            exports.mkdir()
            stale = exports / "odiame--vieja--es--sol.cho"
            stale.write_text("viejo", encoding="utf-8")
            build_song(song_dir)
            self.assertFalse(stale.exists())


class ValidationRuleTests(unittest.TestCase):
    def _broken_version(self, mutate):
        song = load_song(ODIAME)
        version = song.versions[0]
        broken = mutate(version)
        return [issue for issue in validate_song(replace(song, versions=[broken])) if issue.severity == "error"]

    def test_unused_event_is_an_error(self) -> None:
        def mutate(version):
            section = replace(version.sections["estrofa_1"])
            event = section.chords[0]
            chords = [*section.chords, replace(event, id="evento-sin-anclaje")]
            return replace(version, sections={**version.sections, "estrofa_1": replace(section, chords=chords)})

        issues = self._broken_version(mutate)
        self.assertIn("unused-event", {issue.code for issue in issues})

    def test_unknown_anchor_event_is_an_error(self) -> None:
        song = load_song(ODIAME)
        version = song.versions[0]
        section = version.sections["estrofa_1"]
        lines = section.lyrics["es"]
        first = lines[0]
        anchors = [replace(first.anchors[0], event="inexistente"), *first.anchors[1:]]
        broken_section = replace(
            section, lyrics={**section.lyrics, "es": [replace(first, anchors=anchors), *lines[1:]]}
        )
        broken = replace(version, sections={**version.sections, "estrofa_1": broken_section})
        codes = {issue.code for issue in validate_song(replace(song, versions=[broken]))}
        self.assertIn("unknown-event", codes)

    def test_anchor_out_of_range_is_an_error(self) -> None:
        def mutate(version):
            section = version.sections["estrofa_1"]
            lines = section.lyrics["es"]
            first = lines[0]
            anchors = [replace(first.anchors[0], offset=99), *first.anchors[1:]]
            return replace(
                version,
                sections={
                    **version.sections,
                    "estrofa_1": replace(
                        section, lyrics={**section.lyrics, "es": [replace(first, anchors=anchors), *lines[1:]]}
                    ),
                },
            )

        issues = self._broken_version(mutate)
        self.assertIn("offset-out-of-range", {issue.code for issue in issues})

    def test_two_anchors_at_same_position_is_an_error(self) -> None:
        def mutate(version):
            section = version.sections["estrofa_1"]
            lines = section.lyrics["es"]
            first = lines[0]
            anchors = [first.anchors[0], replace(first.anchors[1], before=0, offset=0), *first.anchors[2:]]
            return replace(
                version,
                sections={
                    **version.sections,
                    "estrofa_1": replace(
                        section, lyrics={**section.lyrics, "es": [replace(first, anchors=anchors), *lines[1:]]}
                    ),
                },
            )

        issues = self._broken_version(mutate)
        self.assertIn("duplicate-anchor-position", {issue.code for issue in issues})

    def test_missing_lyric_track_for_a_declared_language_is_an_error(self) -> None:
        def mutate(version):
            tracks = {**version.lyric_tracks, "en": replace(next(iter(version.lyric_tracks.values())), language="en", label="English")}
            return replace(version, lyric_tracks=tracks)

        issues = self._broken_version(mutate)
        self.assertIn("missing-lyrics", {issue.code for issue in issues})

    def test_invalid_chord_in_a_variant_is_an_error(self) -> None:
        def mutate(version):
            section = version.sections["estrofa_1"]
            chords = list(section.chords)
            chords[0] = replace(chords[0], chords={**chords[0].chords, "do": "Hola"})
            return replace(version, sections={**version.sections, "estrofa_1": replace(section, chords=chords)})

        issues = self._broken_version(mutate)
        self.assertIn("invalid-chord", {issue.code for issue in issues})

    def test_duplicate_event_id_across_sections_is_an_error(self) -> None:
        def mutate(version):
            first = version.sections["estrofa_1"]
            second = version.sections["estribillo"]
            duplicated = replace(second.chords[0], id=first.chords[0].id)
            chords = [duplicated, *second.chords[1:]]
            return replace(version, sections={**version.sections, "estribillo": replace(second, chords=chords)})

        issues = self._broken_version(mutate)
        self.assertIn("duplicate-event-id", {issue.code for issue in issues})


class CliTests(unittest.TestCase):
    def test_build_aborts_without_writing_when_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "odiame"
            shutil.copytree(ODIAME, song_dir, ignore=shutil.ignore_patterns("exports", "report.md"))
            version_file = song_dir / "versions" / "rayna-cover.yaml"
            version_file.write_text(
                version_file.read_text(encoding="utf-8").replace("{sol: G, do: C}", "{sol: G, do: Hola}"),
                encoding="utf-8",
            )
            with self.assertRaises(SongValidationError):
                build_song(song_dir)
            self.assertFalse((song_dir / "exports").exists())
            self.assertEqual(main(["check", str(song_dir)]), 1)

    def test_check_returns_zero_for_valid_song(self) -> None:
        self.assertEqual(main(["check", str(ODIAME)]), 0)

    def test_list_runs(self) -> None:
        self.assertEqual(main(["list", str(ROOT / "songs")]), 0)


if __name__ == "__main__":
    unittest.main()
