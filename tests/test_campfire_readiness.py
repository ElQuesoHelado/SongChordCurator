from __future__ import annotations

import contextlib
import io
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from songcurator.builder import build_song, check_song
from songcurator.cli import main
from songcurator.model import ModelError, load_song
from songcurator.validate import Issue, campfire_readiness, validate_song

ROOT = Path(__file__).resolve().parents[1]
ODIAME = ROOT / "songs" / "odiame"


def _copy_odiame_without_review(dest: Path) -> Path:
    shutil.copytree(ODIAME, dest, ignore=shutil.ignore_patterns("exports", "report.md"))
    ver_file = dest / "versions" / "rayna-cover.yaml"
    text = ver_file.read_text(encoding="utf-8")
    # Remove the single review bullet on rayna-cover.yaml and make review empty.
    lines = text.splitlines()
    out: list[str] = []
    in_review = False
    for line in lines:
        if line.startswith("review:"):
            out.append("review: []")
            in_review = True
            continue
        if in_review:
            if line.startswith("  -") or line.startswith("- ") or not line.strip():
                continue
            in_review = False
        out.append(line)
    ver_file.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dest


def _write_instrumental_song(
    dest: Path,
    *,
    song_id: str,
    instrumental: bool,
    alignment: str = "strict",
    review: list[str] | None = None,
) -> Path:
    (dest / "versions").mkdir(parents=True, exist_ok=True)
    (dest / "song.yaml").write_text(
        f"""schema: 1
id: {song_id}
title: Demo Instrumental
sources:
  - id: src-1
    kind: pdf
    title: Partitura Demo
    roles: [chords]
    path: sources/demo.pdf
versions:
  - id: principal
    file: versions/principal.yaml
""",
        encoding="utf-8",
    )
    (dest / "sources").mkdir(parents=True, exist_ok=True)
    (dest / "sources" / "demo.pdf").write_bytes(b"%PDF-1.4\n")
    review_yaml = "[]" if not review else "\n" + "\n".join(f"  - {item}" for item in review)
    (dest / "versions" / "principal.yaml").write_text(
        f"""song_id: {song_id}
id: principal
label: Principal
key: Em
default_variant: main
alignment: {alignment}
instrumental: {"true" if instrumental else "false"}
variants:
  main:
    label: Main
lyric_tracks:
  es:
    label: Español
sections:
  intro:
    label: Intro
    kind: intro
    chords:
      - {{id: c1, chords: {{main: Em}}}}
      - {{id: c2, chords: {{main: B7}}}}
    lyrics: {{}}
order:
  - {{section: intro, repeat: 1}}
sources:
  - src-1
notes: []
review: {review_yaml}
""",
        encoding="utf-8",
    )
    return dest


class InstrumentalModelTests(unittest.TestCase):
    def test_instrumental_defaults_false_and_parses_strict_bool(self) -> None:
        song = load_song(ODIAME)
        self.assertFalse(song.versions[0].instrumental)

        with tempfile.TemporaryDirectory() as tmp:
            dest = _write_instrumental_song(Path(tmp) / "inst", song_id="inst", instrumental=True)
            self.assertTrue(load_song(dest).versions[0].instrumental)

            ver_file = dest / "versions" / "principal.yaml"
            orig = ver_file.read_text(encoding="utf-8")
            for bad_value in ('"true"', "1", "0", "null"):
                ver_file.write_text(
                    orig.replace("instrumental: true", f"instrumental: {bad_value}"),
                    encoding="utf-8",
                )
                with self.assertRaises(ModelError, msg=f"debió rechazar {bad_value}") as ctx:
                    load_song(dest)
                self.assertIn("instrumental", str(ctx.exception))


class VocalLyricsAndReadinessTests(unittest.TestCase):
    def test_vocal_song_without_lyrics_errors_in_strict_and_warns_in_advisory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            strict_dir = _write_instrumental_song(
                Path(tmp) / "vocal-strict",
                song_id="vocal-strict",
                instrumental=False,
                alignment="strict",
            )
            strict_issues = validate_song(load_song(strict_dir))
            missing_strict = [i for i in strict_issues if i.code == "missing-vocal-lyrics"]
            self.assertEqual(len(missing_strict), 1)
            self.assertEqual(missing_strict[0].severity, "error")

            advisory_dir = _write_instrumental_song(
                Path(tmp) / "vocal-adv",
                song_id="vocal-adv",
                instrumental=False,
                alignment="advisory",
            )
            adv_issues = validate_song(load_song(advisory_dir))
            missing_adv = [i for i in adv_issues if i.code == "missing-vocal-lyrics"]
            self.assertEqual(len(missing_adv), 1)
            self.assertEqual(missing_adv[0].severity, "warning")

            ready, reasons = campfire_readiness(load_song(advisory_dir), adv_issues)
            self.assertFalse(ready)
            self.assertIn("sin letra vocal", reasons)
            self.assertIn("alignment en advisory", reasons)

    def test_instrumental_strict_without_lyrics_is_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inst_dir = _write_instrumental_song(
                Path(tmp) / "inst-ok",
                song_id="inst-ok",
                instrumental=True,
                alignment="strict",
                review=[],
            )
            song, issues, _ = check_song(inst_dir)
            self.assertEqual(issues, [])
            ready, reasons = campfire_readiness(song, issues)
            self.assertTrue(ready)
            self.assertEqual(reasons, [])

    def test_readiness_rejects_advisory_review_warnings_and_no_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ready_dir = _copy_odiame_without_review(Path(tmp) / "odiame")
            song, issues, _ = check_song(ready_dir)
            self.assertEqual(campfire_readiness(song, issues), (True, []))

            # Advisory
            adv_song = replace(song, versions=[replace(song.versions[0], alignment="advisory")])
            ready, reasons = campfire_readiness(adv_song, [])
            self.assertFalse(ready)
            self.assertIn("alignment en advisory", reasons)

            # Open review
            rev_song = replace(song, versions=[replace(song.versions[0], review=["Revisar cejilla"])])
            ready, reasons = campfire_readiness(rev_song, [])
            self.assertFalse(ready)
            self.assertIn("items pendientes en review", reasons)

            # Warnings
            ready, reasons = campfire_readiness(song, [Issue("warning", "w", "detalle")])
            self.assertFalse(ready)
            self.assertIn("1 advertencia(s)", reasons)

            # Errors
            ready, reasons = campfire_readiness(song, [Issue("error", "e", "detalle")])
            self.assertFalse(ready)
            self.assertIn("1 error(es)", reasons)

            # No versions
            ready, reasons = campfire_readiness(replace(song, versions=[]), [])
            self.assertFalse(ready)
            self.assertIn("sin versiones", reasons)


class ExportCampfireCliTests(unittest.TestCase):
    def test_export_campfire_copies_only_ready_songs_and_cleans_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            songs_dir = root / "songs"
            out_dir = root / "campfire"
            songs_dir.mkdir()
            out_dir.mkdir()

            # Stale file that must be removed.
            stale = out_dir / "cancion-vieja.cho"
            stale.write_text("{title: Vieja}\n", encoding="utf-8")

            # 1. Ready vocal song.
            ready_vocal = _copy_odiame_without_review(songs_dir / "odiame-lista")
            sy = ready_vocal / "song.yaml"
            sy.write_text(sy.read_text(encoding="utf-8").replace("id: odiame", "id: odiame-lista"), encoding="utf-8")
            vy = ready_vocal / "versions" / "rayna-cover.yaml"
            vy.write_text(
                vy.read_text(encoding="utf-8").replace("song_id: odiame", "song_id: odiame-lista"),
                encoding="utf-8",
            )
            build_song(ready_vocal)

            # 2. Ready instrumental song.
            ready_inst = _write_instrumental_song(
                songs_dir / "inst-lista",
                song_id="inst-lista",
                instrumental=True,
                alignment="strict",
                review=[],
            )
            build_song(ready_inst)

            # 3. Draft song (advisory + open review + missing vocal lyrics).
            draft_song = _write_instrumental_song(
                songs_dir / "borrador-advisory",
                song_id="borrador-advisory",
                instrumental=False,
                alignment="advisory",
                review=["Confirmar letra"],
            )
            build_song(draft_song)

            # 4. Vocal strict song missing lyrics (validation error, not built).
            _write_instrumental_song(
                songs_dir / "invalida-sin-letra",
                song_id="invalida-sin-letra",
                instrumental=False,
                alignment="strict",
                review=[],
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["export-campfire", str(songs_dir), "--out", str(out_dir)])
            self.assertEqual(rc, 0)
            out_text = buf.getvalue()

            exported = sorted(p.name for p in out_dir.glob("*.cho"))
            self.assertEqual(
                exported,
                [
                    "inst-lista--principal--es--main.cho",
                    "odiame-lista--rayna-cover--es--do.cho",
                    "odiame-lista--rayna-cover--es--sol.cho",
                ],
            )
            self.assertFalse(stale.exists())
            self.assertIn("2 canción(es)", out_text)
            self.assertIn("borrador-advisory", out_text)
            self.assertIn("alignment en advisory", out_text)
            self.assertIn("items pendientes en review", out_text)
            self.assertIn("invalida-sin-letra", out_text)
            self.assertIn("sin letra vocal", out_text)

            # With --include-drafts: includes borrador-advisory (0 errors), excludes invalida-sin-letra.
            buf_drafts = io.StringIO()
            with contextlib.redirect_stdout(buf_drafts):
                rc_drafts = main(["export-campfire", str(songs_dir), "--out", str(out_dir), "--include-drafts"])
            self.assertEqual(rc_drafts, 0)
            draft_text = buf_drafts.getvalue()
            exported_drafts = sorted(p.name for p in out_dir.glob("*.cho"))
            self.assertIn("borrador-advisory--principal--es--main.cho", exported_drafts)
            self.assertIn("--include-drafts", draft_text)
            self.assertIn("invalida-sin-letra", draft_text)

    def test_export_campfire_missing_dir_returns_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = main(["export-campfire", str(Path(tmp) / "no-existe"), "--out", str(Path(tmp) / "out")])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
