from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from songcurator.cli import main
from songcurator.ingest import (
    apply_curation_plan,
    build_curation_plan,
    discover_bulk_plans,
    ingest_bulk,
    load_plan_yaml,
    render_bulk_report,
    render_plan_markdown,
    save_plan_yaml,
)
from songcurator.model import load_song


class BulkIngestTests(unittest.TestCase):
    def _build_sample_vault(self, root: Path) -> None:
        # 1. Full Markdown chord sheet (rough personal note)
        (root / "Cancion_Demo.md").write_text(
            "# Canción Demo\n\n[Verse]\n\nEm        B7\nHola a todos aquí\n",
            encoding="utf-8",
        )
        # 2. Stub Markdown with YouTube links + quick note
        (root / "Mira Niñita.md").write_text(
            "https://www.youtube.com/watch?v=YuuqojIsXY0\n\nFa -> Do -> Sol\n",
            encoding="utf-8",
        )
        # 3. Non-song utility note (amp preset)
        (root / "Presets AMP.md").write_text("twin, 41 acoustic\n", encoding="utf-8")
        # 4. Multi-format song folder (1 song with 2 sources)
        song_folder = root / "Comfortably+Numb"
        song_folder.mkdir()
        (song_folder / "Comfortably+Numb.txt").write_text(
            "Bm       A\nHello is there anybody in there\n",
            encoding="utf-8",
        )
        (song_folder / "solo.tab").write_text(
            "e|---0---2---3---|\n"
            "B|---0---3---0---|\n"
            "G|---0---2---0---|\n"
            "D|---2---0---0---|\n"
            "A|---2-------2---|\n"
            "E|---0-------3---|\n",
            encoding="utf-8",
        )
        # 5. Artist folder with 2 separate song stubs
        artist_folder = root / "RHCP"
        artist_folder.mkdir()
        (artist_folder / "Give It Away.md").write_text(
            "https://www.youtube.com/watch?v=fzLKFSzlldY\n",
            encoding="utf-8",
        )
        (artist_folder / "Suck my kiss.md").write_text(
            "https://www.youtube.com/watch?v=yfKJ7nkEXaQ\n",
            encoding="utf-8",
        )

    def test_auto_grouping_distinguishes_artist_folder_song_folder_and_non_song(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            vault.mkdir()
            self._build_sample_vault(vault)

            plans = discover_bulk_plans(vault, group_mode="auto")
            by_id = {p.song_id: p for p in plans}

            self.assertIn("cancion-demo", by_id)
            self.assertEqual(by_id["cancion-demo"].kind, "sheet")

            self.assertIn("mira-ninita", by_id)
            self.assertEqual(by_id["mira-ninita"].kind, "stub-links")
            self.assertEqual(by_id["mira-ninita"].links, ("https://www.youtube.com/watch?v=YuuqojIsXY0",))

            self.assertIn("presets-amp", by_id)
            self.assertTrue(by_id["presets-amp"].is_skipped)

            self.assertIn("comfortably-numb", by_id)
            self.assertEqual(by_id["comfortably-numb"].kind, "multi-source")
            self.assertEqual(len(by_id["comfortably-numb"].files), 2)

            # Artist folder must split into two songs with artist='RHCP'.
            self.assertIn("give-it-away", by_id)
            self.assertIn("suck-my-kiss", by_id)
            self.assertEqual(by_id["give-it-away"].artist, "RHCP")
            self.assertEqual(by_id["suck-my-kiss"].artist, "RHCP")

    def test_bulk_dry_run_writes_nothing_and_real_run_registers_pending_links_and_tabs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            out = Path(tmp) / "songs"
            vault.mkdir()
            self._build_sample_vault(vault)

            # 1. Dry-run must not create destination directory.
            dry = ingest_bulk(vault, out, dry_run=True)
            self.assertFalse(out.exists())
            md_dry = render_bulk_report(dry)
            self.assertIn("SIMULACIÓN (`--dry-run`)", md_dry)
            self.assertIn("3 enlace(s)", md_dry)

            # 2. Real offline run with --as-draft --tag apuntes --export-tabs --build.
            report = ingest_bulk(
                vault,
                out,
                follow_links=False,
                as_draft=True,
                tag="apuntes",
                export_tabs=True,
                build=True,
            )
            statuses = {o.plan.song_id: o.status for o in report.outcomes}
            self.assertEqual(statuses["presets-amp"], "skipped-non-song")
            self.assertIn(statuses["cancion-demo"], {"imported", "imported-with-warnings"})
            self.assertIn(statuses["comfortably-numb"], {"imported", "imported-with-warnings"})
            self.assertIn(statuses["mira-ninita"], {"imported", "imported-with-warnings"})

            # Check --as-draft + --tag apuntes applied on Cancion Demo.
            demo_song = load_song(out / "cancion-demo")
            self.assertIn("apuntes", demo_song.tags)
            self.assertEqual(demo_song.versions[0].alignment, "advisory")
            self.assertTrue(any("--as-draft" in item for item in demo_song.versions[0].review))

            # Check unfollowed YouTube URL was preserved as pending reference in song.yaml!
            mira_song = load_song(out / "mira-ninita")
            self.assertTrue(any(s.url == "https://www.youtube.com/watch?v=YuuqojIsXY0" for s in mira_song.sources))

            # Check --export-tabs generated alphaTex for comfortably-numb!
            atex_files = list((out / "comfortably-numb" / "exports").glob("*.atex"))
            self.assertEqual(len(atex_files), 1)
            self.assertIn("\\tuning E4 B3 G3 D3 A2 E2", atex_files[0].read_text(encoding="utf-8"))

            # 3. Re-running with skip_existing=True must skip already imported songs cleanly.
            second = ingest_bulk(vault, out, skip_existing=True)
            statuses2 = {o.plan.song_id: o.status for o in second.outcomes}
            self.assertEqual(statuses2["cancion-demo"], "skipped-existing")
            self.assertEqual(statuses2["mira-ninita"], "skipped-existing")

    def test_cli_ingest_bulk_filters_and_report_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            out = Path(tmp) / "songs"
            rep = Path(tmp) / "bulk-report.md"
            vault.mkdir()
            self._build_sample_vault(vault)

            rc = main([
                "ingest-bulk",
                str(vault),
                "--out", str(out),
                "--only", "RHCP/*",
                "--dry-run",
                "--report", str(rep),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(rep.is_file())
            text = rep.read_text(encoding="utf-8")
            self.assertIn("give-it-away", text)
            self.assertIn("suck-my-kiss", text)
            self.assertNotIn("cancion-demo", text)

    def test_two_phase_agentic_plan_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "vault"
            vault.mkdir()
            self._build_sample_vault(vault)

            # Also create a multi-song link-list file.
            links_file = root / "lista-links.md"
            links_file.write_text(
                "- Así fue: https://www.youtube.com/watch?v=w5KkKteJK8o\n"
                "- Quiero perderme contigo: https://www.youtube.com/watch?v=3W6nOeJIIsI\n",
                encoding="utf-8",
            )

            plan_yaml = root / "plan.yaml"
            rc = main(["plan", str(vault), str(links_file), "--out", str(plan_yaml)])
            self.assertEqual(rc, 0)
            self.assertTrue(plan_yaml.is_file())

            loaded = load_plan_yaml(plan_yaml)
            by_id = {s.song_id: s for s in loaded.songs}
            self.assertIn("cancion-demo", by_id)
            self.assertIn("comfortably-numb", by_id)
            self.assertIn("asi-fue", by_id)
            self.assertIn("quiero-perderme-contigo", by_id)
            self.assertFalse(by_id["presets-amp"].approved)
            self.assertTrue(by_id["comfortably-numb"].export_tabs)
            md = render_plan_markdown(loaded)
            self.assertIn("Plan tentativo de curación", md)

            # Edit plan.yaml to approve ONLY comfortably-numb (offline local test).
            import yaml

            raw = yaml.safe_load(plan_yaml.read_text(encoding="utf-8"))
            for item in raw["songs"]:
                item["approved"] = item["id"] == "comfortably-numb"
                item["options"]["find_refs"] = False
            plan_yaml.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")

            out_songs = root / "songs"
            rc2 = main(["apply-plan", str(plan_yaml), "--out", str(out_songs)])
            self.assertEqual(rc2, 0)
            # Only the approved song should exist in songs/!
            self.assertTrue((out_songs / "comfortably-numb" / "song.yaml").is_file())
            self.assertTrue(list((out_songs / "comfortably-numb" / "exports").glob("*.cho")))
            self.assertTrue(list((out_songs / "comfortably-numb" / "exports").glob("*.atex")))
            self.assertTrue((out_songs / "comfortably-numb" / "proposals" / "review.md").is_file())
            self.assertFalse((out_songs / "cancion-demo").exists())
            self.assertFalse((out_songs / "asi-fue").exists())


if __name__ == "__main__":
    unittest.main()
