"""Tests for Campfire 6.2.0 native directives: ``{meta: link ...}`` and ``{define: ...}``."""

from __future__ import annotations

import unittest
from pathlib import Path

from songcurator.chordpro import render_chordpro
from songcurator.model import (
    Anchor,
    ChordEvent,
    LyricLine,
    LyricTrack,
    OrderEntry,
    Section,
    Song,
    Source,
    Variant,
    Version,
    load_song,
)
from songcurator.validate import validate_chordpro, validate_version

ROOT = Path(__file__).resolve().parent.parent


def _make_minimal_song(
    sources: list[Source] | None = None,
    version_sources: list[str] | None = None,
    version_defines: list[str] | None = None,
    variant_defines: dict[str, list[str]] | None = None,
    capo: int | None = None,
) -> tuple[Song, Version]:
    v_defs = variant_defines or {}
    variants = {
        "std": Variant(id="std", label="Estándar", defines=list(v_defs.get("std", []))),
        "alt": Variant(id="alt", label="Alternativa", defines=list(v_defs.get("alt", []))),
    }
    section = Section(
        id="v1",
        label="Estrofa 1",
        kind="verse",
        chords=[ChordEvent(id="c1", chords={"std": "Dm", "alt": "Dm"})],
        lyrics={"es": [LyricLine(text="Hola mundo", anchors=[Anchor(event="c1", before=0, offset=0)])]},
    )
    version = Version(
        song_id="demo",
        id="v1",
        label="Versión 1",
        key="Dm",
        time="4/4",
        capo=capo,
        default_variant="std",
        variants=variants,
        lyric_tracks={"es": LyricTrack(language="es", label="Español")},
        sections={"v1": section},
        order=[OrderEntry(section="v1")],
        sources=list(version_sources or []),
        notes=[],
        review=[],
        defines=list(version_defines or []),
    )
    song = Song(
        schema=1,
        id="demo",
        title="Demo",
        composer=None,
        year=None,
        rhythm=None,
        tags=[],
        notes=[],
        sources=list(sources or []),
        versions=[version],
    )
    return song, version


class MetaLinkDirectiveTests(unittest.TestCase):
    def test_zero_video_links(self) -> None:
        doc = Source(
            id="doc",
            kind="text",
            title="Cifra en Google Docs",
            roles=["chords", "lyrics"],
            url="https://docs.google.com/document/d/abc/edit",
        )
        song, version = _make_minimal_song(sources=[doc], version_sources=["doc"])
        cho = render_chordpro(song, version, "std", "es")
        self.assertNotIn("{meta: link", cho)
        self.assertEqual(validate_chordpro(cho), [])

    def test_single_video_link_and_header_placement(self) -> None:
        vid = Source(
            id="vid",
            kind="video-youtube",
            title="Cover acústico",
            roles=["performance"],
            url="https://www.youtube.com/watch?v=12345",
        )
        song, version = _make_minimal_song(sources=[vid], version_sources=["vid"], capo=2)
        cho = render_chordpro(song, version, "std", "es")
        lines = cho.splitlines()
        capo_idx = lines.index("{capo: 2}")
        meta_idx = lines.index("{meta: link https://www.youtube.com/watch?v=12345 Cover acústico}")
        comment_idx = next(i for i, line in enumerate(lines) if line.startswith("{comment:"))
        self.assertLess(capo_idx, meta_idx)
        self.assertLess(meta_idx, comment_idx)
        self.assertEqual(validate_chordpro(cho), [])

    def test_multiple_videos_priority_dedup_and_kind_or_host(self) -> None:
        other_vid = Source(
            id="other",
            kind="web",
            title="Vimeo extra",
            roles=["reference"],
            url="https://vimeo.com/999",
        )
        dup_vid = Source(
            id="dup",
            kind="video",
            title="Duplicado",
            roles=["reference"],
            url="  https://youtu.be/abc  ",
        )
        ver_vid = Source(
            id="primary",
            kind="web",
            title="YouTube principal",
            roles=["performance"],
            url="https://youtu.be/abc",
        )
        custom_vid = Source(
            id="custom",
            kind="video-local",
            title="Host propio",
            roles=["reference"],
            url="https://example.org/video.mp4",
        )
        bad_scheme = Source(
            id="bad",
            kind="video-local",
            title="Archivo local",
            roles=["reference"],
            url="file:///tmp/video.mp4",
        )
        song, version = _make_minimal_song(
            sources=[other_vid, dup_vid, ver_vid, custom_vid, bad_scheme],
            version_sources=["primary"],
        )
        cho = render_chordpro(song, version, "std", "es")
        meta_lines = [line for line in cho.splitlines() if line.startswith("{meta: link ")]
        self.assertEqual(
            meta_lines,
            [
                "{meta: link https://youtu.be/abc YouTube principal}",
                "{meta: link https://vimeo.com/999 Vimeo extra}",
                "{meta: link https://example.org/video.mp4 Host propio}",
            ],
        )
        self.assertEqual(validate_chordpro(cho), [])

    def test_title_sanitization_and_empty_title(self) -> None:
        vid_dirty = Source(
            id="dirty",
            kind="video-youtube",
            title="  Mi {cover}\n\tcon   {llaves}  ",
            roles=["performance"],
            url="https://www.youtube.com/watch?v=dirty",
        )
        vid_empty = Source(
            id="empty",
            kind="video-youtube",
            title="{   }",
            roles=["performance"],
            url="https://www.youtube.com/watch?v=empty",
        )
        song, version = _make_minimal_song(sources=[vid_dirty, vid_empty], version_sources=["dirty", "empty"])
        cho = render_chordpro(song, version, "std", "es")
        self.assertIn(
            "{meta: link https://www.youtube.com/watch?v=dirty Mi cover con llaves}",
            cho,
        )
        self.assertIn(
            "{meta: link https://www.youtube.com/watch?v=empty}",
            cho,
        )
        self.assertEqual(validate_chordpro(cho), [])

    def test_odiame_emits_both_rayna_links(self) -> None:
        song = load_song(ROOT / "songs" / "odiame")
        cho = render_chordpro(song, song.versions[0], "sol", "es")
        self.assertIn(
            "{meta: link https://www.youtube.com/watch?v=JOJr0iryoLk Ódiame - cover (versión Julio Jaramillo) — Rayna música}",
            cho,
        )
        self.assertIn(
            "{meta: link https://www.youtube.com/watch?v=Psbzkr1xrKQ Ódiame - Julio Jaramillo tutorial guitarra — Rayna música}",
            cho,
        )
        self.assertEqual(validate_chordpro(cho), [])

    def test_validate_chordpro_meta_errors(self) -> None:
        empty_issues = validate_chordpro("{meta: }\n")
        self.assertEqual([i.code for i in empty_issues], ["invalid-meta"])

        bad_link = validate_chordpro("{meta: link no-es-url Título}\n")
        self.assertEqual([i.code for i in bad_link], ["invalid-meta"])

        missing_url = validate_chordpro("{meta: link}\n")
        self.assertEqual([i.code for i in missing_url], ["invalid-meta"])

        valid_other_meta = validate_chordpro("{meta: difficulty easy}\n")
        self.assertEqual(valid_other_meta, [])


class DefineDirectiveTests(unittest.TestCase):
    def test_model_from_dict_loads_version_and_variant_defines(self) -> None:
        raw = {
            "song_id": "demo",
            "id": "v1",
            "label": "Versión 1",
            "default_variant": "std",
            "defines": ["Dm base-fret 5 frets x 1 3 3 2 1 fingers 0 1 3 4 2 1"],
            "variants": {
                "std": {
                    "label": "Estándar",
                    "defines": ["G base-fret 3 frets 3 2 0 0 0 3"],
                }
            },
            "lyric_tracks": {"es": {"label": "Español"}},
            "sections": {
                "v1": {
                    "label": "Estrofa 1",
                    "kind": "verse",
                    "chords": [{"id": "c1", "chords": {"std": "Dm"}}],
                    "lyrics": {"es": [{"text": "Hola", "anchors": [{"event": "c1", "before": 0}]}]},
                }
            },
            "order": [{"section": "v1"}],
        }
        version = Version.from_dict(raw, "versions/v1.yaml")
        self.assertEqual(version.defines, ["Dm base-fret 5 frets x 1 3 3 2 1 fingers 0 1 3 4 2 1"])
        self.assertEqual(version.variants["std"].defines, ["G base-fret 3 frets 3 2 0 0 0 3"])

    def test_merge_precedence_and_render_order(self) -> None:
        vid = Source(
            id="vid",
            kind="video-youtube",
            title="Video",
            roles=["performance"],
            url="https://www.youtube.com/watch?v=abc",
        )
        song, version = _make_minimal_song(
            sources=[vid],
            version_sources=["vid"],
            version_defines=[
                "Dm base-fret 1 frets x x 0 2 3 1",
                "Am base-fret 1 frets x 0 2 2 1 0",
            ],
            variant_defines={
                "alt": [
                    "Dm base-fret 5 frets x 1 3 3 2 1 fingers 0 1 3 4 2 1",
                    "C7 base-fret 1 frets x 3 2 3 1 0",
                ]
            },
        )
        cho_std = render_chordpro(song, version, "std", "es")
        self.assertIn("{define: Dm base-fret 1 frets x x 0 2 3 1}", cho_std)
        self.assertIn("{define: Am base-fret 1 frets x 0 2 2 1 0}", cho_std)
        self.assertNotIn("C7", cho_std)

        cho_alt = render_chordpro(song, version, "alt", "es")
        lines = cho_alt.splitlines()
        define_lines = [line for line in lines if line.startswith("{define: ")]
        self.assertEqual(
            define_lines,
            [
                "{define: Dm base-fret 5 frets x 1 3 3 2 1 fingers 0 1 3 4 2 1}",
                "{define: Am base-fret 1 frets x 0 2 2 1 0}",
                "{define: C7 base-fret 1 frets x 3 2 3 1 0}",
            ],
        )
        meta_idx = next(i for i, line in enumerate(lines) if line.startswith("{meta: link "))
        first_def_idx = next(i for i, line in enumerate(lines) if line.startswith("{define: "))
        comment_idx = next(i for i, line in enumerate(lines) if line.startswith("{comment:"))
        self.assertLess(meta_idx, first_def_idx)
        self.assertLess(first_def_idx, comment_idx)
        self.assertEqual(validate_chordpro(cho_alt), [])

    def test_validate_define_valid_and_invalid_cases(self) -> None:
        valid_specs = [
            "Dm base-fret 5 frets x 1 3 3 2 1 fingers 0 1 3 4 2 1",
            "C7 base-fret 1 frets x 3 2 3 1 0",
            "G base-fret 0 frets 3 2 0 0 0 3",
            "Am frets x 0 2 2 1 0",
            "F#m7 frets 2 4 2 2 2 2",
            "D frets - - 0 2 3 2",
            "C frets N 3 2 0 1 0",
            "C frets -1 3 2 0 1 0",
            "G frets 3 2 0 0",  # 4-string instrument
            "Dm base-fret 5 frets x 1 3 3 2 1 fingers x 1 3 4 2 -",
        ]
        for spec in valid_specs:
            with self.subTest(valid=spec):
                self.assertEqual(validate_chordpro(f"{{define: {spec}}}\n"), [])

        invalid_specs = [
            "",
            "NoEsAcorde base-fret 1 frets x 1 3 3 2 1",
            "Dm base-fret -1 frets x 1 3 3 2 1",
            "Dm base-fret 25 frets x 1 3 3 2 1",
            "Dm base-fret 1",
            "Dm frets x 1 2",
            "Dm frets x 1 2 3 4 5 6",
            "Dm frets x 1 3 3 2 25",
            "Dm base-fret 5 frets x 1 3 3 2 1 fingers 0 1 3 4 2",
            "Dm base-fret 5 frets x 1 3 3 2 1 fingers 0 1 3 5 2 1",
        ]
        for spec in invalid_specs:
            with self.subTest(invalid=spec):
                issues = validate_chordpro(f"{{define: {spec}}}\n")
                self.assertTrue(issues, f"se esperaba error para '{spec}'")
                self.assertEqual(issues[0].code, "invalid-define")

    def test_validate_version_checks_defines(self) -> None:
        _, version = _make_minimal_song(
            version_defines=["NoEsAcorde frets x 1 3 3 2 1"],
            variant_defines={"alt": ["Dm base-fret 5 frets x 1 3 3 2 1 fingers 1 2"]},
        )
        issues = validate_version(version)
        define_issues = [i for i in issues if i.code == "invalid-define"]
        self.assertEqual(len(define_issues), 2)
        self.assertIn("versions/v1.defines[0]", define_issues[0].where)
        self.assertIn("versions/v1.variants.alt.defines[0]", define_issues[1].where)


if __name__ == "__main__":
    unittest.main()
