"""Build and validate a song directory from its canonical files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .alignment import check_alignment
from .chordpro import (
    expected_plain_lines,
    export_filename,
    render_chordpro,
    strip_chords_and_directives,
)
from .model import ModelError, Song, load_song
from .report import ExportRecord, render_report
from .validate import Issue, validate_chordpro, validate_song


class SongValidationError(Exception):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        errors = [issue for issue in issues if issue.severity == "error"]
        super().__init__(f"La canción no pasó la validación ({len(errors)} error(es)).")


@dataclass(frozen=True)
class BuildResult:
    song: Song
    exports: list[ExportRecord]
    issues: list[Issue]
    report_path: Path | None


def _render_exports(song: Song) -> tuple[dict[ExportRecord, str], list[Issue]]:
    rendered: dict[ExportRecord, str] = {}
    issues: list[Issue] = []
    for version in song.versions:
        for variant_id in version.variants:
            for language in version.lyric_tracks:
                filename = export_filename(song.id, version.id, language, variant_id)
                record = ExportRecord(
                    path=Path("exports") / filename,
                    version_id=version.id,
                    variant_id=variant_id,
                    language=language,
                )
                try:
                    text = render_chordpro(song, version, variant_id, language)
                except ModelError as exc:
                    issues.append(
                        Issue("error", "render-error", str(exc), f"{version.id}/{filename}")
                    )
                    continue
                export_issues = validate_chordpro(text)
                issues.extend(
                    Issue(issue.severity, issue.code, issue.message, f"{filename}: {issue.where}")
                    for issue in export_issues
                )
                plain = strip_chords_and_directives(text)
                expected = expected_plain_lines(version, language)
                if plain != expected:
                    issues.append(
                        Issue(
                            "error",
                            "lyrics-changed",
                            "la letra exportada no coincide con la letra canónica",
                            f"{version.id}/{filename}",
                        )
                    )
                rendered[record] = text
    return rendered, issues


def check_song(song_dir: Path) -> tuple[Song, list[Issue], dict[ExportRecord, str]]:
    """Validate a song and its would-be exports without writing files."""

    song_dir = Path(song_dir)
    song = load_song(song_dir)
    issues = validate_song(song)
    rendered, render_issues = _render_exports(song)
    issues.extend(render_issues)
    issues.extend(check_alignment(song, song_dir))
    return song, issues, rendered


def build_song(song_dir: Path) -> BuildResult:
    song_dir = Path(song_dir)
    song, issues, rendered = check_song(song_dir)
    errors = [issue for issue in issues if issue.severity == "error"]
    if errors:
        raise SongValidationError(issues)

    export_dir = song_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exports = sorted(rendered, key=lambda record: record.path.name)
    expected_names = {record.path.name for record in exports}
    for old_file in export_dir.glob(f"{song.id}--*.cho"):
        if old_file.name not in expected_names:
            old_file.unlink()

    for record in exports:
        target = song_dir / record.path
        target.write_text(rendered[record], encoding="utf-8", newline="\n")

    report_path = song_dir / "report.md"
    report_path.write_text(render_report(song, exports, issues), encoding="utf-8", newline="\n")
    return BuildResult(song=song, exports=exports, issues=issues, report_path=report_path)
