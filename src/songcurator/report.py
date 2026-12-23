"""Human-readable curation report for a song."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .model import Song, Version
from .validate import Issue


@dataclass(frozen=True)
class ExportRecord:
    path: Path
    version_id: str
    variant_id: str
    language: str


def _escape(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _version_lines(version: Version) -> list[str]:
    lines: list[str] = []
    lines.append(f"### `{version.id}` — {version.label}")
    lines.append("")
    metadata: list[str] = []
    if version.key:
        metadata.append(f"Tonalidad: {version.key}")
    if version.time:
        metadata.append(f"Compás: {version.time}")
    if version.tempo:
        metadata.append(f"Tempo: {version.tempo}")
    if version.capo is not None:
        metadata.append(f"Cejilla: {version.capo}")
    metadata.append(f"Variante por defecto: `{version.default_variant}`")
    lines.append("- " + " · ".join(metadata))
    variants = ", ".join(
        f"`{variant.id}` ({variant.label})" for variant in version.variants.values()
    )
    lines.append(f"- Variantes: {variants}")
    tracks = ", ".join(
        f"`{track.language}` ({track.label})" for track in version.lyric_tracks.values()
    )
    lines.append(f"- Pistas de letra: {tracks}")
    lines.append(f"- Fuentes: {', '.join(f'`{source}`' for source in version.sources) or '—'}")
    order = " → ".join(
        f"{entry.section}" + (f" ×{entry.repeat}" if entry.repeat > 1 else "") for entry in version.order
    )
    lines.append(f"- Orden: {order}")
    if version.notes:
        lines.append("")
        lines.append("**Notas de curación**")
        lines.append("")
        lines.extend(f"- {note}" for note in version.notes)
    if version.review:
        lines.append("")
        lines.append("**Pendiente de revisión**")
        lines.append("")
        lines.extend(f"- [ ] {item}" for item in version.review)
    lines.append("")
    return lines


def render_report(song: Song, exports: list[ExportRecord], issues: list[Issue]) -> str:
    errors = [issue for issue in issues if issue.severity == "error"]
    warnings = [issue for issue in issues if issue.severity == "warning"]
    lines: list[str] = [f"# {song.title} — reporte de curación", ""]
    lines.append(
        "Generado por `songs build`. Este archivo describe la versión canónica y sus "
        "exportaciones; no reemplaza la revisión auditiva contra las fuentes de referencia."
    )
    lines.append("")

    lines.append("## Identidad")
    lines.append("")
    identity: list[tuple[str, object]] = [
        ("ID", f"`{song.id}`"),
    ]
    if song.artist:
        identity.append(("Artista", song.artist))
    identity.extend([
        ("Compositor", song.composer or "—"),
        ("Año", song.year or "—"),
        ("Ritmo", song.rhythm or "—"),
        ("Etiquetas", ", ".join(song.tags) or "—"),
    ])
    for label, value in identity:
        lines.append(f"- **{label}:** {value}")
    if song.notes:
        lines.append("")
        lines.append("**Notas de la canción**")
        lines.append("")
        lines.extend(f"- {note}" for note in song.notes)
    lines.append("")

    lines.append("## Fuentes")
    lines.append("")
    lines.append("| ID | Tipo | Título | Aporta | Ubicación |")
    lines.append("|---|---|---|---|---|")
    for source in song.sources:
        location = source.url or source.path or "—"
        if source.url and source.path:
            location = f"{source.path} · {source.url}"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{_escape(source.id)}`",
                    _escape(source.kind)
                    + (f" · layout {_escape(source.layout)}" if source.layout else "")
                    + (f" · letra {_escape(source.language)}" if source.language else ""),
                    _escape(source.title),
                    _escape(", ".join(source.roles)),
                    _escape(location),
                ]
            )
            + " |"
        )
        if source.notes:
            lines.append(f"| | | | | _{_escape(source.notes)}_ |")
    lines.append("")

    lines.append("## Versiones")
    lines.append("")
    for version in song.versions:
        lines.extend(_version_lines(version))

    lines.append("## Exportaciones generadas")
    lines.append("")
    lines.append("| Archivo | Versión | Variante | Letra |")
    lines.append("|---|---|---|---|")
    for record in exports:
        lines.append(
            f"| `{record.path.name}` | `{record.version_id}` | `{record.variant_id}` | `{record.language}` |"
        )
    lines.append("")

    lines.append("## Validación")
    lines.append("")
    lines.append(f"- Errores: **{len(errors)}**")
    lines.append(f"- Advertencias: **{len(warnings)}**")
    if errors or warnings:
        lines.append("")
        for issue in [*errors, *warnings]:
            location = f" (`{issue.where}`)" if issue.where else ""
            lines.append(f"- {issue.severity}: {issue.message}{location} — `{issue.code}`")
    else:
        lines.append("- Sin errores ni advertencias de las reglas automáticas.")
    lines.append("")
    return "\n".join(lines)
