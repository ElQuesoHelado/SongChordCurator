"""Command-line interface for songcurator."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .builder import SongValidationError, build_song, check_song
from .ingest import (
    IngestError,
    IngestOptions,
    add_sources_to_song,
    apply_curation_plan,
    build_curation_plan,
    doctor_status,
    ingest_bulk,
    ingest_song,
    load_plan_yaml,
    render_bulk_report,
    render_plan_markdown,
    save_plan_yaml,
)
from .ingest.tab_search import render_search_markdown, search_tabs
from .metrics import LayoutError, get_layout
from .model import ModelError, load_song
from .review import generate_review_proposal
from .sheet import parse_sheet
from .tablature import parse_tablature_file, render_alphatex, render_ascii_tab
from .validate import campfire_readiness


def _print_issues(issues) -> None:
    for issue in issues:
        print(issue)


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        song, issues, _ = check_song(Path(args.song_dir))
    except ModelError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    _print_issues(issues)
    errors = [issue for issue in issues if issue.severity == "error"]
    warnings = [issue for issue in issues if issue.severity == "warning"]
    if errors:
        print(f"{song.id}: {len(errors)} error(es), {len(warnings)} advertencia(s).")
        return 1
    print(f"{song.id}: OK ({len(warnings)} advertencia(s)).")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    try:
        result = build_song(Path(args.song_dir))
    except ModelError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    except SongValidationError as exc:
        _print_issues(exc.issues)
        print(f"build abortado: {exc}", file=sys.stderr)
        return 1
    for issue in result.issues:
        print(issue)
    print(f"{result.song.id}: {len(result.exports)} exportación(es) generada(s).")
    for record in result.exports:
        print(f"  - {record.path}")
    if result.report_path:
        print(f"  - {result.report_path.name}")
    return 0


def _cmd_parse(args: argparse.Namespace) -> int:
    path = Path(args.sheet)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        print(f"[error] No existe el archivo: {path}", file=sys.stderr)
        return 2
    try:
        layout = get_layout(args.font)
    except LayoutError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    sheet = parse_sheet(text, layout)
    print(f"{path}: {len(sheet.blocks)} bloque(s) detectado(s) · layout: {layout.name}.")
    for block in sheet.blocks:
        section_tag = f" [{block.section_label}]" if block.section_label else ""
        print(f"\nLínea {block.lyric_line_number}{section_tag}: {block.text}")
        for placement in block.chords:
            token = placement.token
            anchor = f"{token[:placement.offset]}|{token[placement.offset:]}"
            print(
                f"  col {placement.column:>3} x={placement.x:6.2f}em -> {placement.chord:<5} "
                f"en '{anchor}' (before={placement.before}, offset={placement.offset}, "
                f"dist={placement.distance:.2f}em)"
            )
        for warning in block.warnings:
            print(f"  aviso: {warning}")
    if sheet.instrumental_lines:
        print(f"\nLíneas instrumentales detectadas ({len(sheet.instrumental_lines)}):")
        for inst in sheet.instrumental_lines:
            rep = f" (x{inst.repeat})" if inst.repeat > 1 else ""
            sec = f"[{inst.section_label}] " if inst.section_label else ""
            print(f"  línea {inst.line_number}: {sec}{' '.join(inst.chords)}{rep}")
    if sheet.tabs:
        print(f"\nBloques de tablatura detectados: {len(sheet.tabs)}")
    if sheet.notes:
        print("\nNotas entre paréntesis detectadas:")
        for note in sheet.notes:
            print(f"  - {note}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    root = Path(args.songs_dir)
    if not root.is_dir():
        print(f"[error] No existe el directorio: {root}", file=sys.stderr)
        return 2
    found = 0
    for song_yaml in sorted(root.glob("*/song.yaml")):
        try:
            song = load_song(song_yaml.parent)
        except ModelError as exc:
            print(f"{song_yaml.parent.name}: inválida ({exc})")
            found += 1
            continue
        found += 1
        versions = ", ".join(version.id for version in song.versions) or "(sin versiones)"
        print(f"{song.id}: {song.title} — versiones: {versions}")
        for version in song.versions:
            variants = "/".join(version.variants)
            lyrics = "/".join(version.lyric_tracks)
            print(f"  - {version.id}: variantes={variants}, letras={lyrics}")
        exports = sorted((song_yaml.parent / "exports").glob("*.cho")) if (song_yaml.parent / "exports").is_dir() else []
        if exports:
            print(f"  exportaciones: {len(exports)} archivo(s) en exports/")
    if not found:
        print(f"No se encontraron canciones en {root}.")
    return 0


def _cmd_export_campfire(args: argparse.Namespace) -> int:
    songs_dir = Path(args.songs_dir)
    out_dir = Path(args.out)
    include_drafts = bool(args.include_drafts)
    if not songs_dir.is_dir():
        print(f"[error] No existe el directorio: {songs_dir}", file=sys.stderr)
        return 2

    if include_drafts:
        print("[aviso] --include-drafts activo: se incluyen borradores que pasan con 0 errores (pueden tener advertencias o pendientes de review).")

    out_dir.mkdir(parents=True, exist_ok=True)
    exported_names: set[str] = set()
    exported_songs = 0
    retained: list[tuple[str, list[str]]] = []

    for song_yaml in sorted(songs_dir.glob("*/song.yaml")):
        song_dir = song_yaml.parent
        try:
            song, issues, _ = check_song(song_dir)
        except ModelError as exc:
            retained.append((song_dir.name, [f"error de modelo: {exc}"]))
            continue

        ready, reasons = campfire_readiness(song, issues)
        errors = sum(1 for issue in issues if issue.severity == "error")
        eligible = (errors == 0) if include_drafts else ready
        if not eligible:
            retained.append((song.id, reasons or [f"{errors} error(es)"]))
            continue

        cho_files = sorted((song_dir / "exports").glob("*.cho")) if (song_dir / "exports").is_dir() else []
        if not cho_files:
            retained.append((song.id, ["sin archivos exports/*.cho (ejecutar songs build)"]))
            continue

        for cho_file in cho_files:
            shutil.copy2(cho_file, out_dir / cho_file.name)
            exported_names.add(cho_file.name)
        exported_songs += 1

    removed = 0
    for stale in sorted(out_dir.glob("*.cho")):
        if stale.name not in exported_names:
            stale.unlink()
            removed += 1

    print(
        f"Exportación a Campfire ({out_dir}): {exported_songs} canción(es), "
        f"{len(exported_names)} archivo(s) .cho exportado(s)."
    )
    if removed:
        print(f"Archivos .cho obsoletos eliminados de {out_dir}: {removed}.")
    if retained:
        print(f"Canciones retenidas ({len(retained)}):")
        for song_id, reasons in retained:
            print(f"  - {song_id}: {', '.join(reasons)}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    options = IngestOptions(
        language=args.language,
        layout=args.layout,
        video_ocr=not args.no_ocr,
        ocr_interval=args.ocr_interval,
        ocr_crop=args.ocr_crop,
        ocr_engine=args.ocr_engine,
        asr_model=args.asr_model,
    )
    try:
        summary = ingest_song(
            args.inputs,
            Path(args.out),
            song_id=args.id,
            title=args.title,
            artist=args.artist,
            composer=args.composer,
            version_id=args.version,
            options=options,
            build=args.build,
            force=args.force,
        )
    except (IngestError, ModelError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    print(f"{summary.song_id}: ingesta completada en {summary.song_dir}")
    for ext in summary.extractions:
        layout_info = f" · layout={ext.source.layout}" if ext.source.layout else ""
        print(
            f"  - fuente '{ext.source.id}' ({ext.source.kind}, adaptador={ext.adapter}{layout_info}): "
            f"roles={','.join(ext.source.roles)}"
        )
        for issue in ext.issues:
            print(f"    {issue}")

    if summary.draft.conflicts:
        print(f"Conflictos entre fuentes ({len(summary.draft.conflicts)}):")
        for conflict in summary.draft.conflicts:
            print(f"  - {conflict}")

    if summary.draft.version_dict is None:
        print("Nota: ninguna fuente aportó acordes/tabs; se creó song.yaml y extracted/*.json sin versión reproducible aún.")
        return 0

    _print_issues(summary.validation_issues)
    errors = [issue for issue in summary.validation_issues if issue.severity == "error"]
    warnings = [issue for issue in summary.validation_issues if issue.severity == "warning"]
    print(f"Validación del borrador: {len(errors)} error(es), {len(warnings)} advertencia(s).")
    if summary.build_result is not None:
        print(f"Exportaciones generadas: {len(summary.build_result.exports)} archivo(s) + report.md.")
    return 1 if errors else 0


def _cmd_ingest_bulk(args: argparse.Namespace) -> int:
    options = IngestOptions(
        language=args.language,
        layout=args.layout,
        video_ocr=not args.no_ocr,
        ocr_interval=args.ocr_interval,
        ocr_crop=args.ocr_crop,
        ocr_engine=args.ocr_engine,
        asr_model=args.asr_model,
    )
    try:
        report = ingest_bulk(
            Path(args.source_dir),
            Path(args.out),
            group_mode=args.group,
            only=args.only,
            exclude=args.exclude,
            follow_links=args.follow_links,
            max_links_per_song=args.max_links,
            skip_existing=not args.force,
            force=args.force,
            dry_run=args.dry_run,
            build=args.build,
            as_draft=args.as_draft,
            tag=args.tag,
            export_tabs=args.export_tabs,
            options=options,
        )
    except IngestError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    md = render_bulk_report(report)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(md, encoding="utf-8")
        print(f"Reporte de lote guardado en {report_path}.")
    print(md)
    failed = [o for o in report.outcomes if o.status == "failed"]
    return 1 if failed else 0


def _cmd_plan(args: argparse.Namespace) -> int:
    try:
        plan = build_curation_plan(
            args.inputs,
            group_mode=args.group,
            probe_links=args.probe_links,
            as_draft=not args.strict,
            language=args.language,
            tag=args.tag,
            only=args.only,
            exclude=args.exclude,
        )
    except IngestError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    if args.out:
        saved = save_plan_yaml(plan, Path(args.out))
        print(f"Plan editable guardado en {saved} ({len(plan.songs)} entrada(s)).")
    md = render_plan_markdown(plan)
    if args.md:
        md_path = Path(args.md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
        print(f"Resumen Markdown guardado en {md_path}.")
    print(md)
    return 0


def _cmd_apply_plan(args: argparse.Namespace) -> int:
    try:
        plan = load_plan_yaml(Path(args.plan_file))
        results = apply_curation_plan(
            plan,
            Path(args.out),
            build=not args.no_build,
            force=args.force,
            write_review=not args.no_review,
        )
    except (IngestError, OSError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    print(f"Plan aplicado ({len(results)} entrada(s)):")
    failed = 0
    for item in results:
        extra: list[str] = []
        if item.exports:
            extra.append(f"{len(item.exports)} .cho")
        if item.tab_exports:
            extra.append(f"{len(item.tab_exports)} .atex")
        if item.proposal_path:
            extra.append(f"review={item.proposal_path.name}")
        suffix = f" ({', '.join(extra)})" if extra else ""
        print(f"  - {item.song_id}: {item.status}{suffix}")
        if item.error:
            failed += 1
            print(f"      error: {item.error}")
    return 1 if failed else 0


def _cmd_add_source(args: argparse.Namespace) -> int:
    options = IngestOptions(
        language=args.language,
        layout=args.layout,
        video_ocr=not args.no_ocr,
        ocr_interval=args.ocr_interval,
        ocr_crop=args.ocr_crop,
        ocr_engine=args.ocr_engine,
        asr_model=args.asr_model,
    )
    try:
        added = add_sources_to_song(Path(args.song_dir), args.inputs, options=options)
    except (IngestError, ModelError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    print(f"Se agregaron {len(added)} fuente(s) a {args.song_dir} (sin sobrescribir versiones existentes):")
    for ext in added:
        print(f"  - {ext.source.id} ({ext.source.kind}, adaptador={ext.adapter}) -> {ext.source.path}")
        for issue in ext.issues:
            print(f"    {issue}")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    print("Herramientas locales detectadas para Songcurator:")
    for name, status, purpose in doctor_status():
        print(f"  {name:<16} {status:<28} ({purpose})")
    return 0


def _cmd_search_tabs(args: argparse.Namespace) -> int:
    report = search_tabs(
        args.title,
        artist=args.artist,
        kind=args.kind,
        limit=args.limit,
        check_robots=not args.no_robots_check,
    )
    md = render_search_markdown(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Candidatos guardados en {out_path} ({len(report.candidates)} resultado(s)).")
    else:
        print(md)
    return 0


def _cmd_tab_export(args: argparse.Namespace) -> int:
    path = Path(args.source)
    if not path.is_file():
        print(f"[error] No existe el archivo: {path}", file=sys.stderr)
        return 2
    try:
        track = parse_tablature_file(path)
    except IngestError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    if not track.measures:
        print(f"[aviso] No se detectaron compases de tablatura en {path}.", file=sys.stderr)
    if args.format == "alphatex":
        output = render_alphatex(track)
    else:
        body = render_ascii_tab(track).rstrip()
        label = track.title or "Tablatura"
        output = f"{{start_of_tab: {label}}}\n{body}\n{{end_of_tab}}\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8")
        print(f"Tablatura exportada ({len(track.measures)} compás(es), formato {args.format}) -> {out_path}")
    else:
        print(output, end="")
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    try:
        proposal = generate_review_proposal(Path(args.song_dir), find_refs=args.find_refs)
    except ModelError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(proposal, encoding="utf-8")
        print(f"Propuesta de revisión guardada en {out_path}.")
    else:
        print(proposal)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="songs",
        description="Cura fuentes heterogéneas de canciones y genera archivos ChordPro validados para Campfire.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="valida una canción sin escribir archivos")
    check_parser.add_argument("song_dir", help="directorio de la canción (contiene song.yaml)")
    check_parser.set_defaults(func=_cmd_check)

    build_parser_ = subparsers.add_parser("build", help="valida y escribe exports/*.cho y report.md")
    build_parser_.add_argument("song_dir", help="directorio de la canción (contiene song.yaml)")
    build_parser_.set_defaults(func=_cmd_build)

    parse_parser = subparsers.add_parser(
        "parse", help="muestra el borrador que produce el parser de cifras de texto"
    )
    parse_parser.add_argument("sheet", help="archivo de texto con acordes sobre la letra")
    parse_parser.add_argument(
        "--font",
        default="monospace",
        help=(
            "layout con el que se escribió la cifra: 'monospace' (texto plano, por defecto) "
            "o 'Arial' / 'Helvetica' / 'Liberation Sans' (Google Docs, documentos proporcionales)"
        ),
    )
    parse_parser.set_defaults(func=_cmd_parse)

    list_parser = subparsers.add_parser("list", help="lista las canciones de un cancionero")
    list_parser.add_argument("songs_dir", nargs="?", default="songs", help="directorio raíz (por defecto: songs)")
    list_parser.set_defaults(func=_cmd_list)

    export_cf_parser = subparsers.add_parser(
        "export-campfire",
        help="copia únicamente los .cho listos para Campfire a un directorio limpio",
    )
    export_cf_parser.add_argument("songs_dir", help="directorio raíz de canciones (p. ej. songs)")
    export_cf_parser.add_argument("--out", required=True, help="directorio destino limpio para Campfire")
    export_cf_parser.add_argument(
        "--include-drafts",
        action="store_true",
        help="incluir borradores que pasen con 0 errores aunque tengan advertencias o pendientes de review",
    )
    export_cf_parser.set_defaults(func=_cmd_export_campfire)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="ingesta una o varias fuentes de cualquier formato (txt, md, cho, docx, pdf, web, YouTube, video, audio)",
    )
    ingest_parser.add_argument("inputs", nargs="+", help="archivos locales o URLs de la canción")
    ingest_parser.add_argument("--id", help="identificador slug de la canción (por defecto se deriva del título)")
    ingest_parser.add_argument("--title", help="título de la canción")
    ingest_parser.add_argument("--artist", help="artista o intérprete")
    ingest_parser.add_argument("--composer", help="compositor")
    ingest_parser.add_argument("--out", default="songs", help="directorio raíz de canciones (por defecto: songs)")
    ingest_parser.add_argument("--version", default="principal", help="id de la versión borrador (por defecto: principal)")
    ingest_parser.add_argument("--language", default="es", help="idioma principal de la letra (por defecto: es)")
    ingest_parser.add_argument("--layout", help="forzar layout tipográfico ('Arial' o 'monospace')")
    ingest_parser.add_argument("--no-ocr", action="store_true", help="omitir OCR de overlay en fuentes de video")
    ingest_parser.add_argument("--ocr-interval", type=float, default=2.0, help="intervalo en segundos entre muestras OCR")
    ingest_parser.add_argument(
        "--ocr-crop",
        help="región de recorte OCR en video ('bottom', 'top', 'left', 'right', 'full' o 'w:h:x:y')",
    )
    ingest_parser.add_argument(
        "--ocr-engine",
        choices=["auto", "tesseract", "rapidocr"],
        default="auto",
        help="motor OCR local para overlays de video (por defecto: auto)",
    )
    ingest_parser.add_argument(
        "--asr-model",
        default="small",
        help="modelo local de faster-whisper (p. ej. tiny, base, small, medium; por defecto: small)",
    )
    ingest_parser.add_argument("--build", action="store_true", help="ejecutar build automáticamente si no hay errores")
    ingest_parser.add_argument("--force", action="store_true", help="reemplazar directorio existente con el mismo id")
    ingest_parser.set_defaults(func=_cmd_ingest)

    bulk_parser = subparsers.add_parser(
        "ingest-bulk",
        help="ingesta en lote una carpeta completa con archivos y subcarpetas heterogéneas",
    )
    bulk_parser.add_argument("source_dir", help="directorio origen (p. ej. bóveda de Obsidian o carpeta de tabs)")
    bulk_parser.add_argument("--out", default="songs", help="directorio destino de canciones (por defecto: songs)")
    bulk_parser.add_argument(
        "--group",
        choices=["auto", "folder", "file"],
        default="auto",
        help="cómo agrupar subcarpetas: auto (default: detecta artista vs canción), folder o file",
    )
    bulk_parser.add_argument("--only", action="append", help="patrón glob a incluir (repetible, p. ej. --only 'RHCP/*')")
    bulk_parser.add_argument("--exclude", action="append", help="patrón glob a excluir (repetible)")
    bulk_parser.add_argument(
        "--follow-links",
        action="store_true",
        help="descargar/procesar automáticamente enlaces YouTube/web encontrados dentro de notas .md/.txt",
    )
    bulk_parser.add_argument(
        "--max-links",
        type=int,
        default=3,
        help="máximo de enlaces a descargar por canción cuando se usa --follow-links (por defecto: 3)",
    )
    bulk_parser.add_argument("--dry-run", action="store_true", help="solo mostrar el plan detectado sin escribir ni descargar")
    bulk_parser.add_argument("--build", action="store_true", help="generar exports/*.cho y report.md para cada canción válida")
    bulk_parser.add_argument(
        "--as-draft",
        action="store_true",
        help="marcar todo el lote como borrador de apuntes personales (alignment: advisory + pendiente de revisión desde cero)",
    )
    bulk_parser.add_argument("--tag", help="etiqueta a añadir a cada canción importada (p. ej. apuntes)")
    bulk_parser.add_argument(
        "--export-tabs",
        action="store_true",
        help="exportar también archivos alphaTex (.atex) para fuentes con tablatura",
    )
    bulk_parser.add_argument("--language", default="es", help="idioma principal (por defecto: es)")
    bulk_parser.add_argument("--layout", help="forzar layout tipográfico ('Arial' o 'monospace')")
    bulk_parser.add_argument("--no-ocr", action="store_true", help="omitir OCR de overlay en videos")
    bulk_parser.add_argument("--ocr-interval", type=float, default=2.0, help="intervalo OCR en segundos")
    bulk_parser.add_argument(
        "--ocr-crop",
        help="región de recorte OCR en video ('bottom', 'top', 'left', 'right', 'full' o 'w:h:x:y')",
    )
    bulk_parser.add_argument(
        "--ocr-engine",
        choices=["auto", "tesseract", "rapidocr"],
        default="auto",
        help="motor OCR local para overlays de video (por defecto: auto)",
    )
    bulk_parser.add_argument(
        "--asr-model",
        default="small",
        help="modelo local de faster-whisper (p. ej. tiny, base, small, medium; por defecto: small)",
    )
    bulk_parser.add_argument("--force", action="store_true", help="re-importar canciones cuyo directorio ya exista")
    bulk_parser.add_argument("--report", help="guardar el reporte Markdown del lote en un archivo")
    bulk_parser.set_defaults(func=_cmd_ingest_bulk)

    plan_parser = subparsers.add_parser(
        "plan",
        help="fase 1 (agentic/human-in-the-loop): analiza carpetas, archivos o listas de links y genera un plan tentativo editable",
    )
    plan_parser.add_argument("inputs", nargs="+", help="carpetas, archivos, listas de links o URLs")
    plan_parser.add_argument("--out", help="guardar plan editable YAML (p. ej. plan.yaml)")
    plan_parser.add_argument("--md", help="guardar resumen Markdown del plan")
    plan_parser.add_argument("--group", choices=["auto", "folder", "file"], default="auto")
    plan_parser.add_argument(
        "--probe-links",
        action="store_true",
        help="consultar título/duración de enlaces YouTube con yt-dlp sin descargar videos",
    )
    plan_parser.add_argument("--strict", action="store_true", help="marcar cifras locales como strict en vez de borrador")
    plan_parser.add_argument("--language", default="es")
    plan_parser.add_argument("--tag", help="etiqueta opcional por defecto para las canciones del plan")
    plan_parser.add_argument("--only", action="append")
    plan_parser.add_argument("--exclude", action="append")
    plan_parser.set_defaults(func=_cmd_plan)

    apply_parser = subparsers.add_parser(
        "apply-plan",
        help="fase 2: ejecuta las canciones aprobadas de un plan.yaml y genera ChordPro/tabs/propuestas",
    )
    apply_parser.add_argument("plan_file", help="archivo plan.yaml previamente revisado")
    apply_parser.add_argument("--out", default="songs", help="directorio destino de canciones (por defecto: songs)")
    apply_parser.add_argument("--no-build", action="store_true", help="no ejecutar songs build automáticamente")
    apply_parser.add_argument("--no-review", action="store_true", help="no generar proposals/review.md por canción")
    apply_parser.add_argument("--force", action="store_true", help="reemplazar directorios existentes")
    apply_parser.set_defaults(func=_cmd_apply_plan)

    add_parser = subparsers.add_parser(
        "add-source",
        help="agrega una o más fuentes inmutables a una canción ya existente",
    )
    add_parser.add_argument("song_dir", help="directorio de la canción existente")
    add_parser.add_argument("inputs", nargs="+", help="archivos locales o URLs a sumar")
    add_parser.add_argument("--language", default="es", help="idioma de la fuente (por defecto: es)")
    add_parser.add_argument("--layout", help="forzar layout tipográfico ('Arial' o 'monospace')")
    add_parser.add_argument("--no-ocr", action="store_true", help="omitir OCR de overlay en video")
    add_parser.add_argument(
        "--ocr-engine",
        choices=["auto", "tesseract", "rapidocr"],
        default="auto",
        help="motor OCR local para overlays de video (por defecto: auto)",
    )
    add_parser.add_argument(
        "--asr-model",
        default="small",
        help="modelo local de faster-whisper (p. ej. tiny, base, small, medium; por defecto: small)",
    )
    add_parser.add_argument("--ocr-interval", type=float, default=2.0, help="intervalo OCR en segundos")
    add_parser.add_argument(
        "--ocr-crop",
        help="región de recorte OCR en video ('bottom', 'top', 'left', 'right', 'full' o 'w:h:x:y')",
    )
    add_parser.set_defaults(func=_cmd_add_source)

    search_parser = subparsers.add_parser(
        "search-tabs",
        help="busca y rankea candidatos web de acordes/tablaturas respetando robots.txt (no aprueba)",
    )
    search_parser.add_argument("title", help="título de la canción")
    search_parser.add_argument("--artist", help="artista o compositor")
    search_parser.add_argument(
        "--kind",
        choices=["chords", "tab", "chordpro"],
        default="chords",
        help="tipo de recurso buscado (por defecto: chords)",
    )
    search_parser.add_argument("--limit", type=int, default=10, help="máximo de candidatos a listar")
    search_parser.add_argument("--no-robots-check", action="store_true", help="omitir consulta de robots.txt por dominio")
    search_parser.add_argument("--out", help="guardar reporte Markdown en un archivo")
    search_parser.set_defaults(func=_cmd_search_tabs)

    tab_parser = subparsers.add_parser(
        "tab-export",
        help="convierte tablatura ASCII o PDF de partitura a alphaTex (.atex) o ChordPro",
    )
    tab_parser.add_argument("source", help="archivo fuente (.pdf, .txt, .md, .cho)")
    tab_parser.add_argument(
        "--format",
        choices=["alphatex", "chordpro"],
        default="alphatex",
        help="formato de salida (por defecto: alphatex)",
    )
    tab_parser.add_argument("--out", help="archivo de salida (por defecto: stdout)")
    tab_parser.set_defaults(func=_cmd_tab_export)

    review_parser = subparsers.add_parser(
        "review",
        help="genera una propuesta Markdown de revisión de overlay, tutorial y fusión entre fuentes (solo lectura)",
    )
    review_parser.add_argument("song_dir", help="directorio de la canción")
    review_parser.add_argument(
        "--find-refs",
        action="store_true",
        help="buscar y anexar candidatos de referencias web externas (respetando robots.txt)",
    )
    review_parser.add_argument("--out", help="guardar propuesta en un archivo Markdown")
    review_parser.set_defaults(func=_cmd_review)

    doctor_parser = subparsers.add_parser(
        "doctor", help="verifica qué herramientas locales opcionales están disponibles"
    )
    doctor_parser.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
