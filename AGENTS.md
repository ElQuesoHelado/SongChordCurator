# AGENTS.md — contexto operativo de Songcurator

Este archivo está pensado para **cualquier agente o persona** que retome el proyecto sin haber visto la conversación anterior. Leerlo completo antes de tocar código, fuentes o charts.

## 1. Misión y reglas no negociables

Construir un pipeline local, gratuito y basado en herramientas abiertas que:

- ingiere fuentes heterogéneas de canciones (texto, Markdown, PDF, páginas web, videos de YouTube, audio);
- las compara conservando procedencia;
- produce charts **ChordPro (`.cho`) validados** que Campfire lee y reproduce.

Reglas:

1. **Local-first y CLI-first.** Todo debe funcionar sin servicios pagos. Dependencia de ejecución: Python ≥ 3.11 + PyYAML. Pruebas con `unittest` de la stdlib.
2. **Campfire es solo lector/reproductor.** Nunca es el editor ni el almacén canónico. Si el usuario edita algo en Campfire, se re-importa como fuente nueva; jamás se sobrescribe el chart canónico desde Campfire.
3. **Las fuentes originales son inmutables.** Todo lo que esté bajo `songs/<id>/sources/` no se modifica ni se "normaliza". Las correcciones van al chart canónico o a una fuente nueva.
4. **El pipeline es el único escritor** de `versions/*.yaml`, `exports/*.cho` y `report.md`. Las skills/agentes proponen y aportan evidencia; la aprobación final de conflictos musicales y de tablaturas es humana.
5. **Procedencia siempre.** Cada versión declara sus fuentes; cada decisión de curación va en `notes`; cada duda en `review`.
6. **Nada de errores silenciosos.** Un chart con advertencias de alineación no está listo para Campfire. El modo por defecto (`alignment: strict`) bloquea el build ante cualquier discrepancia con la cifra fuente.
7. **Idioma:** el usuario escribe en español; README, reportes, mensajes de CLI y notas se mantienen en español. El código y nombres de campos/ids están en inglés o slugs en español, según lo ya establecido.

## 2. Comandos esenciales

Directorio de trabajo: raíz del repositorio (`SongChordCurator`).

```bash
# entorno ya creado
.venv/bin/songs --help
.venv/bin/songs doctor

# flujo agentic en dos fases (triaje tentativo -> aprobación -> ejecución)
.venv/bin/songs plan <carpeta-archivo-o-lista...> [--probe-links] --out plan.yaml
.venv/bin/songs apply-plan plan.yaml --out songs

# ingesta genérica individual o en lote desde cualquier formato o combinación de fuentes
.venv/bin/songs ingest <archivo-o-url> [<otra-fuente> ...] [--ocr-crop bottom] [--build]
.venv/bin/songs ingest-bulk <carpeta> [--dry-run] [--as-draft] [--follow-links] [--export-tabs] [--build]
.venv/bin/songs add-source songs/<id> <archivo-o-url>

# revisión de evidencia, búsqueda asistida de tabs y exportación de tablaturas
.venv/bin/songs review songs/<id> [--out songs/<id>/proposals/review.md]
.venv/bin/songs search-tabs "<título>" [--artist "<artista>"] [--kind chords|tab|chordpro]
.venv/bin/songs tab-export <archivo.pdf|txt|md> --format alphatex|chordpro [--out solo.atex]

# validar / construir el piloto
.venv/bin/songs check songs/odiame
.venv/bin/songs build songs/odiame

# borrador de una cifra de texto (¡elegir el layout correcto!)
.venv/bin/songs parse songs/odiame/sources/texto-corregido.txt --font Arial

# listar cancionero
.venv/bin/songs list songs

# tests (66 al último corte, todos verdes)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

`build` aborta con código 1 y **no escribe nada** si hay errores. Si pasa, elimina exportaciones obsoletas (`<song>--*.cho`), escribe `exports/*.cho` y `report.md`.

## 3. Estado actual del proyecto

Implementado en `src/songcurator/`:

- `model.py`: dataclasses y carga YAML estricta (rechaza `bool` como `int`, valida claves de variantes y campos opcionales). Soporta `artist`, `tempo`, `sha256`/`retrieved_at` en fuentes, secciones vocales, instrumentales (`intro`/`outro`/`solo`/`instrumental`) y de tablatura (`tab`).
- `metrics.py`: métricas de avance de fuente. `ARIAL_WIDTHS` (tabla en unidades em tomada de Liberation Sans, métricamente compatible con Arial) y ancho monoespaciado (0.6 em).
- `sheet.py`: parser de cifras texto/Markdown con acordes sobre letras. Soporta encabezados de sección (`[Intro]`, `[Verse]`, `[Chorus]`, …), pares separados por una línea en blanco, líneas instrumentales (`x2`), tablaturas ASCII, vocabulario ampliado (`C6/9`, `Cm7(b5)`, `C(add9)`, `B7alt`, `E7+`, …) y notación latina (`Mim`, `Si7`, `Re/Fa#`) sin falsos positivos en letras en español. Conserva offsets intra-palabra.
- `alignment.py`: re-parsea fuentes de acordes según su formato (`.txt`, `.md`, `.cho`, `.docx`, o evidencia `extracted/<id>.json` para `.pdf`/video/audio/web, sin crashear con binarios). En `strict`, todo hallazgo bloquea el build; en `advisory` queda como advertencia documentada.
- `chordpro.py`: render `.cho` compatible con Campfire (`verse`, `chorus`, `bridge`, `intro`, `outro`, `pre_chorus`, `solo`, `instrumental`, `tab`, `{artist}`, `{tempo}`). Une partes del `{subtitle}` con ` · `.
- `validate.py`: validación estructural, vocabulario de acordes, anclajes, secciones instrumentales/tab, advertencia de sección sin usar, directivas ChordPro permitidas (alineadas con `ChordProParser.kt` de Campfire) y coherencia letra exportada/canónica.
- `ingest/`: pipeline **genérico multi-formato** sin formato prioritario:
  - `contract.py`: contrato común `ExtractedDocument`/`SectionDraft`/`LineDraft`/`SourceMeta`.
  - `tools.py`: ejecutor seguro de herramientas CLI locales (`pdftotext`, `pdffonts`, `pdftoppm`, `gs`, `tesseract`, `ffmpeg`, `ffprobe`, `yt-dlp`, `whisper`).
  - `layout_detect.py`: inspección real de fuente en DOCX (`word/styles.xml`) y PDF (`pdffonts`) + detección proporcional vs monoespaciado normalizada por ancho de carácter.
  - `chords_text.py`: adaptador de texto plano y Markdown (incluye letra-sola sin inventar acordes).
  - `chordpro_in.py`: adaptador ChordPro (re-importación desde Campfire y `.cho` externos).
  - `docx_in.py`: adaptador DOCX en stdlib (`zipfile` + XML).
  - `pdf_in.py`: adaptador PDF (cifras texto, partituras/tabs Guitar Pro con reparación de glifos SMuFL como `F#m7`, y fallback OCR con `pdftoppm`/`gs` + `tesseract`).
  - `web_in.py`: adaptador Google Docs (auto-exportación `.docx` para conservar tipografía) y páginas web (con chequeo de `robots.txt` y extractor HTML `<pre>`).
  - `video_in.py`: adaptador YouTube (`yt-dlp` + enlaces de descripción + subtítulos VTT) y video local con OCR de overlay geométrico (`ffmpeg` escalado 2x + inversión automática en fondos oscuros + `--ocr-crop` + deduplicación por bandas PGM + `tesseract --psm 6 tsv`) y **fallback automático a pista de audio + ASR local** cuando no hay overlay visual ni subtítulos VTT.
  - `audio_in.py` y `audio_chords.py`: adaptador de audio local y tutoriales hablados (`ffprobe`, extracción de audio desde video con `ffmpeg`, parser VTT, análisis de acordes hablados en español/inglés incluidos *slash chords* e indicaciones de dedos/trastes + cejilla + compás + marcas de sección, ASR local `faster-whisper`/`whisper`/`whisper-cli`, **estimación acústica local de tonalidad/afinación/acordes por cromagrama + Viterbi + estimación de voicings/trastes por pitch exacto MIDI E2..E5 con `{define}` para Campfire**, y corroboración automática voz + audio).
  - `tab_search.py`: búsqueda web asistida y ranking de candidatos de cifras/tablaturas (`songs search-tabs`), con respeto estricto a `robots.txt` y detección de CAPTCHA sin evasión; requiere aprobación humana.
  - `reconcile.py`, `pipeline.py`, `bulk.py` y `planner.py`: orquestador `ingest_song` / `ingest_bulk` / `build_curation_plan` / `apply_curation_plan` / `add_sources_to_song` / `doctor_status`, copia inmutable en `sources/` con SHA-256, evidencia en `extracted/*.json`, flujo agentic en dos fases (`songs plan` → revisión humana de `plan.yaml` → `songs apply-plan`), agrupación inteligente de carpetas, detección de conflictos con creación automática de variantes y revisión explícita en `review`.
- `tablature.py`: carril de solos/tablatura (`songs tab-export`), parsea tablatura ASCII y pentagramas numéricos de PDFs Guitar Pro y exporta a **alphaTex (`.atex`)** y bloques `{start_of_tab}` para Campfire.
- `review.py`: generador de propuestas Markdown de solo lectura (`songs review [--find-refs]`) para revisar overlays OCR, tutoriales hablados + análisis acústico/voicings + corroboración voz/audio, búsqueda de referencias externas y conflictos multi-fuente sin modificar `sources/` ni `versions/*.yaml`.
- `docs/bulk-ingest.md`: guía detallada de uso en lote y flujo agentic (`songs plan` / `songs ingest-bulk`).
- `skills/`: las 5 skills operativas documentadas (`curar-lote`, `buscar-tablatura`, `leer-tutorial-hablado`, `revisar-overlay`, `proponer-fusion`).
- `builder.py`, `report.py`, `cli.py` (`songs plan|apply-plan|ingest|ingest-bulk|add-source|review|search-tabs|tab-export|doctor|list|parse|check|build`).
- `tests/test_songcurator.py` + `tests/test_ingest.py` + `tests/test_extensions.py` + `tests/test_bulk.py`: 66 tests en verde.

Piloto `songs/odiame/`:

- Una sola versión: `rayna-cover` (vals criollo, Em, 3/4, cejilla 0) con variantes `sol` y `do`.
- Exportaciones: `exports/odiame--rayna-cover--es--sol.cho` y `...--do.cho`; `report.md` generado.
- `songs check songs/odiame` → 0 errores, 0 advertencias. Confirmado visualmente en Campfire por el usuario **sin desfase**.

## 4. Alineación: lo aprendido (no repetir el error)

La cifra original de Ódiame es un Google Doc en **Arial 11** (proporcional). El texto exportado `texto-corregido.txt` conserva los espacios del documento. En Arial, un espacio mide ~0.2778 em, no lo mismo que una letra; contar columnas como si fuera monoespaciado desplaza los acordes varias palabras.

Errores que se cometieron y ya se corrigieron; no volver a introducirlos:

- Interpretar la cifra como monospace → ahora `layout: {font: Arial}` en `song.yaml`.
- Redondear anclajes a inicios de palabra → prohibido. Un anclaje puede ser `pie[B7]dad`, `ren[B7]cor`, `o[Em]lvido`, `que[Em]rido` (offset 3), `orgu[Em]llosa` (offset 4), etc. El parser calcula el límite de carácter más cercano y se copia tal cual.
- Normalizar tildes/grafías de la letra → prohibido. La letra es literal a la fuente (`Ódiame` en la primera línea, `Odiame` en la segunda, `Que tan sólo...`, etc.). `alignment` lo verifica.

Mapa de anclajes canónicos de Ódiame (Arial; `before:offset`): verificados por test. Si se regenera, debe coincidir. `Pero ten presente...` aparece 4 veces en la fuente con dos espaciados ligeramente distintos: `B7` cae en offset 3 o 4 dentro de `presente`; el chart usa 3 y `alignment` acepta cualquiera de las dos variantes del documento.

Cómo verificar la tipografía de un Google Doc:

```bash
# exportar como docx y revisar default de estilos
unzip -p documento.docx word/styles.xml | grep -o '<w:rFonts[^>]*>' | head
# o PDF -> pdffonts documento.pdf
```

Si la fuente no es Arial/Helvetica/Liberation Sans ni monospace, **no adivinar**: hay que ampliar `metrics.py` con métricas reales o detener la importación. El parser avisa de glifos sin métrica, pero no de una tipografía equivocada.

## 5. Modelo de datos (resumen para editar YAML)

`songs/<id>/song.yaml`:

```yaml
schema: 1
id: odiame
title: Ódiame
composer: ...
sources:
  - id: texto-corregido
    kind: text
    title: ...
    roles: [lyrics, chords, structure, metadata]
    path: sources/texto-corregido.txt
    url: https://docs.google.com/document/d/...
    layout: {font: Arial}   # o monospace (default)
    language: es
    notes: ...
versions:
  - id: rayna-cover
    file: versions/rayna-cover.yaml
```

`songs/<id>/versions/<version>.yaml`:

- `variants: {sol: {label, description}, do: {...}}`, `default_variant`, `lyric_tracks: {es: {label}}`.
- `sections.<id>`: `label`, `kind` (`verse`/`chorus`), `chords` (eventos con `id` y `chords: {variante: acorde}`), `lyrics.<lang>` (líneas `text` + `anchors: [{event, before, offset}]`).
- `order`: lista de `{section, repeat}`.
- `sources`, `notes`, `review`, `alignment` (`strict` por defecto).

Convenciones:

- `before` es índice de token (palabra `\S+` de la línea); `offset` es desplazamiento en caracteres dentro de ese token. `offset == len(token)` ancla después de la palabra.
- Los ids de eventos son únicos en toda la versión, no solo en la sección.
- Los acordes deben pasar `CHORD_RE` en `sheet.py` (raíces, cualidades, tensiones, slash, `N.C.`). Si una fuente usa notación no soportada, ampliar regex con tests, no esquivarla.
- `alignment: advisory` solo con justificación en `notes`; no usarlo para tapar errores de importación.
- El `{subtitle}` lo genera `chordpro.py`; no editar `.cho` a mano (se regenera en `build`).

## 6. Flujo estándar para importar una canción nueva

1. Guardar original en `songs/<id>/sources/` (sin editar). Registrar URL/fecha/notas.
2. Crear `song.yaml` con identidad y fuentes. Declarar `layout.font` y `language` de la cifra.
3. Si es cifra de texto: correr `songs parse <archivo> --font <layout>` y revisar avisos/distancia.
4. Crear `versions/<version>.yaml` con secciones, variantes, letras literales y anclajes copiados del parser. Mantener offsets intra-palabra.
5. `songs check songs/<id>` → iterar hasta 0 errores y 0 advertencias.
6. `songs build songs/<id>`; revisar `report.md`.
7. Pedir al usuario verificación visual/auditiva en Campfire.
8. Agregar tests si el caso introduce una regla nueva o un layout nuevo (por ejemplo, una línea con acordes desplazados que debe seguir detectándose).

Definición de "listo": tests verdes, `songs check` con 0/0, exportaciones `.cho` regeneradas, `report.md` actualizado, y verificación visual en Campfire por parte del usuario.

## 7. Campfire: datos útiles

- Instalación oficial en Linux: **AppImage 6.2.0** de GitHub `pandulapeter/campfire` (`https://github.com/pandulapeter/campfire/releases/download/6.2.0/campfire-6.2.0-linux-x86_64.AppImage`). El paquete AUR `campfire-bin` es otra app (`DaltonSW/campfire`); no usarlo. Alternativa sin instalar: https://campfire-songbook.com/app/ .
- El parser ChordPro de Campfire (verificado contra `ChordProParser.kt` de `pandulapeter/campfire`) acepta las directivas que emitimos: `title`, `subtitle`, `artist`, `composer`, `key`, `time`, `tempo`, `capo`, `comment`, `start_of_verse`, `start_of_chorus`, `start_of_bridge`, `start_of_intro`, `start_of_outro`, `start_of_pre_chorus`, `start_of_solo`, `start_of_instrumental`, `start_of_tab`.
- Campfire construye el nombre visible con `ChordProMetadata.displayTitle`: `{title}` + ` ({subtitle})`. Por eso el subtítulo es la forma correcta de distinguir variantes en la lista, la barra y los diálogos.
- Para re-importar tras un cambio: borrar/actualizar en Campfire la copia vieja y volver a importar el `.cho` nuevo. Campfire compara/importa por nombre y metadatos; títulos idénticos sin subtítulo parecen canciones iguales.

## 8. Fuentes, URLs e inventario

Ódiame (piloto actual):

- Google Doc del tutorial (cifra de referencia): `https://docs.google.com/document/d/1-2hsj84ddbD5UlJ_IYbKgEouGcd66keUro7G_EXuUGA/edit` (`export?format=txt|docx|pdf`). Copia local: `songs/odiame/sources/texto-corregido.txt`.
- Cover Rayna: `https://www.youtube.com/watch?v=JOJr0iryoLk` (acordes en pantalla; descripción enlaza punteo/tabs en Google Drive, pendiente).
- Tutorial Rayna: `https://www.youtube.com/watch?v=Psbzkr1xrKQ` (hablado, ~13:54; pendiente transcripción/digitación).

Roadmap de casos (URLs discutidas):

- «Así fue» (siguiente): `w5KkKteJK8o` — extractor de overlay de video.
- «Quiero perderme contigo»: `3W6nOeJIIsI`.
- «Amar y Querer»: `3O4h6vL-mTQ`; «Amor Eterno»: `qsPnKQ110Dk`.
- «Wolven Storm»: `WbmyYPANnzM`.
- Tutoriales hablados en general.
- «Cuando Llora Mi Guitarra»: `J0ZfbGhewXs` — solo/tablatura con búsqueda web asistida (proponer/rankear candidatos; aprobación humana).

Notas: varios videos de referencia no tenían subtítulos/captions disponibles vía `yt-dlp` al investigar (por eso `video_in.py` hace fallback automático a extracción de audio + ASR local `faster-whisper`). Colecciones previas del usuario (Markdown, PDFs, MP3) se tratan como material de entrada, no canónico de este pipeline.

## 9. Próximos pasos opcionales

Todo el pipeline genérico, el carril de tablaturas (alphaTex/ChordPro), la búsqueda asistida de tabs, el revisor de propuestas y las 4 skills están implementados y probados (59 tests). Siguientes mejoras opcionales según uso real:

1. Instalar el extra opcional ASR (`.venv/bin/pip install -e '.[asr]'` o `whisper-cli`) cuando quieras transcribir localmente tutoriales hablados sin subtítulos de YouTube.
2. Ingestar y curar tus próximas canciones reales (p. ej. «Así fue» `w5KkKteJK8o`, «Quiero perderme contigo» `3W6nOeJIIsI`, «Cuando Llora Mi Guitarra» `J0ZfbGhewXs`) y ajustar reglas/métricas si aparece una tipografía nueva fuera de Arial/monospace.
3. Si necesitás salida binaria `.gp5` directa además de alphaTex (`.atex`), integrar un conversor externo local (p. ej. `alphaTab` CLI o Guitar Pro importando `.atex`).

## 10. Trampas conocidas y checklist rápido

- ¿Editaste una fuente en `sources/`? **No se hace.** Crear nueva fuente.
- ¿Cambiaste `layout.font`? Re-parsear y recalcular anclajes; `alignment` estricto debe dar 0/0.
- ¿Aparece `alignment-drift` o `alignment-missing-line`? Es un error real: revisar anclaje o literalidad de la letra; no pasar a `advisory` sin decisión documentada.
- ¿Un test falla por expectativas viejas de anclajes? Actualizar la expectativa solo si la nueva posición es la correcta según el documento; los tests de Ódiame fijan posiciones exactas.
- ¿Cambias directivas ChordPro? Verificar contra el parser de Campfire y `validate.py`; añadir tests.
- ¿Añades una fuente PDF/imagen/video? No es texto directo: primero extraer texto/OCR a una fuente nueva con su procedencia, sin tocar originales.
- Un `songs check` con advertencias **no** está listo para copiar a Campfire.
