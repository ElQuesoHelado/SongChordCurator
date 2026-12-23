# Guía de ingesta en lote (`songs ingest-bulk`)

`songs ingest-bulk` permite importar una carpeta completa con canciones en formatos mezclados (Markdown, texto plano, ChordPro, DOCX, PDF de cifras o tablaturas, audio MP3/WAV, video MP4, y notas tipo *stub* que solo contienen enlaces de YouTube o Google Docs) sin tocar nunca los archivos originales.

---

## 1. Cómo agrupa y clasifica tus archivos

Con el modo por defecto (`--group auto`), el escáner inspecciona tu carpeta y distingue automáticamente 4 casos:

```text
mi-carpeta-de-canciones/
├── Cancion_Completa.md          -> 1 canción (tipo: sheet)
├── Partitura_GuitarPro.pdf      -> 1 canción (tipo: tab-pdf)
├── Tema_Solo_Links.md           -> 1 canción (tipo: stub-links, extrae los links de YouTube/web)
├── Presets AMP.md               -> omitida (skipped-non-song: sin acordes, tabs, links ni letra)
├── Tema_Con_Backing/            -> 1 canción multi-fuente (tipo: multi-source: PDF + MP3 juntos)
│   ├── Tema.pdf
│   └── backing.mp3
└── NombreDelArtista/            -> carpeta de artista: se divide en canciones separadas
    ├── Tema A.md                   con artist="NombreDelArtista"
    └── Tema B.md
```

### Reglas de agrupación (`--group`)

| Valor | Comportamiento | Cuándo usarlo |
|---|---|---|
| `auto` *(defecto)* | Si una subcarpeta tiene varios formatos distintos (p. ej. `.pdf` + `.mp3`) o archivos que comparten el nombre de la carpeta (p. ej. `GTR1.pdf` + `GTR2.pdf`), la agrupa como **1 canción**. Si tiene varios `.md`/`.txt`/`.cho` independientes con nombres distintos (p. ej. `Artista/Tema A.md`, `Artista/Tema B.md`), la trata como **carpeta de artista** e infiere el campo `artist`. | Bóvedas de Obsidian y carpetas mixtas. |
| `folder` | Fuerza que **cada subcarpeta** sea tratada como una sola canción con todos sus archivos como fuentes. | Cuando organizás estrictamente 1 carpeta = 1 canción. |
| `file` | Trata **cada archivo** individual como una canción separada (sin agrupar subcarpetas). | Carpetas planas de PDFs o `.cho`. |

### Qué ocurre con notas que no son canciones

Los archivos `.md`/`.txt` que no tienen acordes, ni tablatura ASCII, ni enlaces HTTP(S), ni al menos 4 líneas de letra (por ejemplo, apuntes de presets de amplificador o listas cortas) se clasifican como `skipped-non-song` y **se omiten sin crear basura** en `songs/`.

---

## 2. Flujo recomendado paso a paso

### Paso 1 — Simular primero con `--dry-run` (sin escribir ni descargar nada)

Siempre empezá revisando el plan detectado antes de importar:

```bash
.venv/bin/songs ingest-bulk "/ruta/a/tu/carpeta" --dry-run
```

Esto imprime una tabla Markdown con cada canción detectada, su ID, artista inferido, tipo (`sheet`, `tab-pdf`, `stub-links`, `multi-source`, `media`, `skip`), cantidad de archivos, cantidad de enlaces y qué notas se omitirán.

---

### Paso 2 — Importación local rápida (sin descargar videos todavía)

Si tenés muchos archivos locales (`.md`, `.pdf`, `.mp3`, tabs) mezclados con notas que tienen links de YouTube, lo más ágil es hacer primero la pasada local:

```bash
.venv/bin/songs ingest-bulk "/ruta/a/tu/carpeta" \
  --out songs \
  --as-draft \
  --tag apuntes \
  --export-tabs \
  --build \
  --report bulk-report.md
```

Qué hace cada bandera aquí:
- **Sin `--follow-links`:** no descarga nada de internet; todos los enlaces de YouTube o Google Docs encontrados en tus `.md` quedan guardados como **fuentes pendientes** en el `song.yaml` de cada canción (no se pierde ningún link).
- **`--as-draft`:** muy recomendable si tus `.md` son **apuntes manuales viejos o incompletos**. Marca las versiones generadas con `alignment: advisory` y agrega en `review` el recordatorio explícito de revisarlas desde cero contra la grabación o una fuente mejor antes de darlas por definitivas.
- **`--tag apuntes`:** etiqueta esas canciones para distinguir fácilmente qué vino de apuntes personales vs. charts ya curados.
- **`--export-tabs`:** además de generar el `.cho`, convierte automáticamente los PDFs/archivos con tablatura a **alphaTex (`.atex`)** en `songs/<id>/exports/`.
- **`--build`:** genera `exports/*.cho` y `report.md` para toda canción que tenga acordes válidos.
- **`--report bulk-report.md`:** guarda el resumen completo del lote en Markdown.

---

### Paso 3 — Procesar enlaces de YouTube / Google Docs (`--follow-links`)

Cuando quieras descargar y extraer automáticamente los links de YouTube o Google Docs que estaban dentro de tus notas `.md`:

```bash
# Ejemplo: procesar solo una subcarpeta o un subconjunto primero
.venv/bin/songs ingest-bulk "/ruta/a/tu/carpeta" \
  --only "RHCP/*" \
  --follow-links \
  --max-links 2 \
  --ocr-crop bottom \
  --as-draft \
  --build \
  --force
```

Consejos para `--follow-links`:
- Usá `--only "<patrón>"` para probar con 1–3 canciones antes de lanzar 20 descargas de YouTube seguidas.
- Si los videos son **tutoriales hablados** (sin acordes en pantalla), sumá `--no-ocr`: se salta el OCR visual y pasa directo a extracción de audio + ASR local (`faster-whisper`).
- Si los videos tienen acordes/letra en la parte inferior, sumá `--ocr-crop bottom` para acelerar y limpiar el OCR.
- Si un enlace de YouTube falla (p. ej. video borrado o URL truncada), **el lote no se aborta**: el archivo local igual se importa, el enlace queda guardado como pendiente en `song.yaml`, el fallo aparece en el reporte y el proceso sigue con las demás canciones.

---

### Paso 4 — Reanudar un lote o revisar desde cero un apunte flojo

- **Reanudación segura (idempotencia):** por defecto, si `songs/<id>` ya existe, `ingest-bulk` lo marca como `skipped-existing` y no sobrescribe tu trabajo curado. Si querés re-importar una canción específica desde cero, usá `--only "<archivo>" --force`.
- **Cuando un apunte viejo no sirve y querés rehacer la canción desde cero:**
  1. Dejá el apunte como referencia histórica en `sources/` o ignorá esa versión borrador.
  2. Sumá una fuente mejor (Google Doc, video, PDF o búsqueda web):
     ```bash
     .venv/bin/songs search-tabs "Moonlight On The River" --artist "Mac DeMarco"
     .venv/bin/songs add-source songs/moonlight-on-the-river "<url-o-archivo-mejor>"
     .venv/bin/songs review songs/moonlight-on-the-river
     ```
  3. O directamente reemplazala desde la nueva fuente con `songs ingest <fuente-nueva> --id moonlight-on-the-river --force --build`.

---

## 3. Recetas rápidas

```bash
# 1. Previsualizar toda una carpeta sin tocar nada
.venv/bin/songs ingest-bulk "/ruta/a/tu/carpeta" --dry-run

# 2. Importar solo PDFs y generar también sus tablaturas alphaTex (.atex)
.venv/bin/songs ingest-bulk "/ruta/a/tu/carpeta" --only "*.pdf" --export-tabs --build

# 3. Importar solo una canción puntual de la carpeta como borrador
.venv/bin/songs ingest-bulk "/ruta/a/tu/carpeta" --only "*Moonlight*" --as-draft --build

# 4. Excluir notas o carpetas específicas
.venv/bin/songs ingest-bulk "/ruta/a/tu/carpeta" --exclude "Presets*" --exclude "borradores/*" --build

# 5. Procesar un subconjunto de stubs con links de YouTube hablados (sin OCR)
.venv/bin/songs ingest-bulk "/ruta/a/tu/carpeta" --only "Mira*" --follow-links --no-ocr --force
```

---

## 4. Referencia completa de opciones

| Opción | Por defecto | Descripción |
|---|---|---|
| `source_dir` | *(obligatorio)* | Carpeta origen a escanear (solo lectura; nunca se modifica). |
| `--out <dir>` | `songs` | Directorio raíz donde se crean `songs/<id>/`. |
| `--group auto\|folder\|file` | `auto` | Estrategia de agrupación de subcarpetas. |
| `--only <glob>` | *(todas)* | Incluye solo rutas o nombres que coincidan con el patrón (repetible). |
| `--exclude <glob>` | *(ninguna)* | Excluye rutas o nombres que coincidan con el patrón (repetible). |
| `--dry-run` | `false` | Muestra la tabla del plan sin escribir archivos ni descargar nada. |
| `--follow-links` | `false` | Descarga e ingesta enlaces HTTP(S)/YouTube/Google Docs encontrados en `.md`/`.txt`. |
| `--max-links <N>` | `3` | Límite de enlaces a descargar por canción cuando se usa `--follow-links`. |
| `--as-draft` | `false` | Fuerza `alignment: advisory` y agrega nota de revisión desde cero (ideal para apuntes personales). |
| `--tag <texto>` | *(ninguna)* | Agrega una etiqueta en `song.yaml` a cada canción importada. |
| `--export-tabs` | `false` | Genera también archivos `.atex` (alphaTex) en `exports/` para fuentes con tablatura. |
| `--build` | `false` | Ejecuta `songs build` tras ingestar cada canción con acordes. |
| `--language <código>` | `es` | Idioma principal de la pista de letra y de OCR/ASR (`es`, `en`, …). |
| `--layout Arial\|monospace` | *(auto)* | Fuerza el layout tipográfico en lugar de detectarlo automáticamente. |
| `--no-ocr` | `false` | Omite el OCR de video (útil para tutoriales hablados con `--follow-links`). |
| `--ocr-interval <seg>` | `2.0` | Intervalo de muestreo OCR en segundos. |
| `--ocr-crop <zona>` | *(completo)* | Recorte OCR (`bottom`, `top`, `left`, `right`, `full` o `w:h:x:y`). |
| `--force` | `false` | Re-importa incluso si `songs/<id>` ya existe. |
| `--report <archivo.md>` | *(stdout)* | Guarda además el reporte Markdown del lote en un archivo. |

---

## 5. Significado de cada estado en el reporte

| Estado | Significado |
|---|---|
| `dry-run` | Canción válida detectada en modo simulación (no se escribió nada). |
| `imported` | Importada y validada sin advertencias. |
| `imported-with-warnings` | Importada con avisos pendientes (p. ej. `--as-draft`, PDF de partitura/tab, stub sin acordes aún o OCR/ASR por revisar). |
| `skipped-existing` | Ya existía `songs/<id>`; se respetó sin sobrescribir (usar `--force` para regenerar). |
| `skipped-non-song` | Nota utilitaria sin acordes, tabs, enlaces ni letra suficiente. |
| `failed` | Error puntual al procesar esa canción (detallado al final del reporte; el resto del lote continuó normalmente). |

---

## 6. Modo agentic en dos fases (`songs plan` → `songs apply-plan`)

Si querés trabajar con un agente (usando la skill `skills/curar-lote/SKILL.md`) o revisar y ajustar **canción por canción** antes de generar ningún ChordPro:

```bash
# Fase 1: analizar carpetas, archivos y/o una lista de links sin tocar songs/
.venv/bin/songs plan "/ruta/a/tu/carpeta" lista-links.md --probe-links --out plan.yaml
```

`plan.yaml` lista cada canción tentativa con:
- su tipo detectado (`sheet`, `tab-pdf`, `stub-links`, `multi-source`, `url-list-item`, `skip`);
- todos sus archivos y enlaces candidatos (con título y duración de YouTube cuando usás `--probe-links`, ideal para distinguir varias versiones de una misma canción);
- la estrategia sugerida (`approved`, `follow_links`, `as_draft`, `export_tabs`, `no_ocr`, `ocr_crop`, `find_refs`).

Después de editar o aprobar `plan.yaml` con el agente:

```bash
# Fase 2: generar solo las canciones con approved: true
.venv/bin/songs apply-plan plan.yaml --out songs
```

Esto crea `songs/<id>/`, exporta los `.cho` y `.atex` aprobados y deja en cada canción un `proposals/review.md` listo para curación final.
