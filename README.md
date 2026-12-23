# SongChordCurator (`songcurator`)

Pipeline local y gratuito que convierte fuentes heterogéneas de una canción (texto, Markdown, ChordPro, DOCX, PDF, páginas web, YouTube/video, audio) en un **chart canónico validado** y exporta archivos ChordPro (`.cho`) listos para abrir en [Campfire](https://campfire-songbook.com), además de tablaturas **alphaTex (`.atex`)**.

La regla central: **Campfire es la capa de lectura y reproducción; este repositorio es el único que escribe el chart canónico.** Las fuentes originales son inmutables y toda decisión de curación queda registrada con su procedencia.

## Estado actual

Implementado:

- **Flujo agentic en dos fases (`songs plan` → `songs apply-plan`) + skill `curar-lote`:** recibí una carpeta, archivos sueltos o una lista de links heterogéneos, generá primero un **plan tentativo editable (`plan.yaml` + tabla Markdown)** canción por canción (tipos, enlaces/versiones candidatas con título y duración opcional vía `--probe-links`, tabs, apuntes flojos y notas omitidas) y, recién tras aprobación humana, generá los `.cho`, `.atex` y propuestas `proposals/review.md`.
- **Ingesta genérica multi-formato y en lote** (`songs ingest` / `songs ingest-bulk` / `songs add-source` / `songs doctor`): acepta cualquier canción individual o una carpeta completa (p. ej. una bóveda de Obsidian o biblioteca de tabs) sin formato prioritario — texto plano (`.txt`), Markdown (`.md`, incluidos *stubs* con enlaces de YouTube/Google Docs), ChordPro (`.cho`, incluida re-importación desde Campfire), `.docx` (detección real de tipografía desde `word/styles.xml`), `.pdf` (cifra de texto, partitura/tablatura Guitar Pro con `pdffonts`/`pdftotext` y OCR con `tesseract` para escaneos), páginas web y Google Docs (con respeto a `robots.txt`), videos de YouTube y locales (OCR de overlay con cajas geométricas de `tesseract tsv` + `ffmpeg` + enlaces de descripción) y audio/tutoriales hablados (subtítulos VTT, ASR local `faster-whisper`/`whisper`/`whisper-cli`, análisis acústico de cromagrama/acordes/tonalidad + **estimación de voicing/trastes por pitch exacto con `{define}` para Campfire** + corroboración voz+audio y sugerencia de referencias externas vía `songs review --find-refs`).
- **Reconciliación multi-fuente:** copia originales inmutables en `sources/` con SHA-256, guarda evidencia estructurada en `extracted/<fuente>.json`, compara fuentes entre sí, documenta conflictos en `review`, crea variantes automáticas ante divergencias armónicas limpias y genera el borrador canónico.
- Modelo canónico: canción → versiones → secciones (grilla de acordes + secciones vocales, instrumentales y de tablatura `{start_of_tab}`) → pistas de letra.
- Varias **variantes de acorde** por versión (p. ej. Sol vs. Do en una misma línea) y varias **pistas de letra** por versión (pensado para versiones en varios idiomas sobre la misma armonía).
- Parser de cifras de texto/Markdown (`songs parse`) **consciente de la tipografía**: métricas proporcionales de Arial/Liberation Sans/Helvetica o monoespaciadas, encabezados de sección (`[Intro]`, `[Verse]`, `[Chorus]`, …), pares separados por línea en blanco, líneas instrumentales con repeticiones (`x2`), tablaturas ASCII y notación latina (`Mim`, `Si7`, `Re/Fa#`). Conserva anclajes a nivel de carácter sin redondearlos a inicios de palabra.
- Verificación cruzada de alineación (`alignment`) multi-formato (`.txt`, `.md`, `.cho`, `.docx`, `.pdf`/`extracted/*.json`): en modo `strict` (por defecto), un anclaje desplazado, un acorde distinto o una línea cambiada **bloquea el build**.
- Exportador `.cho` compatible con el parser de Campfire (`verse`, `chorus`, `bridge`, `intro`, `outro`, `pre_chorus`, `solo`, `instrumental`, `tab`), con `{subtitle}` separado por `·` para distinguir versiones, variantes y pistas.
- Validador offline de la canción canónica y del ChordPro generado, y reporte de curación (`report.md`).
- **Carril de solos y tablatura (`songs tab-export`):** parsea tablatura ASCII y pentagramas numéricos de PDFs Guitar Pro y exporta a **alphaTex (`.atex`)** o bloques `{start_of_tab}` para Campfire.
- **Búsqueda web asistida (`songs search-tabs`):** genera consultas y rankea candidatos de cifras/tablaturas respetando `robots.txt` y sin evadir CAPTCHAs; requiere aprobación humana.
- **Revisión y propuestas de fusión (`songs review`) + skills en `skills/`:** reportes de solo lectura para limpiar OCR de video, analizar tutoriales hablados y comparar conflictos entre fuentes sin modificar archivos canónicos.

Opcional para uso futuro:

1. Instalar ASR local (`.venv/bin/pip install -e '.[asr]'` o `whisper-cli`) si se ingieren tutoriales hablados sin subtítulos.
2. Agregar métricas en `metrics.py` si aparece una tipografía proporcional distinta de Arial/Helvetica/Liberation Sans.

## Instalación

Requiere Python ≥ 3.11.

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
# Opcional: soporte ASR local para videos/tutoriales hablados sin subtítulos
.venv/bin/pip install -e '.[asr]'
.venv/bin/songs --help
.venv/bin/songs doctor
```

Sin instalar, también funciona con `PYTHONPATH=src python3 -m songcurator ...`.

Pruebas:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Uso

```bash
songs doctor                                                          # verifica herramientas locales opcionales
songs plan <carpeta-archivo-o-lista...> [--probe-links] --out plan.yaml
songs apply-plan plan.yaml --out songs                                # ejecuta solo las canciones aprobadas del plan
songs ingest <archivo-o-url> [<otra-fuente> ...] [--ocr-crop bottom] [--build]
songs ingest-bulk <carpeta> [--dry-run] [--as-draft] [--follow-links] [--export-tabs] [--build]
songs add-source songs/<id> <archivo-o-url>                           # suma una fuente inmutable sin sobrescribir versiones
songs review songs/<id> [--find-refs] [--out propuesta.md]            # propuesta de revisión/fusión + referencias externas (solo lectura)
songs search-tabs "<título>" [--artist "<artista>"] [--kind tab]      # busca y rankea candidatos respetando robots.txt
songs tab-export <archivo.pdf|txt|md> --format alphatex|chordpro      # convierte tablatura a alphaTex o ChordPro
songs list songs                                                      # lista canciones, versiones y exportaciones
songs check songs/<id>                                                # valida sin escribir archivos
songs build songs/<id>                                                # valida y escribe exports/*.cho + report.md
songs parse <fuente.txt> --font Arial                                 # borrador del parser de cifras de texto
```

### Ingesta en lote (`songs ingest-bulk`)

Para importar carpetas enteras con formatos mezclados (subcarpetas de canción, subcarpetas de artista, PDFs de tabs y apuntes `.md` con enlaces de YouTube), consultá la guía completa en [`docs/bulk-ingest.md`](docs/bulk-ingest.md).

Resumen rápido:

```bash
# 1. Previsualizar qué canciones, enlaces y notas no musicales se detectan (sin tocar nada)
songs ingest-bulk "/ruta/a/tu/carpeta" --dry-run

# 2. Importar apuntes locales como borradores revisables y exportar tabs a alphaTex
songs ingest-bulk "/ruta/a/tu/carpeta" --as-draft --tag apuntes --export-tabs --build --report bulk-report.md

# 3. Opcional: seguir también links de YouTube/web de un subconjunto
songs ingest-bulk "/ruta/a/tu/carpeta" --only "Artista/*" --follow-links --as-draft --force
```

`build` falla con código de salida 1 si hay errores y **no escribe nada** en ese caso. Las exportaciones obsoletas (`<song>--*.cho`) se eliminan al reconstruir. Un build válido para publicar debe mostrar `0 error(es), 0 advertencia(s)` en `songs check` y en el reporte.

### Salida para Campfire

Las exportaciones se generan bajo `songs/<id>/exports/` con el patrón `<id>--<version>--<idioma>--<variante>.cho` y se abren directamente en Campfire.

Cuando una misma versión tiene varias variantes de acorde o pistas de letra, cada archivo lleva un `{subtitle}` distinto (separado por ` · `) para diferenciarlas en la biblioteca de Campfire, que compone el nombre visible como `{title} ({subtitle})`.

Las directivas emitidas (`title`, `subtitle`, `artist`, `composer`, `key`, `time`, `tempo`, `capo`, `comment`, `start_of_verse`, `start_of_chorus`, `start_of_bridge`, `start_of_intro`, `start_of_outro`, `start_of_pre_chorus`, `start_of_solo`, `start_of_instrumental`, `start_of_tab`) están alineadas con el parser ChordPro de Campfire.

## Estructura del proyecto

```text
songs/
  <id>/
    song.yaml                  # identidad, notas, fuentes y referencia a versiones
    sources/                   # originales inmutables (texto, PDF, DOCX, video, audio, …)
    extracted/                 # evidencia estructurada generada por adaptadores de ingesta
    versions/
      <version>.yaml           # grilla de acordes + letras alineadas + metadatos
    exports/                   # generado por `songs build`
    report.md                  # generado por `songs build`
src/songcurator/
  model.py                     # dataclasses, carga y validación estructural de YAML
  metrics.py                   # métricas de fuente (Arial/Liberation Sans, monospace)
  sheet.py                     # parser de cifras de texto/Markdown (anclajes, secciones, tabs, notación latina)
  alignment.py                 # verificación cruzada chart ↔ fuente (txt, md, cho, docx, extracted)
  chordpro.py                  # render ChordPro compatible con Campfire
  validate.py                  # reglas de validación del chart y del .cho
  tablature.py                 # carril de solos/tablatura (ASCII / PDF Guitar Pro → alphaTex / ChordPro)
  review.py                    # propuestas de revisión/fusión en Markdown (solo lectura)
  builder.py                   # check / build / limpieza de exportaciones
  report.py                    # reporte de curación
  cli.py                       # interfaz de línea de comandos (`plan`, `apply-plan`, `ingest`, `ingest-bulk`, `add-source`, `review`, `search-tabs`, `tab-export`, `doctor`, `check`, `build`, `parse`, `list`)
  ingest/                      # pipeline genérico multi-formato (contract, layout_detect, chords_text, chordpro_in, docx_in, pdf_in, web_in, video_in, audio_in, audio_chords, tab_search, reconcile, pipeline, bulk, planner)
docs/
  bulk-ingest.md               # guía detallada de uso en lote y flujo agentic (`songs plan` / `songs ingest-bulk`)
skills/                        # skills operativas (curar-lote, buscar-tablatura, leer-tutorial-hablado, revisar-overlay, proponer-fusion)
tests/                         # suite unittest (66 tests)
AGENTS.md                      # contexto operativo y decisiones para agentes
```

## Modelo canónico

Una canción puede tener **varias versiones** (cover, original, tutorial, directo…). Una versión contiene:

- `sections`: secciones con **eventos de acorde** y **letras alineadas**.
  - Cada evento tiene un `id` único en toda la versión y un acorde por cada variante declarada:
    ```yaml
    - id: est-l4-sol-do
      chords: {sol: G, do: C}
    ```
  - La armonía vive en la sección, no dentro de la letra. Así una segunda letra (otro idioma, traducción, versión alternativa) puede reutilizar los mismos acordes y solo necesita su propia lista de anclajes.
- `variants`: variantes de acorde de la versión. Cada exportación elige una.
- `lyric_tracks`: pistas de letra declaradas. Cada exportación elige una.
- `order`: secuencia de secciones, con repetición opcional (`repeat: 2`).
- `sources`: ids de las fuentes de `song.yaml` que respaldan la versión.
- `alignment`: `strict` (por defecto) o `advisory`. En `strict`, cualquier discrepancia con la cifra fuente es error; en `advisory`, queda como advertencia y debe justificarse en `notes` (por ejemplo, una corrección deliberada que se aparta del documento).
- `notes` y `review`: decisiones de curación y puntos pendientes de verificar.

Cada fuente de `song.yaml` puede declarar:

- `layout.font`: tipografía con la que se escribió la cifra. `Arial` (alias `Helvetica`, `Liberation Sans`) usa métricas proporcionales; `monospace` es el valor por defecto para texto plano.
- `language`: idioma de la letra de la fuente. Si se declara, la verificación de alineación exige que **todas** las líneas de esa pista aparezcan literalmente en la fuente (tildes y grafías incluidas).

### Anclajes de letra

Cada línea de letra es texto plano; sus anclajes apuntan a un token (palabra separada por espacios) y a un desplazamiento dentro de ese token:

```yaml
- text: Que tan sólo se odia lo querido
  anchors:
    - {event: est-l4-sol-do, before: 0, offset: 0}   # [G]Que...
    - {event: est-l4-b7, before: 4, offset: 0}       # ...se [B7]odia...
    - {event: est-l4-em, before: 6, offset: 3}       # ...lo que[Em]rido
```

`offset` puede caer a mitad de palabra: el renderizador inserta `[Acorde]` exactamente antes de ese carácter y la letra visible no cambia. **No se redondean los anclajes a inicios de palabra**: en una cifra real el acorde suele marcar la sílaba donde cambia la armonía (p. ej. `pie[B7]dad`, `ren[B7]cor`, `o[Em]lvido`).

### Por qué grilla + variantes + pistas de letra

- **Versiones:** dos arreglos distintos no se fuerzan a compartir timeline.
- **Variantes:** una corrección puntual de acorde (Sol vs. Do) no duplica la canción; se exportan ambas.
- **Pistas de letra:** un chart en ruso, inglés y español puede compartir la misma armonía. Si una traducción cambia la métrica, se reancla su pista sin tocar los acordes.

## Método de importación confiable

El objetivo es que un error de alineación no llegue nunca en silencio al `.cho`:

1. **Guardar la fuente** en `songs/<id>/sources/` (nunca se modifica).
2. **Registrarla** en `song.yaml` con `kind`, `roles`, `path`/`url`, `language`, `layout.font` y notas. Para un Google Doc, verificar la tipografía real exportando el `.docx` y revisando `word/styles.xml` (Arial 11 es lo habitual); no asumir monosespaciado.
3. **Borrador:** `songs parse <fuente> --font Arial` muestra la x en ems, el anclaje `pre|fijo`, `before`/`offset` y la distancia al carácter más cercano. El parser avisa si hay tabuladores, glifos sin métrica, un acorde lejos de la letra o dos acordes en la misma posición.
4. **Curar** `versions/<id>.yaml` copiando los anclajes del borrador sin redondearlos; decidir variantes, estructura y orden; anotar dudas en `review`.
5. **Validar y construir:** `songs check songs/<id>` y `songs build songs/<id>`. El verificador de alineación vuelve a parsear la fuente con su `layout` y compara cada anclaje, acorde y línea literal. Con `alignment: strict` (por defecto) cualquier deriva bloquea el build. Solo usar `alignment: advisory` cuando apartarse de la fuente sea una decisión consciente y documentada.
6. **Revisar en Campfire** la alineación visual. Si hace falta corregir algo, se corrige en la fuente canónica y se reconstruye. Si se edita en Campfire, se re-importa como una fuente nueva, nunca se sobrescribe la canónica.

Reglas de oro:

- Fuente proporcional → `layout: {font: Arial}` (o el alias que corresponda), nunca conteo de columnas.
- La letra canónica debe ser literal a la fuente (tildes, «Odiame»/«Ódiame», etc.).
- Un `check` con advertencias no está listo para Campfire.
- Ante una cifra ambigua (tabs, fuente desconocida, acordes lejos de la letra), se detiene y revisa; no se adivina.

## Reglas de validación

Errores que bloquean el build:

- Canción sin versiones o sin fuentes con roles; ids duplicados; layout de fuente no soportado; valor de `alignment` inválido.
- Versión sin variantes, letras u orden; variante por defecto inexistente; sección de orden inexistente o fuente desconocida.
- Acordes que no cumplen el vocabulario (`Em`, `B7`, `F#m7b5`, `C/G`, `Dsus4`, `Amaj7`, `G6`, `N.C.`, …).
- Eventos duplicados, sin anclaje en alguna pista de letra o referenciados por un anclaje inexistente.
- Anclajes fuera de rango, fuera de orden o compartiendo posición; líneas vacías.
- Directivas ChordPro mal formadas, desconocidas o desbalanceadas; corchetes sueltos o acordes inválidos en la salida.
- Cualquier diferencia entre la letra del `.cho` y la letra canónica (se compara el texto sin acordes ni directivas).
- En `alignment: strict`: fuente faltante, avisos del parser de la fuente, línea de letra que no coincide literalmente con la fuente, acordes distintos o anclajes desplazados respecto de la fuente.

Advertencias (no bloquean): versión sin fuentes declaradas, fuente sin `path` ni `url`, y todas las anteriores de alineación cuando la versión usa `alignment: advisory`.

La validación offline no sustituye la prueba final: **abrir el `.cho` en Campfire** sigue siendo el control de compatibilidad de referencia.

## Skills de curación

En `skills/` se incluyen las 5 skills operativas para uso agentic con herramientas acotadas:

- `curar-lote`: orquestador en dos fases — recibe carpetas o listas de links, genera el plan tentativo (`songs plan`) con versiones/tipos/tabs y tras aprobación humana ejecuta `songs apply-plan` y coordina la curación.
- `buscar-tablatura`: genera consultas, guarda candidatos con URL/sitio/fecha, respeta sitios que prohíben lectura automatizada y devuelve candidatos rankeados con evidencia; no aprueba.
- `leer-tutorial-hablado`: analiza transcripciones ASR/VTT + análisis acústico de acordes/voicings por pitch + referencias externas y propone estructura y dudas.
- `revisar-overlay`: audita y propone limpieza de OCR de acordes/letra extraído de cuadros de video.
- `proponer-fusion`: explica conflictos entre fuentes y propone variantes o una resolución.

Ninguna skill escribe directamente los archivos canónicos ni el `.cho` final: producen evidencia o propuestas que pasan por revisión humana y por el validador.
