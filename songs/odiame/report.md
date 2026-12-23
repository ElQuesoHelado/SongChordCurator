# Ódiame — reporte de curación

Generado por `songs build`. Este archivo describe la versión canónica y sus exportaciones; no reemplaza la revisión auditiva contra las fuentes de referencia.

## Identidad

- **ID:** `odiame`
- **Compositor:** Rafael Otero López
- **Año:** 1913
- **Ritmo:** Vals criollo
- **Etiquetas:** vals-criollo, peruano, guitarra, voz

**Notas de la canción**

- La letra se basa en los poemas «Último Ruego» de Federico Barreto (Perú) y «A» de Guillermo Valencia (Colombia).
- El texto fuente usa Sol mayor en «Que tan sólo se odia lo querido»; la versión original usaba Do mayor. Ambas se conservan como variantes de acorde de una misma versión (una sola versión, dos variantes; no son dos arreglos distintos).
- En Campfire cada exportación lleva un subtítulo propio (por ejemplo «Ódiame (Video · Sol)») para distinguir las variantes en la biblioteca.

## Fuentes

| ID | Tipo | Título | Aporta | Ubicación |
|---|---|---|---|---|
| `texto-corregido` | text · layout Arial · letra es | Cifra corregida de la versión del video | lyrics, chords, structure, metadata | sources/texto-corregido.txt · https://docs.google.com/document/d/1-2hsj84ddbD5UlJ_IYbKgEouGcd66keUro7G_EXuUGA/edit |
| | | | | _Copia íntegra del Google Doc enlazado en el tutorial. Está escrito en Arial 11 (proporcional), así que los acordes se alinean con métricas de Arial, no contando columnas. Incluye la letra, la progresión y las notas del autor sobre Sol vs. Do y sobre la fuente poética._ |
| `video-cover-rayna` | video-youtube | Ódiame - cover (versión Julio Jaramillo) — Rayna música | performance, audio-reference, video-overlay | https://www.youtube.com/watch?v=JOJr0iryoLk |
| | | | | _Cover de referencia (3:04). Muestra acordes en pantalla; la descripción enlaza tabs del punteo en Google Drive. Pendiente de extracción._ |
| `video-tutorial-rayna` | video-youtube | Ódiame - Julio Jaramillo tutorial guitarra — Rayna música | tutorial, voicing-reference | https://www.youtube.com/watch?v=Psbzkr1xrKQ |
| | | | | _Tutorial hablado (13:54). La descripción enlaza una cifra en Google Docs. Pendiente de transcripción y extracción de digitación._ |

## Versiones

### `rayna-cover` — Cover de Rayna (vals criollo)

- Tonalidad: Em · Compás: 3/4 · Cejilla: 0 · Variante por defecto: `sol`
- Variantes: `sol` (Video · Sol), `do` (Original · Do)
- Pistas de letra: `es` (Español (cifra del video))
- Fuentes: `texto-corregido`, `video-cover-rayna`, `video-tutorial-rayna`
- Orden: estrofa_1 ×2 → estribillo → estrofa_2 ×2 → estribillo

**Notas de curación**

- La letra, la progresión y la estructura provienen de sources/texto-corregido.txt (Google Doc del tutorial, Arial 11).
- El texto fuente indica «Repite toda la estrofa anterior» al final de cada estrofa; se modela con repeat=2 en el orden.
- Los anclajes se derivan con métricas de Arial para conservar la posición visual original, incluidos acordes a mitad de palabra (p. ej. ren[B7]cor, o[Em]lvido). No se redondean a inicios de palabra.
- `songs check` re-analiza la fuente y avisa si algún anclaje canónico se aparta de la posición que le da el documento (alignment-drift).
- La variante `sol` reproduce la cifra del video; la variante `do` aplica la nota del autor sobre la versión original.
- La letra se conserva literal a la fuente, incluidas las grafías «Odiame» / «Ódiame».
- Cada exportación lleva subtítulo propio (Video · Sol / Original · Do) para distinguir las variantes en Campfire.

**Pendiente de revisión**

- [ ] Verificar en Campfire que la alineación coincide con la cifra del Google Doc y con el cover de Rayna.
- [ ] Extraer digitación/voicings y el punteo del cover/tutorial y del enlace de Google Drive.

## Exportaciones generadas

| Archivo | Versión | Variante | Letra |
|---|---|---|---|
| `odiame--rayna-cover--es--do.cho` | `rayna-cover` | `do` | `es` |
| `odiame--rayna-cover--es--sol.cho` | `rayna-cover` | `sol` | `es` |

## Validación

- Errores: **0**
- Advertencias: **0**
- Sin errores ni advertencias de las reglas automáticas.
