---
name: curar-lote
description: Flujo agentic en dos fases para recibir una carpeta o lista de links heterogéneos, presentar un plan tentativo canción por canción y, tras aprobación humana, generar los archivos ChordPro (.cho) y tablaturas (.atex).
---

# Skill: `curar-lote` (Orquestador agentic)

## Rol y reglas no negociables

- **Flujo en dos fases (human-in-the-loop):** primero se analiza y devuelve el **plan tentativo** canción por canción; **solo después de la aprobación/ajustes del usuario** se generan los charts `.cho` y tablaturas `.atex`.
- **Fuentes inmutables:** nunca modificar la carpeta ni los archivos originales del usuario.
- **Nada de errores silenciosos:** apuntes personales viejos, OCR de video y estimaciones de audio entran como `as_draft: true` (`alignment: advisory`) hasta revisión final.

## Fase 1 — Triaje y plan tentativo

1. Recibir del usuario cualquier combinación de:
   - una o varias carpetas (p. ej. bóveda de Obsidian, carpeta de PDFs/MP3s/tabs),
   - archivos sueltos (`.md`, `.txt`, `.cho`, `.pdf`, `.docx`, `.mp3`, `.mp4`),
   - una lista de links (`.md`/`.txt` con `- Canción: https://...` o URLs directas).
2. Generar el plan editable sin escribir nada en `songs/`:
   ```bash
   .venv/bin/songs plan <carpetas-archivos-o-urls...> --probe-links --out plan.yaml
   ```
   *(Omitir `--probe-links` si querés un triaje instantáneo offline sin consultar títulos de YouTube.)*
3. Presentar al usuario la tabla tentativa generada:
   - qué tipo de input es cada canción (`sheet`, `tab-pdf`, `stub-links`, `multi-source`, `url`, `skip`);
   - cuando una canción tenga **varios links/versiones**, mostrar título y duración de cada link para que el usuario elija cuáles conservar o si separar versiones;
   - señalar **apuntes personales flojos** donde conviene activar `find_refs: true` o buscar una fuente limpia desde cero;
   - señalar notas no musicales omitidas (`approved: false`).
4. Esperar confirmación o ediciones sobre `plan.yaml` (p. ej. cambiar `approved: false`, ajustar `follow_links`, `no_ocr`, `ocr_crop`, `export_tabs`, `find_refs`, o quitar links redundantes).

## Fase 2 — Ejecución y curación final

1. Ejecutar el plan aprobado:
   ```bash
   .venv/bin/songs apply-plan plan.yaml --out songs --build
   ```
2. Para canciones con `proposals/review.md` generado (videos con overlay OCR, tutoriales hablados con análisis acústico/voicings por pitch, o conflictos entre fuentes):
   - delegar o aplicar `revisar-overlay`, `leer-tutorial-hablado`, `buscar-tablatura` o `proponer-fusion` según corresponda;
   - proponer cambios concretos al usuario antes de editar `versions/<version>.yaml`.
3. Verificar cada canción curada hasta `0 error(es), 0 advertencia(s)` y reconstruir:
   ```bash
   .venv/bin/songs check songs/<id>
   .venv/bin/songs build songs/<id>
   ```
