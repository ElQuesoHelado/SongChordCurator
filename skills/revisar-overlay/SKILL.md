---
name: revisar-overlay
description: Inspecciona y propone la limpieza de OCR extraído de overlays de video (acordes y letra en pantalla) antes de curar el chart canónico.
---

# Skill: `revisar-overlay`

## Rol y límites no negociables

- El OCR de video es siempre un **borrador de evidencia**, nunca un chart final.
- **Nunca** modifica el video original en `sources/` ni escribe `.cho` sin pasar por curación y `songs check`.

## Procedimiento

1. Ingestar el video o URL de YouTube. Si los acordes/letras ocupan una franja específica (p. ej. subtítulos abajo), usar `--ocr-crop bottom` y ajustar `--ocr-interval`:
   ```bash
   .venv/bin/songs ingest "<url-o-video>" --ocr-crop bottom --ocr-interval 1.5
   ```
2. Inspeccionar la evidencia JSON generada en `songs/<id>/extracted/<fuente>.json` y generar el reporte de revisión:
   ```bash
   .venv/bin/songs review songs/<id> --out songs/<id>/proposals/overlay.md
   ```
3. Detectar y documentar para el usuario:
   - posibles confusiones típicas de OCR (`B` vs `8`, `F#m` vs `Fm`, tildes perdidas, marcas `//` de repetición);
   - timestamps donde falta un acorde o se repite el mismo cuadro;
   - comparación contra una fuente de letra limpia si existe en `sources/`.
4. Esperar aprobación humana antes de pasar los anclajes curados a `versions/<version>.yaml` y validar con `.venv/bin/songs check songs/<id>`.
