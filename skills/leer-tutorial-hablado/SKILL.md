---
name: leer-tutorial-hablado
description: Combina transcripción ASR/VTT, análisis acústico de audio/pitch y búsqueda de referencias externas para curar tutoriales hablados sin elementos visuales.
---

# Skill: `leer-tutorial-hablado`

## Rol y límites no negociables

- Trabaja exclusivamente sobre fuentes inmutables (`sources/`) y evidencia extraída (`extracted/*.json` y `extracted/*.transcript.txt`).
- **Nunca** sobrescribe `versions/*.yaml` ni escribe `.cho` directamente.
- No inventa anclajes sobre sílabas sin respaldo de letra ni toma estimaciones acústicas ruidosas como verdad absoluta.

## Procedimiento (3 señales complementarias)

1. Verificar herramientas locales (`ffmpeg`, `yt-dlp`, `faster-whisper`):
   ```bash
   .venv/bin/songs doctor
   ```
2. Ingestar o sumar el video/audio hablado (con `--no-ocr` si sabés que no tiene acordes en pantalla):
   ```bash
   .venv/bin/songs ingest "<url-o-video>" --no-ocr
   ```
   Esto ejecuta automáticamente:
   - **Señal 1 (voz):** subtítulos VTT o transcripción ASR local (`faster-whisper`) → acordes nombrados (español/inglés, incluidos slash chords), cejilla, compás, secciones e indicaciones de dedos/trastes (`extracted/<fuente>.transcript.txt`).
   - **Señal 2 (audio/pitch):** análisis cromático local (`audio_chords.py`, con compuerta de silencio/ruido y suavizado Viterbi) → tonalidad estimada, timeline armónico de guitarra y **cruce de acordes corroborados por voz + audio**.
   - **Enlaces de descripción:** captura links a Google Docs / cifras enlazados por el autor del video.
3. Generar la propuesta de revisión buscando además **Señal 3 (referencias externas)**:
   ```bash
   .venv/bin/songs review songs/<id> --find-refs --out songs/<id>/proposals/tutorial.md
   ```
4. Presentar al usuario:
   - acordes **corroborados** (voz + audio) frente a los que solo aparecen en una señal;
   - tonalidad, cejilla, compás e indicaciones de digitación con timestamp;
   - referencias externas rankeadas (si el usuario aprueba una, sumarla con `.venv/bin/songs add-source songs/<id> "<url-o-archivo>"` para obtener letra literal y anclajes precisos).
