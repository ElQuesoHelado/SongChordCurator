---
name: leer-tutorial-hablado
description: Analiza transcripciones ASR o subtítulos VTT de tutoriales hablados para proponer acordes, cejilla, compás, estructura y dudas sin editar el chart canónico.
---

# Skill: `leer-tutorial-hablado`

## Rol y límites no negociables

- Trabaja exclusivamente sobre fuentes inmutables (`sources/`) y evidencia extraída (`extracted/*.json`).
- **Nunca** sobrescribe `versions/*.yaml` ni escribe `.cho` directamente.
- No inventa acordes ni anclajes que no aparezcan respaldados por la transcripción o por una fuente complementaria.

## Procedimiento

1. Verificar herramientas locales disponibles (ASR opcional `faster-whisper`, `whisper` o `whisper-cli`):
   ```bash
   .venv/bin/songs doctor
   ```
2. Ingestar o sumar el tutorial (YouTube o archivo de audio local):
   ```bash
   .venv/bin/songs add-source songs/<id> "<url-o-audio>"
   ```
   Esto extrae subtítulos VTT (si existen), transcripción ASR local (si está instalada), enlaces de la descripción (p. ej. Google Docs / Drive) y guarda la evidencia en `songs/<id>/extracted/<fuente>.json`.
3. Generar la propuesta de revisión estructurada:
   ```bash
   .venv/bin/songs review songs/<id> --out songs/<id>/proposals/tutorial.md
   ```
4. Presentar al usuario:
   - tonalidad, cejilla y compás mencionados con su timestamp;
   - secuencia de acordes nombrados;
   - enlaces externos detectados en la descripción del video;
   - lista explícita de dudas (`review`) que requieren confirmación auditiva antes de actualizar la versión canónica.
