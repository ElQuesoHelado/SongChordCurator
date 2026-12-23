---
name: proponer-fusion
description: Compara múltiples fuentes heterogéneas de una misma canción, explica conflictos armónicos o de metadatos y propone variantes o fusiones para aprobación humana.
---

# Skill: `proponer-fusion`

## Rol y límites no negociables

- Compara todas las fuentes registradas y sus archivos `extracted/*.json`.
- **Nunca** descarta una divergencia musical en silencio ni edita archivos en `sources/`.
- Ante conflictos armónicos puntuales (p. ej. `G` vs `C` en una línea, como en Ódiame), propone **variantes de acorde dentro de una misma versión** en lugar de duplicar la canción.

## Procedimiento

1. Asegurarse de que todas las fuentes estén registradas de forma inmutable (`songs ingest` / `songs add-source`).
2. Ejecutar el analizador de revisión y fusión:
   ```bash
   .venv/bin/songs review songs/<id> --out songs/<id>/proposals/fusion.md
   ```
3. Revisar las secciones generadas:
   - discrepancias de metadatos (`key`, `time`, `capo`);
   - tabla de conflictos línea por línea entre fuentes;
   - diferencias de letra (respetar literalidad; no normalizar tildes arbitrariamente).
4. Presentar al usuario una propuesta concreta de variantes y `notes`/`review`. Solo tras su aprobación aplicar cambios en `versions/<version>.yaml`, verificar `0 errores / 0 advertencias` con `.venv/bin/songs check songs/<id>` y reconstruir con `.venv/bin/songs build songs/<id>`.
