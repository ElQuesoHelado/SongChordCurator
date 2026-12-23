---
name: buscar-tablatura
description: Busca, filtra y rankea candidatos web de tablaturas, solos o cifras respetando robots.txt y sin aprobar automáticamente.
---

# Skill: `buscar-tablatura`

## Rol y límites no negociables

- Produce **evidencia y candidatos rankeados** para aprobación humana.
- **Nunca** escribe ni modifica `songs/<id>/versions/*.yaml`, `exports/*.cho` ni archivos en `sources/`.
- **Respeta `robots.txt` y términos de uso:** si un sitio prohíbe lectura automatizada o muestra un CAPTCHA/desafío anti-bot, se detiene y entrega la URL al usuario para revisión manual.

## Procedimiento

1. Ejecutar la búsqueda asistida:
   ```bash
   .venv/bin/songs search-tabs "<título>" --artist "<artista>" --kind tab --out songs/<id>/proposals/candidatos-tab.md
   ```
   (Usar `--kind chords` o `--kind chordpro` si se busca cifra armónica en vez de solo/tablatura.)
2. Revisar el puntaje, el dominio y la columna `Robots` de cada candidato.
3. Si el usuario aprueba un candidato:
   - Si `Robots = OK`: sumarlo como fuente inmutable con `.venv/bin/songs add-source songs/<id> "<url>"`.
   - Si `Robots = Bloqueado`: pedir al usuario que guarde el archivo localmente y sumarlo con `.venv/bin/songs add-source songs/<id> <archivo>`.
4. Si la fuente aprobada es un PDF o ASCII de tablatura, generar borrador alphaTex/ChordPro para revisión con:
   ```bash
   .venv/bin/songs tab-export <archivo> --format alphatex --out songs/<id>/proposals/solo.atex
   ```
