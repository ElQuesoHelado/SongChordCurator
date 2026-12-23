"""Font metrics for reading chord-over-lyrics sheets.

Many real chord sheets are written in a proportional font (Google Docs uses
Arial by default). In such a sheet the spaces before a chord are not columns:
22 spaces are narrower than 22 lyric characters. To recover where a chord was
meant to sit we measure the width of both lines with the same font metrics and
match the chord's x position to the character underneath it.

``ARIAL_WIDTHS`` holds the advance width of each character in em units for
Arial (taken from the metric-compatible Liberation Sans). Sizes cancel out, so
only the font family matters: multiplying every width by the point size leaves
the mapping unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


class LayoutError(ValueError):
    """Raised when a requested sheet layout is not supported."""


# Arial / Liberation Sans advance widths in em units (ASCII + Latin-1 + typography).
ARIAL_WIDTHS: dict[str, float] = {
    ' ': 0.2778, '!': 0.2778, '"': 0.355, '#': 0.5562, '$': 0.5562, '%': 0.8892, '&': 0.667, "'": 0.1909,
    '(': 0.333, ')': 0.333, '*': 0.3892, '+': 0.584, ',': 0.2778, '-': 0.333, '.': 0.2778, '/': 0.2778,
    '0': 0.5562, '1': 0.5562, '2': 0.5562, '3': 0.5562, '4': 0.5562, '5': 0.5562, '6': 0.5562, '7': 0.5562,
    '8': 0.5562, '9': 0.5562, ':': 0.2778, ';': 0.2778, '<': 0.584, '=': 0.584, '>': 0.584, '?': 0.5562,
    '@': 1.0151, 'A': 0.667, 'B': 0.667, 'C': 0.7222, 'D': 0.7222, 'E': 0.667, 'F': 0.6108, 'G': 0.7778,
    'H': 0.7222, 'I': 0.2778, 'J': 0.5, 'K': 0.667, 'L': 0.5562, 'M': 0.833, 'N': 0.7222, 'O': 0.7778,
    'P': 0.667, 'Q': 0.7778, 'R': 0.7222, 'S': 0.667, 'T': 0.6108, 'U': 0.7222, 'V': 0.667, 'W': 0.9438,
    'X': 0.667, 'Y': 0.667, 'Z': 0.6108, '[': 0.2778, '\\': 0.2778, ']': 0.2778, '^': 0.4692, '_': 0.5562,
    '`': 0.333, 'a': 0.5562, 'b': 0.5562, 'c': 0.5, 'd': 0.5562, 'e': 0.5562, 'f': 0.2778, 'g': 0.5562,
    'h': 0.5562, 'i': 0.2222, 'j': 0.2222, 'k': 0.5, 'l': 0.2222, 'm': 0.833, 'n': 0.5562, 'o': 0.5562,
    'p': 0.5562, 'q': 0.5562, 'r': 0.333, 's': 0.5, 't': 0.2778, 'u': 0.5562, 'v': 0.5, 'w': 0.7222,
    'x': 0.5, 'y': 0.5, 'z': 0.5, '{': 0.334, '|': 0.2598, '}': 0.334, '~': 0.584, '\xa0': 0.2778,
    '¡': 0.333, '¢': 0.5562, '£': 0.5562, '¤': 0.5562, '¥': 0.5562, '¦': 0.2598, '§': 0.5562, '¨': 0.333,
    '©': 0.7368, 'ª': 0.3701, '«': 0.5562, '¬': 0.584, '\xad': 0.0, '®': 0.7368, '¯': 0.5523, '°': 0.3999,
    '±': 0.5488, '²': 0.333, '³': 0.333, '´': 0.333, 'µ': 0.5762, '¶': 0.5371, '·': 0.333, '¸': 0.333,
    '¹': 0.333, 'º': 0.3652, '»': 0.5562, '¼': 0.834, '½': 0.834, '¾': 0.834, '¿': 0.6108, 'À': 0.667,
    'Á': 0.667, 'Â': 0.667, 'Ã': 0.667, 'Ä': 0.667, 'Å': 0.667, 'Æ': 1.0, 'Ç': 0.7222, 'È': 0.667,
    'É': 0.667, 'Ê': 0.667, 'Ë': 0.667, 'Ì': 0.2778, 'Í': 0.2778, 'Î': 0.2778, 'Ï': 0.2778, 'Ð': 0.7222,
    'Ñ': 0.7222, 'Ò': 0.7778, 'Ó': 0.7778, 'Ô': 0.7778, 'Õ': 0.7778, 'Ö': 0.7778, '×': 0.584, 'Ø': 0.7778,
    'Ù': 0.7222, 'Ú': 0.7222, 'Û': 0.7222, 'Ü': 0.7222, 'Ý': 0.667, 'Þ': 0.667, 'ß': 0.6108, 'à': 0.5562,
    'á': 0.5562, 'â': 0.5562, 'ã': 0.5562, 'ä': 0.5562, 'å': 0.5562, 'æ': 0.8892, 'ç': 0.5, 'è': 0.5562,
    'é': 0.5562, 'ê': 0.5562, 'ë': 0.5562, 'ì': 0.2778, 'í': 0.2778, 'î': 0.2778, 'ï': 0.2778, 'ð': 0.5562,
    'ñ': 0.5562, 'ò': 0.5562, 'ó': 0.5562, 'ô': 0.5562, 'õ': 0.5562, 'ö': 0.5562, '÷': 0.5488, 'ø': 0.6108,
    'ù': 0.5562, 'ú': 0.5562, 'û': 0.5562, 'ü': 0.5562, 'ý': 0.5, 'þ': 0.5562, 'ÿ': 0.5, '€': 0.5562,
    '“': 0.333, '”': 0.333, '‘': 0.2222, '’': 0.2222, '–': 0.5562, '—': 1.0, '…': 1.0, '•': 0.3501, '™': 1.0,
}

_FALLBACK_WIDTH = ARIAL_WIDTHS["?"]
_MONOSPACE_WIDTH = 0.6

_ARIAL_ALIASES = {"arial", "helvetica", "liberation sans", "sans", "sans-serif", "proportional"}
_MONOSPACE_ALIASES = {"monospace", "mono", "courier", "courier new", "consolas", "dejavu sans mono"}


@dataclass(frozen=True)
class Layout:
    """How a text sheet distributes characters horizontally."""

    name: str
    widths: Mapping[str, float] | None = None
    monospace_width: float = _MONOSPACE_WIDTH

    @property
    def is_proportional(self) -> bool:
        return self.widths is not None

    def char_width(self, character: str) -> float:
        if self.widths is None:
            return self.monospace_width
        return self.widths.get(character, _FALLBACK_WIDTH)

    def prefix_width(self, text: str) -> float:
        """Width of ``text`` before its final character, in em units."""

        if self.widths is None:
            return len(text) * self.monospace_width
        return sum(self.widths.get(character, _FALLBACK_WIDTH) for character in text)

    def positions(self, text: str) -> list[float]:
        """x coordinate (in em units) of every character boundary, len(text)+1 values."""

        result = [0.0]
        total = 0.0
        for character in text:
            total += self.char_width(character)
            result.append(total)
        return result

    def unsupported_characters(self, text: str) -> set[str]:
        """Characters whose width is unknown and would use the fallback width."""

        if self.widths is None:
            return set()
        return {character for character in text if character not in self.widths}


MONOSPACE = Layout(name="monospace")
ARIAL = Layout(name="Arial", widths=ARIAL_WIDTHS)


def get_layout(font: str | None) -> Layout:
    """Resolve a font name from a source declaration to a :class:`Layout`."""

    if font is None or not str(font).strip():
        return MONOSPACE
    key = str(font).strip().lower()
    if key in _MONOSPACE_ALIASES:
        return MONOSPACE
    if key in _ARIAL_ALIASES:
        return ARIAL
    raise LayoutError(
        f"fuente de layout no soportada: '{font}'. "
        "Usá 'Arial' (o Helvetica / Liberation Sans) para documentos proporcionales "
        "o 'monospace' para texto de ancho fijo."
    )
