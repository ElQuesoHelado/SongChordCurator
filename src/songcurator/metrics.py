"""Font metrics for reading chord-over-lyrics sheets.

Many real chord sheets are written in a proportional font (Google Docs uses
Arial by default; Word often uses Calibri or Times New Roman). In such a sheet
the spaces before a chord are not columns: 22 spaces are narrower than 22 lyric
characters. To recover where a chord was meant to sit we measure the width of
both lines with the same font metrics and match the chord's x position to the
character underneath it.

Includes built-in advance-width tables (in em units) for:
- ``Arial`` (Liberation Sans metric-compatible)
- ``Arial Bold`` (Liberation Sans Bold)
- ``Calibri`` (Carlito metric-compatible)
- ``Times New Roman`` (Liberation Serif metric-compatible)
- ``monospace`` (fixed 0.6 em)

Also provides :func:`load_ttf_layout`, a pure-stdlib TrueType ``cmap``/``hmtx``
reader for loading exact metrics from any local ``.ttf`` font file without
external dependencies.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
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

# Arial Bold / Liberation Sans Bold advance widths in em units.
ARIAL_BOLD_WIDTHS: dict[str, float] = {
    ' ': 0.2778, '!': 0.333, '"': 0.4741, '#': 0.5562, '$': 0.5562, '%': 0.8892, '&': 0.7222, "'": 0.2378, '(': 0.333, ')': 0.333,
    '*': 0.3892, '+': 0.584, ',': 0.2778, '-': 0.333, '.': 0.2778, '/': 0.2778, '0': 0.5562, '1': 0.5562, '2': 0.5562, '3': 0.5562,
    '4': 0.5562, '5': 0.5562, '6': 0.5562, '7': 0.5562, '8': 0.5562, '9': 0.5562, ':': 0.333, ';': 0.333, '<': 0.584, '=': 0.584,
    '>': 0.584, '?': 0.6108, '@': 0.9751, 'A': 0.7222, 'B': 0.7222, 'C': 0.7222, 'D': 0.7222, 'E': 0.667, 'F': 0.6108, 'G': 0.7778,
    'H': 0.7222, 'I': 0.2778, 'J': 0.5562, 'K': 0.7222, 'L': 0.6108, 'M': 0.833, 'N': 0.7222, 'O': 0.7778, 'P': 0.667, 'Q': 0.7778,
    'R': 0.7222, 'S': 0.667, 'T': 0.6108, 'U': 0.7222, 'V': 0.667, 'W': 0.9438, 'X': 0.667, 'Y': 0.667, 'Z': 0.6108, '[': 0.333,
    '\\': 0.2778, ']': 0.333, '^': 0.584, '_': 0.5562, '`': 0.333, 'a': 0.5562, 'b': 0.6108, 'c': 0.5562, 'd': 0.6108, 'e': 0.5562,
    'f': 0.333, 'g': 0.6108, 'h': 0.6108, 'i': 0.2778, 'j': 0.2778, 'k': 0.5562, 'l': 0.2778, 'm': 0.8892, 'n': 0.6108, 'o': 0.6108,
    'p': 0.6108, 'q': 0.6108, 'r': 0.3892, 's': 0.5562, 't': 0.333, 'u': 0.6108, 'v': 0.5562, 'w': 0.7778, 'x': 0.5562, 'y': 0.5562,
    'z': 0.5, '{': 0.3892, '|': 0.2798, '}': 0.3892, '~': 0.584, '\xa0': 0.2778, '¡': 0.333, '¢': 0.5562, '£': 0.5562, '¤': 0.5562,
    '¥': 0.5562, '¦': 0.2798, '§': 0.5562, '¨': 0.333, '©': 0.7368, 'ª': 0.3701, '«': 0.5562, '¬': 0.584, '\xad': 0.0, '®': 0.7368,
    '¯': 0.5522, '°': 0.3999, '±': 0.5488, '²': 0.333, '³': 0.333, '´': 0.333, 'µ': 0.5762, '¶': 0.5562, '·': 0.333, '¸': 0.333,
    '¹': 0.333, 'º': 0.3652, '»': 0.5562, '¼': 0.834, '½': 0.834, '¾': 0.834, '¿': 0.6108, 'À': 0.7222, 'Á': 0.7222, 'Â': 0.7222,
    'Ã': 0.7222, 'Ä': 0.7222, 'Å': 0.7222, 'Æ': 1.0, 'Ç': 0.7222, 'È': 0.667, 'É': 0.667, 'Ê': 0.667, 'Ë': 0.667, 'Ì': 0.2778,
    'Í': 0.2778, 'Î': 0.2778, 'Ï': 0.2778, 'Ð': 0.7222, 'Ñ': 0.7222, 'Ò': 0.7778, 'Ó': 0.7778, 'Ô': 0.7778, 'Õ': 0.7778, 'Ö': 0.7778,
    '×': 0.584, 'Ø': 0.7778, 'Ù': 0.7222, 'Ú': 0.7222, 'Û': 0.7222, 'Ü': 0.7222, 'Ý': 0.667, 'Þ': 0.667, 'ß': 0.6108, 'à': 0.5562,
    'á': 0.5562, 'â': 0.5562, 'ã': 0.5562, 'ä': 0.5562, 'å': 0.5562, 'æ': 0.8892, 'ç': 0.5562, 'è': 0.5562, 'é': 0.5562, 'ê': 0.5562,
    'ë': 0.5562, 'ì': 0.2778, 'í': 0.2778, 'î': 0.2778, 'ï': 0.2778, 'ð': 0.6108, 'ñ': 0.6108, 'ò': 0.6108, 'ó': 0.6108, 'ô': 0.6108,
    'õ': 0.6108, 'ö': 0.6108, '÷': 0.5488, 'ø': 0.6108, 'ù': 0.6108, 'ú': 0.6108, 'û': 0.6108, 'ü': 0.6108, 'ý': 0.5562, 'þ': 0.6108,
    'ÿ': 0.5562, '€': 0.5562, '“': 0.5, '”': 0.5, '‘': 0.2778, '’': 0.2778, '–': 0.5562, '—': 1.0, '…': 1.0, '•': 0.3501,
    '™': 1.0,
}

# Calibri / Carlito metric-compatible advance widths in em units.
CALIBRI_WIDTHS: dict[str, float] = {
    ' ': 0.2261, '!': 0.3257, '"': 0.4009, '#': 0.498, '$': 0.5068, '%': 0.7148, '&': 0.6821, "'": 0.2207, '(': 0.3032, ')': 0.3032,
    '*': 0.498, '+': 0.498, ',': 0.2495, '-': 0.3062, '.': 0.2524, '/': 0.3862, '0': 0.5068, '1': 0.5068, '2': 0.5068, '3': 0.5068,
    '4': 0.5068, '5': 0.5068, '6': 0.5068, '7': 0.5068, '8': 0.5068, '9': 0.5068, ':': 0.2676, ';': 0.2676, '<': 0.498, '=': 0.498,
    '>': 0.498, '?': 0.4634, '@': 0.894, 'A': 0.5786, 'B': 0.5439, 'C': 0.5332, 'D': 0.6152, 'E': 0.4883, 'F': 0.4595, 'G': 0.6309,
    'H': 0.623, 'I': 0.252, 'J': 0.3188, 'K': 0.5195, 'L': 0.4204, 'M': 0.855, 'N': 0.6455, 'O': 0.6621, 'P': 0.5166, 'Q': 0.6729,
    'R': 0.543, 'S': 0.4595, 'T': 0.4873, 'U': 0.6416, 'V': 0.5674, 'W': 0.8896, 'X': 0.519, 'Y': 0.4873, 'Z': 0.4683, '[': 0.3066,
    '\\': 0.3862, ']': 0.3066, '^': 0.498, '_': 0.498, '`': 0.291, 'a': 0.479, 'b': 0.5254, 'c': 0.4229, 'd': 0.5254, 'e': 0.4976,
    'f': 0.3052, 'g': 0.4707, 'h': 0.5254, 'i': 0.2295, 'j': 0.2393, 'k': 0.4546, 'l': 0.2295, 'm': 0.7988, 'n': 0.5254, 'o': 0.5273,
    'p': 0.5254, 'q': 0.5254, 'r': 0.3486, 's': 0.3911, 't': 0.335, 'u': 0.5254, 'v': 0.4517, 'w': 0.7148, 'x': 0.4331, 'y': 0.4526,
    'z': 0.395, '{': 0.3145, '|': 0.4604, '}': 0.3145, '~': 0.498, '\xa0': 0.2261, '¡': 0.3257, '¢': 0.498, '£': 0.5068, '¤': 0.498,
    '¥': 0.5068, '¦': 0.498, '§': 0.498, '¨': 0.3926, '©': 0.8345, 'ª': 0.4023, '«': 0.5122, '¬': 0.498, '\xad': 0.0, '®': 0.5068,
    '¯': 0.394, '°': 0.3389, '±': 0.498, '²': 0.3359, '³': 0.3345, '´': 0.292, 'µ': 0.5498, '¶': 0.5859, '·': 0.2524, '¸': 0.3071,
    '¹': 0.2461, 'º': 0.4224, '»': 0.5122, '¼': 0.6362, '½': 0.6714, '¾': 0.6753, '¿': 0.4634, 'À': 0.5786, 'Á': 0.5786, 'Â': 0.5786,
    'Ã': 0.5786, 'Ä': 0.5786, 'Å': 0.5786, 'Æ': 0.7632, 'Ç': 0.5332, 'È': 0.4883, 'É': 0.4883, 'Ê': 0.4883, 'Ë': 0.4883, 'Ì': 0.252,
    'Í': 0.252, 'Î': 0.252, 'Ï': 0.252, 'Ð': 0.6245, 'Ñ': 0.6455, 'Ò': 0.6621, 'Ó': 0.6621, 'Ô': 0.6621, 'Õ': 0.6621, 'Ö': 0.6621,
    '×': 0.498, 'Ø': 0.6636, 'Ù': 0.6416, 'Ú': 0.6416, 'Û': 0.6416, 'Ü': 0.6416, 'Ý': 0.4873, 'Þ': 0.5166, 'ß': 0.5273, 'à': 0.479,
    'á': 0.479, 'â': 0.479, 'ã': 0.479, 'ä': 0.479, 'å': 0.479, 'æ': 0.7729, 'ç': 0.4229, 'è': 0.4976, 'é': 0.4976, 'ê': 0.4976,
    'ë': 0.4976, 'ì': 0.2295, 'í': 0.2295, 'î': 0.2295, 'ï': 0.2295, 'ð': 0.5254, 'ñ': 0.5254, 'ò': 0.5273, 'ó': 0.5273, 'ô': 0.5273,
    'õ': 0.5273, 'ö': 0.5273, '÷': 0.498, 'ø': 0.5293, 'ù': 0.5254, 'ú': 0.5254, 'û': 0.5254, 'ü': 0.5254, 'ý': 0.4526, 'þ': 0.5254,
    'ÿ': 0.4526, '€': 0.5068, '“': 0.4185, '”': 0.4185, '‘': 0.2495, '’': 0.2495, '–': 0.498, '—': 0.9053, '…': 0.6904, '•': 0.498,
    '™': 0.7051,
}

# Times New Roman / Liberation Serif metric-compatible advance widths in em units.
TIMES_WIDTHS: dict[str, float] = {
    ' ': 0.25, '!': 0.333, '"': 0.4082, '#': 0.5, '$': 0.5, '%': 0.833, '&': 0.7778, "'": 0.1802, '(': 0.333, ')': 0.333,
    '*': 0.5, '+': 0.564, ',': 0.25, '-': 0.333, '.': 0.25, '/': 0.2778, '0': 0.5, '1': 0.5, '2': 0.5, '3': 0.5,
    '4': 0.5, '5': 0.5, '6': 0.5, '7': 0.5, '8': 0.5, '9': 0.5, ':': 0.2778, ';': 0.2778, '<': 0.564, '=': 0.564,
    '>': 0.564, '?': 0.4438, '@': 0.9209, 'A': 0.7222, 'B': 0.667, 'C': 0.667, 'D': 0.7222, 'E': 0.6108, 'F': 0.5562, 'G': 0.7222,
    'H': 0.7222, 'I': 0.333, 'J': 0.3892, 'K': 0.7222, 'L': 0.6108, 'M': 0.8892, 'N': 0.7222, 'O': 0.7222, 'P': 0.5562, 'Q': 0.7222,
    'R': 0.667, 'S': 0.5562, 'T': 0.6108, 'U': 0.7222, 'V': 0.7222, 'W': 0.9438, 'X': 0.7222, 'Y': 0.7222, 'Z': 0.6108, '[': 0.333,
    '\\': 0.2778, ']': 0.333, '^': 0.4692, '_': 0.5, '`': 0.333, 'a': 0.4438, 'b': 0.5, 'c': 0.4438, 'd': 0.5, 'e': 0.4438,
    'f': 0.333, 'g': 0.5, 'h': 0.5, 'i': 0.2778, 'j': 0.2778, 'k': 0.5, 'l': 0.2778, 'm': 0.7778, 'n': 0.5, 'o': 0.5,
    'p': 0.5, 'q': 0.5, 'r': 0.333, 's': 0.3892, 't': 0.2778, 'u': 0.5, 'v': 0.5, 'w': 0.7222, 'x': 0.5, 'y': 0.5,
    'z': 0.4438, '{': 0.48, '|': 0.2002, '}': 0.48, '~': 0.541, '\xa0': 0.25, '¡': 0.333, '¢': 0.5, '£': 0.5, '¤': 0.5,
    '¥': 0.5, '¦': 0.2002, '§': 0.5, '¨': 0.333, '©': 0.7598, 'ª': 0.2759, '«': 0.5, '¬': 0.564, '\xad': 0.0, '®': 0.7598,
    '¯': 0.5, '°': 0.3999, '±': 0.5488, '²': 0.2998, '³': 0.2998, '´': 0.333, 'µ': 0.5762, '¶': 0.4531, '·': 0.333, '¸': 0.333,
    '¹': 0.2998, 'º': 0.3101, '»': 0.5, '¼': 0.75, '½': 0.75, '¾': 0.75, '¿': 0.4438, 'À': 0.7222, 'Á': 0.7222, 'Â': 0.7222,
    'Ã': 0.7222, 'Ä': 0.7222, 'Å': 0.7222, 'Æ': 0.8892, 'Ç': 0.667, 'È': 0.6108, 'É': 0.6108, 'Ê': 0.6108, 'Ë': 0.6108, 'Ì': 0.333,
    'Í': 0.333, 'Î': 0.333, 'Ï': 0.333, 'Ð': 0.7222, 'Ñ': 0.7222, 'Ò': 0.7222, 'Ó': 0.7222, 'Ô': 0.7222, 'Õ': 0.7222, 'Ö': 0.7222,
    '×': 0.564, 'Ø': 0.7222, 'Ù': 0.7222, 'Ú': 0.7222, 'Û': 0.7222, 'Ü': 0.7222, 'Ý': 0.7222, 'Þ': 0.5562, 'ß': 0.5, 'à': 0.4438,
    'á': 0.4438, 'â': 0.4438, 'ã': 0.4438, 'ä': 0.4438, 'å': 0.4438, 'æ': 0.667, 'ç': 0.4438, 'è': 0.4438, 'é': 0.4438, 'ê': 0.4438,
    'ë': 0.4438, 'ì': 0.2778, 'í': 0.2778, 'î': 0.2778, 'ï': 0.2778, 'ð': 0.5, 'ñ': 0.5, 'ò': 0.5, 'ó': 0.5, 'ô': 0.5,
    'õ': 0.5, 'ö': 0.5, '÷': 0.5488, 'ø': 0.5, 'ù': 0.5, 'ú': 0.5, 'û': 0.5, 'ü': 0.5, 'ý': 0.5, 'þ': 0.5,
    'ÿ': 0.5, '€': 0.5, '“': 0.4438, '”': 0.4438, '‘': 0.333, '’': 0.333, '–': 0.5, '—': 1.0, '…': 1.0, '•': 0.3501,
    '™': 0.98,
}

_FALLBACK_WIDTH = ARIAL_WIDTHS["?"]
_MONOSPACE_WIDTH = 0.6

_ARIAL_ALIASES = {"arial", "helvetica", "liberation sans", "sans", "sans-serif", "proportional"}
_ARIAL_BOLD_ALIASES = {"arial bold", "arial-bold", "helvetica bold", "liberation sans bold"}
_CALIBRI_ALIASES = {"calibri", "carlito"}
_TIMES_ALIASES = {"times", "times new roman", "liberation serif", "serif"}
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
ARIAL_BOLD = Layout(name="Arial Bold", widths=ARIAL_BOLD_WIDTHS)
CALIBRI = Layout(name="Calibri", widths=CALIBRI_WIDTHS)
TIMES_NEW_ROMAN = Layout(name="Times New Roman", widths=TIMES_WIDTHS)

_TTF_CACHE: dict[str, Layout] = {}


def load_ttf_layout(path: Path, *, name: str | None = None) -> Layout:
    """Read exact em advance widths from a TrueType ``.ttf`` font using Python stdlib only."""

    font_path = Path(path).expanduser().resolve()
    cache_key = str(font_path)
    if cache_key in _TTF_CACHE:
        return _TTF_CACHE[cache_key]
    try:
        data = font_path.read_bytes()
        if len(data) < 12:
            raise LayoutError(f"archivo TTF demasiado pequeño: '{font_path}'")
        num_tables = struct.unpack_from(">H", data, 4)[0]
        tables: dict[str, tuple[int, int]] = {}
        for i in range(num_tables):
            tag, _, offset, length = struct.unpack_from(">4sIII", data, 12 + i * 16)
            tables[tag.decode("latin1")] = (offset, length)
        for req in ("head", "hhea", "hmtx", "cmap"):
            if req not in tables:
                raise LayoutError(f"falta tabla TrueType '{req}' en '{font_path.name}'")

        units_per_em = struct.unpack_from(">H", data, tables["head"][0] + 18)[0]
        if units_per_em <= 0:
            raise LayoutError(f"unitsPerEm inválido en '{font_path.name}'")
        num_hmetrics = struct.unpack_from(">H", data, tables["hhea"][0] + 34)[0]
        hmtx_off = tables["hmtx"][0]
        advances = [struct.unpack_from(">H", data, hmtx_off + i * 4)[0] for i in range(num_hmetrics)]
        if not advances:
            raise LayoutError(f"tabla hmtx vacía en '{font_path.name}'")

        cmap_off = tables["cmap"][0]
        num_sub = struct.unpack_from(">H", data, cmap_off + 2)[0]
        char_to_gid: dict[str, int] = {}
        for i in range(num_sub):
            plat, enc, rel = struct.unpack_from(">HHI", data, cmap_off + 4 + i * 8)
            off = cmap_off + rel
            fmt = struct.unpack_from(">H", data, off)[0]
            if fmt == 4 and (plat, enc) in {(3, 1), (0, 3), (0, 4)}:
                seg_count = struct.unpack_from(">H", data, off + 6)[0] // 2
                end_codes = struct.unpack_from(f">{seg_count}H", data, off + 14)
                start_codes = struct.unpack_from(f">{seg_count}H", data, off + 16 + 2 * seg_count)
                id_deltas = struct.unpack_from(f">{seg_count}h", data, off + 16 + 4 * seg_count)
                id_ro_base = off + 16 + 6 * seg_count
                id_ros = struct.unpack_from(f">{seg_count}H", data, id_ro_base)
                # Extract BMP characters covering ASCII, Latin-1, Latin-Extended, Cyrillic and punctuation.
                for s in range(seg_count):
                    sc, ec = start_codes[s], end_codes[s]
                    if sc == 0xFFFF or sc > 0x2600:
                        continue
                    hi = min(ec, 0x2600)
                    for cp in range(sc, hi + 1):
                        if id_ros[s] == 0:
                            gid = (cp + id_deltas[s]) & 0xFFFF
                        else:
                            ro_pos = id_ro_base + 2 * s + id_ros[s] + 2 * (cp - sc)
                            gid = struct.unpack_from(">H", data, ro_pos)[0]
                            if gid != 0:
                                gid = (gid + id_deltas[s]) & 0xFFFF
                        if gid != 0:
                            char_to_gid[chr(cp)] = gid
                break
        if not char_to_gid:
            raise LayoutError(f"no se encontró subtabla cmap formato 4 en '{font_path.name}'")
        widths: dict[str, float] = {}
        for ch, gid in char_to_gid.items():
            adv = advances[gid] if gid < len(advances) else advances[-1]
            widths[ch] = round(adv / units_per_em, 4)
        widths["\xad"] = 0.0
    except (OSError, struct.error) as exc:
        raise LayoutError(f"no se pudo leer métricas TTF de '{font_path}': {exc}") from exc

    layout = Layout(name=name or font_path.stem, widths=widths)
    _TTF_CACHE[cache_key] = layout
    return layout


def get_layout(font: str | None) -> Layout:
    """Resolve a font name (or path to a ``.ttf`` file) to a :class:`Layout`."""

    if font is None or not str(font).strip():
        return MONOSPACE
    raw = str(font).strip()
    key = raw.lower()
    if key in _MONOSPACE_ALIASES:
        return MONOSPACE
    if key in _ARIAL_ALIASES:
        return ARIAL
    if key in _ARIAL_BOLD_ALIASES:
        return ARIAL_BOLD
    if key in _CALIBRI_ALIASES:
        return CALIBRI
    if key in _TIMES_ALIASES:
        return TIMES_NEW_ROMAN
    if key.endswith(".ttf") and Path(raw).expanduser().is_file():
        return load_ttf_layout(Path(raw))
    raise LayoutError(
        f"fuente de layout no soportada: '{font}'. "
        "Usá 'Arial', 'Arial Bold', 'Calibri', 'Times New Roman', 'monospace' o la ruta a un archivo .ttf."
    )
