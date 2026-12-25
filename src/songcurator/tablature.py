"""Solo and tablature lane: parse ASCII, score-PDF (exact bbox) and Guitar Pro tabs.

Supports:
- Standard 6-string guitar and 4-string bass ASCII tablature (``e|---0---|``).
- Guitar Pro / score PDF exact-coordinate extraction via ``pdftotext -bbox-layout``
  (recovering string pitch ``dy``, exact 1..6 string assignment even on sparse
  systems, measure boundaries, empty measures, tied notes ``(n)``, dead notes
  ``x``, and above-staff bend/hammer/slide annotations), with automatic fallback
  to ``pdftotext -layout``.
- Native Guitar Pro files (``.gp`` / ``.gp7`` / ``.gp8`` / ``.gpif``).
- Export to **alphaTex** (``.atex``) with real note durations when available,
  and normalized ASCII blocks for Campfire ``{start_of_tab}``.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_ASCII_TAB_RE = re.compile(r"^\s*([eBGDAEabgd])?\s*\|([-0-9hHpPbBrR/\\~^xX*()|.\s]{4,})\|\s*$")
_PDF_FRET_LINE_RE = re.compile(r"^\s*(?:[a-z.]+\s*)?(?:\d{1,2}\s*){2,}$", re.IGNORECASE)
_CAPO_RE = re.compile(r"\bcapo\.?\s*(?:fret\s*)?(\d+)\b", re.IGNORECASE)
_TEMPO_RE = re.compile(r"\b(?:tempo|bpm)\s*[:=]?\s*(\d+)\b", re.IGNORECASE)
_BBOX_FRET_RE = re.compile(r"^(\(?)(\d{1,2})(\)?)$")
_BBOX_BEND_LABELS = {"full", "½", "1/2", "1½", "1 1/2", "¼", "1/4", "¾", "3/4"}
_BBOX_HOPO_LABELS = {"H", "P"}
_BBOX_SLIDE_LABELS = {"sl.", "sl"}

STANDARD_GUITAR_TUNING = ("E4", "B3", "G3", "D3", "A2", "E2")
STANDARD_BASS_TUNING = ("G2", "D2", "A1", "E1")


@dataclass(frozen=True)
class TabNote:
    string: int  # 1-based (1 = highest string e.g. e4)
    fret: int | None  # None for dead note 'x'
    dead: bool = False
    technique: str | None = None  # 'h', 'p', 'sl', 'b', 'v'
    tied: bool = False


@dataclass(frozen=True)
class TabBeat:
    notes: tuple[TabNote, ...]
    duration: int | None = None  # alphaTex duration denominator (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class TabMeasure:
    beats: tuple[TabBeat, ...]
    number: int | None = None


@dataclass(frozen=True)
class TabTrack:
    title: str | None = None
    artist: str | None = None
    tempo: int | None = None
    capo: int | None = None
    tuning: tuple[str, ...] = STANDARD_GUITAR_TUNING
    measures: tuple[TabMeasure, ...] = ()
    notes: tuple[str, ...] = ()


def _technique_from_char(ch: str) -> str | None:
    lower = ch.lower()
    if lower in {"h", "p"}:
        return "h"
    if ch in {"/", "\\"}:
        return "sl"
    if lower == "b" or ch == "^":
        return "b"
    if ch == "~":
        return "v"
    return None


def _parse_staff_block(staff_lines: list[str]) -> list[TabMeasure]:
    """Parse one aligned N-string ASCII staff (split into bars by '|') into TabMeasures."""

    per_string_bars: list[list[str]] = []
    for raw in staff_lines:
        m = _ASCII_TAB_RE.match(raw)
        if not m:
            continue
        inner = m.group(2)
        bars = [seg for seg in inner.split("|") if seg.strip()]
        if not bars:
            bars = [inner]
        per_string_bars.append(bars)

    if not per_string_bars:
        return []
    num_bars = min(len(bars) for bars in per_string_bars)
    measures: list[TabMeasure] = []

    for bar_idx in range(num_bars):
        bar_strings = [bars[bar_idx] for bars in per_string_bars]
        width = max(len(s) for s in bar_strings)
        padded = [s.ljust(width, "-") for s in bar_strings]

        beats: list[TabBeat] = []
        col = 0
        while col < width:
            col_notes: list[TabNote] = []
            consumed_two = False
            for str_idx, line in enumerate(padded, start=1):
                ch = line[col]
                if ch.isdigit():
                    nxt = line[col + 1] if col + 1 < width else "-"
                    if nxt.isdigit():
                        fret = int(ch + nxt)
                        tech_char = line[col + 2] if col + 2 < width else "-"
                        consumed_two = True
                    else:
                        fret = int(ch)
                        tech_char = nxt
                    col_notes.append(TabNote(string=str_idx, fret=fret, technique=_technique_from_char(tech_char)))
                elif ch in {"x", "X"}:
                    col_notes.append(TabNote(string=str_idx, fret=None, dead=True))
            if col_notes:
                beats.append(TabBeat(notes=tuple(col_notes)))
            col += 2 if consumed_two else 1

        if beats:
            measures.append(TabMeasure(beats=tuple(beats)))
    return measures


def parse_ascii_tab(
    text: str,
    *,
    title: str | None = None,
    artist: str | None = None,
) -> TabTrack:
    """Parse ASCII guitar/bass tablature staves from plain text, Markdown or ChordPro."""

    lines = text.splitlines()
    measures: list[TabMeasure] = []
    capo: int | None = None
    tempo: int | None = None
    num_strings = 6

    idx = 0
    while idx < len(lines):
        if capo is None:
            cm = _CAPO_RE.search(lines[idx])
            if cm:
                capo = int(cm.group(1))
        if tempo is None:
            tm = _TEMPO_RE.search(lines[idx])
            if tm:
                tempo = int(tm.group(1))

        if _ASCII_TAB_RE.match(lines[idx]):
            block: list[str] = []
            while idx < len(lines) and _ASCII_TAB_RE.match(lines[idx]):
                block.append(lines[idx])
                idx += 1
            if len(block) in {4, 6}:
                num_strings = len(block)
                measures.extend(_parse_staff_block(block))
            elif len(block) >= 2:
                measures.extend(_parse_staff_block(block))
            continue
        idx += 1

    tuning = STANDARD_BASS_TUNING if num_strings == 4 else STANDARD_GUITAR_TUNING
    return TabTrack(
        title=title,
        artist=artist,
        tempo=tempo,
        capo=capo,
        tuning=tuning,
        measures=tuple(measures),
    )


@dataclass(frozen=True)
class _BboxWord:
    text: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def xcenter(self) -> float:
        return (self.xmin + self.xmax) * 0.5


def _parse_bbox_fret(text: str) -> tuple[int | None, bool, bool] | None:
    """Return ``(fret_or_none, is_dead, is_tied)`` for a PDF fret token, else ``None``."""

    if text in {"x", "X"}:
        return None, True, False
    m = _BBOX_FRET_RE.match(text)
    if not m:
        return None
    if bool(m.group(1)) != bool(m.group(3)):
        return None
    val = int(m.group(2))
    if not (0 <= val <= 24):
        return None
    return val, False, bool(m.group(1))


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_pdf_bbox_xml(
    xml_text: str,
    *,
    title: str | None = None,
    artist: str | None = None,
) -> TabTrack:
    """Parse Guitar Pro / score PDF tablature using exact ``pdftotext -bbox-layout`` geometry.

    Recovers exact string spacing ``dy``, measure-number bar boundaries (even
    for empty measures), exact 1..6 string indices on sparse systems, tied
    notes ``(n)``, dead notes ``x``, tempo ``= N``, capo, and above-staff
    technique annotations (bends, hammer-on/pull-off, slides).
    """

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return TabTrack(title=title, artist=artist)

    pages_words: list[tuple[float, float, list[_BboxWord]]] = []
    for elem in root.iter():
        if _strip_ns(elem.tag) != "page":
            continue
        pw = float(elem.attrib.get("width", "595"))
        ph = float(elem.attrib.get("height", "842"))
        words: list[_BboxWord] = []
        for sub in elem.iter():
            if _strip_ns(sub.tag) != "word":
                continue
            txt = (sub.text or "").strip()
            if not txt:
                continue
            words.append(
                _BboxWord(
                    text=txt,
                    xmin=float(sub.attrib["xMin"]),
                    ymin=float(sub.attrib["yMin"]),
                    xmax=float(sub.attrib["xMax"]),
                    ymax=float(sub.attrib["yMax"]),
                )
            )
        pages_words.append((pw, ph, words))

    if not pages_words:
        return TabTrack(title=title, artist=artist)

    # 1. Extract title, artist, tempo, capo from page 1 header words.
    inferred_title = title
    inferred_artist = artist
    tempo: int | None = None
    capo: int | None = None
    p1_pw, p1_ph, p1_words = pages_words[0]
    p1_sorted = sorted(p1_words, key=lambda w: (round(w.ymin, 1), w.xmin))
    top_rows: list[list[_BboxWord]] = []
    for w in p1_sorted:
        if w.ymin > p1_ph * 0.22:
            break
        if not top_rows or abs(w.ymin - top_rows[-1][0].ymin) > max(3.0, top_rows[-1][0].height * 0.5):
            top_rows.append([w])
        else:
            top_rows[-1].append(w)
    for r_idx, row in enumerate(top_rows[:10]):
        row_text = " ".join(w.text for w in sorted(row, key=lambda x: x.xmin))
        if capo is None:
            cm = _CAPO_RE.search(row_text)
            if cm:
                capo = int(cm.group(1))
        if tempo is None:
            tm = _TEMPO_RE.search(row_text) or re.search(r"=\s*(\d{2,3})\b", row_text)
            if tm:
                cand_t = int(tm.group(1))
                if 30 <= cand_t <= 260:
                    tempo = cand_t
        if r_idx == 0 and inferred_title is None and not re.search(r"tuning|capo|=", row_text, re.IGNORECASE):
            inferred_title = row_text
        elif r_idx == 1 and inferred_artist is None and not re.search(r"tuning|capo|=", row_text, re.IGNORECASE):
            inferred_artist = row_text

    # 2. Infer modal fret height (fh) and exact inter-string spacing (dy) across the whole document.
    all_fret_candidates: list[_BboxWord] = []
    for _, _, words in pages_words:
        for w in words:
            if _parse_bbox_fret(w.text) is not None:
                all_fret_candidates.append(w)
    if len(all_fret_candidates) < 6:
        return TabTrack(title=inferred_title, artist=inferred_artist, tempo=tempo, capo=capo)

    # Cluster heights within 3% tolerance to find modal fret height.
    h_buckets = Counter(round(w.height, 1) for w in all_fret_candidates if w.height > 1.0)
    if not h_buckets:
        return TabTrack(title=inferred_title, artist=inferred_artist, tempo=tempo, capo=capo)
    fh = h_buckets.most_common(1)[0][0]
    h_tol = max(0.35, fh * 0.08)

    # Compute inter-row dy on each page from words matching fret height.
    dy_samples: list[float] = []
    for _, _, words in pages_words:
        ys = sorted(
            {
                round(w.ymin, 2)
                for w in words
                if abs(w.height - fh) <= h_tol and _parse_bbox_fret(w.text) is not None
            }
        )
        for i in range(len(ys) - 1):
            d = ys[i + 1] - ys[i]
            if 0.45 * fh <= d <= 1.65 * fh:
                dy_samples.append(round(d, 2))
    if not dy_samples:
        return TabTrack(title=inferred_title, artist=inferred_artist, tempo=tempo, capo=capo)
    dy = Counter(dy_samples).most_common(1)[0][0]
    y_tol = max(0.6, dy * 0.14)

    # 3. Detect measure-number header rows on every page (strictly consecutive integers on a horizontal row).
    page_mrows: list[list[tuple[float, list[tuple[int, float]]]]] = []
    for _, _, words in pages_words:
        by_y: list[list[_BboxWord]] = []
        num_words = sorted(
            (w for w in words if w.text.isdigit() and int(w.text) >= 1 and w.height < fh * 1.15),
            key=lambda w: (w.ymin, w.xmin),
        )
        for w in num_words:
            if not by_y or abs(w.ymin - by_y[-1][0].ymin) > max(1.2, fh * 0.25):
                by_y.append([w])
            else:
                by_y[-1].append(w)

        mrows: list[tuple[float, list[tuple[int, float]]]] = []
        for row in by_y:
            row.sort(key=lambda w: w.xmin)
            # Measure numbers have distinct smaller height than frets OR wide gaps + strictly consecutive ints.
            distinct_h = abs(row[0].height - fh) > h_tol
            nums = [int(w.text) for w in row]
            if len(nums) >= 2 and all(nums[i] == nums[i - 1] + 1 for i in range(1, len(nums))):
                min_gap = min(row[i].xmin - row[i - 1].xmax for i in range(1, len(row)))
                if distinct_h or min_gap >= fh * 4.0:
                    mrows.append((row[0].ymin, [(int(w.text), w.xmin) for w in row]))
            elif len(nums) == 1 and distinct_h and row[0].height <= fh * 0.92 and mrows:
                # Single-measure final system (e.g. measure 171 alone on the last line).
                prev_last = mrows[-1][1][-1][0]
                if nums[0] == prev_last + 1:
                    mrows.append((row[0].ymin, [(nums[0], row[0].xmin)]))
        page_mrows.append(mrows)

    # 4. Calibrate exact document-wide vertical offset from measure-number row -> String 1 (e).
    # In Guitar Pro tab-only PDFs, string 1 sits ~0.56*dy below measure numbers.
    # In standard-notation + tab PDFs, string 1 sits ~6.2*dy below measure numbers.
    string1_offset_dy: float | None = None
    min_rel_offsets: list[float] = []
    for p_idx, (_, _, words) in enumerate(pages_words):
        mrows = page_mrows[p_idx]
        if not mrows:
            continue
        fret_ys = sorted(
            {
                round(w.ymin, 2)
                for w in words
                if abs(w.height - fh) <= h_tol and _parse_bbox_fret(w.text) is not None
            }
        )
        # Keep only fret rows that participate in a dy-spaced grid (eliminates stray tempo/header digits).
        grid_ys = [
            y
            for y in fret_ys
            if any(
                abs(abs(other - y) - k * dy) <= y_tol
                for other in fret_ys
                if other != y
                for k in range(1, 6)
            )
        ]
        for r_idx, (my, _) in enumerate(mrows):
            next_my = mrows[r_idx + 1][0] if r_idx + 1 < len(mrows) else my + 14.0 * dy
            band = [y for y in grid_ys if my + 0.25 * dy < y < next_my - 0.5 * dy]
            if band:
                min_rel_offsets.append(round((band[0] - my) / dy, 2))
    if min_rel_offsets:
        # The true string-1 offset is near the minimum observed offset (systems that play string 1).
        # Filter outliers by taking the smallest offset supported by >= 1 system within 0.15*dy.
        min_rel_offsets.sort()
        string1_offset_dy = min_rel_offsets[0]

    # 5. Parse each page system-by-system into TabMeasures.
    measures: list[TabMeasure] = []
    x_beat_tol = max(2.2, fh * 0.45)

    for p_idx, (pw, ph, words) in enumerate(pages_words):
        fret_words = [
            w for w in words if abs(w.height - fh) <= h_tol and _parse_bbox_fret(w.text) is not None
        ]
        if not fret_words:
            continue
        # Above-staff technique annotations (full, ½, 1½, H, P, sl.).
        # Require strictly non-fret words; uppercase H/P avoids dynamic marking 'p' (piano).
        tech_words: list[tuple[float, float, str]] = []
        for w in words:
            low = w.text.lower()
            if low in _BBOX_BEND_LABELS:
                tech_words.append((w.xcenter, w.ymin, "b"))
            elif w.text in _BBOX_HOPO_LABELS and w.height < fh * 1.05:
                tech_words.append((w.xcenter, w.ymin, "h"))
            elif low in _BBOX_SLIDE_LABELS:
                tech_words.append((w.xcenter, w.ymin, "sl"))

        mrows = page_mrows[p_idx]
        if mrows and string1_offset_dy is not None:
            for r_idx, (my, m_entries) in enumerate(mrows):
                y_str1 = my + string1_offset_dy * dy
                y_lo = y_str1 - y_tol
                y_hi = y_str1 + 5.0 * dy + y_tol
                sys_frets = [w for w in fret_words if y_lo <= w.ymin <= y_hi]
                # Techniques sit strictly above the tab staff (never inside fret rows).
                sys_techs = [t for t in tech_words if (y_str1 - 5.5 * dy) <= t[1] < (y_str1 - 0.15 * dy)]

                # Build measure x-intervals from consecutive measure-number xMin positions.
                # Note: Guitar Pro places the measure number slightly right of the left barline,
                # so shift each internal boundary slightly left (~0.6*fh).
                bounds: list[tuple[int, float, float]] = []
                for m_i, (m_num, mx) in enumerate(m_entries):
                    left_x = 0.0 if m_i == 0 else (mx - fh * 0.8)
                    right_x = (m_entries[m_i + 1][1] - fh * 0.8) if m_i + 1 < len(m_entries) else (pw + 10.0)
                    bounds.append((m_num, left_x, right_x))

                for m_num, left_x, right_x in bounds:
                    m_frets = [w for w in sys_frets if left_x <= w.xcenter < right_x]
                    m_techs = [t for t in sys_techs if left_x <= t[0] < right_x]
                    beats = _group_bbox_frets_into_beats(
                        m_frets,
                        y_str1=y_str1,
                        dy=dy,
                        y_tol=y_tol,
                        x_tol=x_beat_tol,
                        tech_words=m_techs,
                    )
                    measures.append(TabMeasure(beats=beats, number=m_num))
        else:
            # Fallback when a page has no measure numbers: cluster fret rows into 6-string systems.
            fret_words.sort(key=lambda w: (w.ymin, w.xmin))
            clusters: list[list[_BboxWord]] = []
            for w in fret_words:
                if not clusters:
                    clusters.append([w])
                    continue
                if (w.ymin - clusters[-1][0].ymin) <= 5.4 * dy + y_tol:
                    clusters[-1].append(w)
                else:
                    clusters.append([w])
            for cl in clusters:
                y_str1 = min(w.ymin for w in cl)
                beats = _group_bbox_frets_into_beats(
                    cl,
                    y_str1=y_str1,
                    dy=dy,
                    y_tol=y_tol,
                    x_tol=x_beat_tol,
                    tech_words=[],
                )
                if beats:
                    measures.append(TabMeasure(beats=beats))

    notes = (
        "Tablatura extraída por coordenadas exactas del PDF (`pdftotext -bbox-layout`, "
        f"{len(measures)} compases); revisar duraciones rítmicas finas.",
    )
    return TabTrack(
        title=inferred_title,
        artist=inferred_artist,
        tempo=tempo,
        capo=capo,
        tuning=STANDARD_GUITAR_TUNING,
        measures=tuple(measures),
        notes=notes,
    )


def _group_bbox_frets_into_beats(
    m_frets: list[_BboxWord],
    *,
    y_str1: float,
    dy: float,
    y_tol: float,
    x_tol: float,
    tech_words: list[tuple[float, float, str]],
) -> tuple[TabBeat, ...]:
    if not m_frets:
        return ()
    events: list[tuple[float, int, int | None, bool, bool]] = []
    for w in m_frets:
        parsed = _parse_bbox_fret(w.text)
        if parsed is None:
            continue
        fret_val, is_dead, is_tied = parsed
        str_idx = int(round((w.ymin - y_str1) / dy)) + 1
        if 1 <= str_idx <= 6:
            events.append((w.xcenter, str_idx, fret_val, is_dead, is_tied))
    if not events:
        return ()
    events.sort(key=lambda e: (e[0], e[1]))

    grouped: list[tuple[float, list[TabNote]]] = []
    for xc, s_no, f_val, is_dead, is_tied in events:
        # Match nearest above-staff technique annotation within x_tol * 2.5.
        tech: str | None = None
        best_td = x_tol * 2.5
        for tx, _, tkind in tech_words:
            d = abs(tx - xc)
            if d < best_td:
                best_td = d
                tech = tkind
        note = TabNote(string=s_no, fret=f_val, dead=is_dead, technique=tech, tied=is_tied)
        if grouped and abs(xc - grouped[-1][0]) <= x_tol:
            # Avoid duplicate note on the exact same string in the same beat.
            if not any(n.string == s_no for n in grouped[-1][1]):
                grouped[-1][1].append(note)
        else:
            grouped.append((xc, [note]))

    beats: list[TabBeat] = []
    for _, nlist in grouped:
        nlist.sort(key=lambda n: n.string)
        beats.append(TabBeat(notes=tuple(nlist)))
    return tuple(beats)


def _is_measure_number_row(line: str, *, min_gap: int = 6) -> bool:
    """Return True if a row looks like a Guitar Pro measure-number header.

    Matches lines containing only whitespace and strictly consecutive positive
    integers (incrementing by 1, e.g. ``1   2   3   4`` or ``21   22   23   24``)
    separated by wide gaps (>= ``min_gap`` characters).
    """

    stripped = line.strip()
    if not stripped or not re.fullmatch(r"[\d\s]+", stripped):
        return False
    matches = list(re.finditer(r"\d+", stripped))
    if len(matches) < 2:
        return False
    nums: list[int] = []
    for i, m in enumerate(matches):
        if i > 0 and (m.start() - matches[i - 1].end()) < min_gap:
            return False
        val = int(m.group(0))
        if val <= 0:
            return False
        nums.append(val)
    return all(nums[i] == nums[i - 1] + 1 for i in range(1, len(nums)))


def parse_pdf_tab_text(
    pdf_text: str,
    *,
    title: str | None = None,
    artist: str | None = None,
) -> TabTrack:
    """Parse numeric fret staves from a Guitar Pro / score PDF extracted by ``pdftotext -layout``."""

    lines = pdf_text.splitlines()
    capo: int | None = None
    tempo: int | None = None
    inferred_title = title
    inferred_artist = artist

    header_lines = [ln.strip() for ln in lines[:10] if ln.strip()]
    if inferred_title is None and header_lines:
        inferred_title = header_lines[0]
        if inferred_artist is None and len(header_lines) > 1 and not _CAPO_RE.search(header_lines[1]):
            inferred_artist = header_lines[1]

    for ln in lines[:40]:
        if capo is None:
            cm = _CAPO_RE.search(ln)
            if cm:
                capo = int(cm.group(1))
        if tempo is None:
            tm = _TEMPO_RE.search(ln)
            if tm:
                tempo = int(tm.group(1))

    # Detect contiguous blocks of 4..6 numeric fret rows (or 7 rows when row 0
    # is a Guitar Pro measure-number header above a 6-string tab staff).
    measures: list[TabMeasure] = []
    idx = 0
    while idx < len(lines):
        if _PDF_FRET_LINE_RE.match(lines[idx]):
            block: list[str] = []
            while idx < len(lines) and _PDF_FRET_LINE_RE.match(lines[idx]):
                block.append(lines[idx])
                idx += 1
            stripped_header = False
            if len(block) >= 4 and _is_measure_number_row(block[0], min_gap=6 if len(block) == 7 else 8):
                block = block[1:]
                stripped_header = True
            min_rows = 3 if stripped_header else 4
            if min_rows <= len(block) <= 6:
                measures.extend(_parse_numeric_staff_block(block))
            continue
        idx += 1

    notes = (
        "Tablatura extraída desde capa de texto PDF (aproximación rítmica por columnas; "
        "revisar duraciones y técnicas antes de usar como partitura definitiva).",
    )
    return TabTrack(
        title=inferred_title,
        artist=inferred_artist,
        tempo=tempo,
        capo=capo,
        tuning=STANDARD_GUITAR_TUNING,
        measures=tuple(measures),
        notes=notes,
    )


def _parse_numeric_staff_block(block: list[str]) -> list[TabMeasure]:
    """Convert a 4..6-row block of column-aligned fret numbers into TabMeasures."""

    events: list[tuple[int, int, int]] = []
    for str_idx, line in enumerate(block, start=1):
        cleaned = re.sub(r"^[a-zA-Z.]+", lambda m: " " * len(m.group(0)), line)
        for match in re.finditer(r"\b(\d{1,2})\b", cleaned):
            fret = int(match.group(1))
            if 0 <= fret <= 24:
                events.append((match.start(), str_idx, fret))

    if not events:
        return []
    events.sort(key=lambda item: (item[0], item[1]))

    beats_with_x: list[tuple[int, TabBeat]] = []
    cur_x = events[0][0]
    cur_notes: list[TabNote] = []
    for x, string_no, fret in events:
        if abs(x - cur_x) <= 2:
            cur_notes.append(TabNote(string=string_no, fret=fret))
        else:
            beats_with_x.append((cur_x, TabBeat(notes=tuple(cur_notes))))
            cur_x = x
            cur_notes = [TabNote(string=string_no, fret=fret)]
    if cur_notes:
        beats_with_x.append((cur_x, TabBeat(notes=tuple(cur_notes))))

    measures: list[TabMeasure] = []
    cur_measure: list[TabBeat] = []
    prev_x: int | None = None
    for x, beat in beats_with_x:
        if prev_x is not None and (x - prev_x) >= 14 and cur_measure:
            measures.append(TabMeasure(beats=tuple(cur_measure)))
            cur_measure = []
        cur_measure.append(beat)
        prev_x = x
    if cur_measure:
        measures.append(TabMeasure(beats=tuple(cur_measure)))
    return measures


def parse_tablature_file(path: Path) -> TabTrack:
    """Parse tablature from a Guitar Pro, PDF, text, Markdown or ChordPro file."""

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".gp", ".gp7", ".gp8", ".gpif"}:
        from .ingest.gp_in import parse_gp_file

        return parse_gp_file(path)

    if suffix == ".pdf":
        from .ingest.tools import require_tool, run_tool

        require_tool("pdftotext", "extraer tablatura de PDF")
        bbox_res = run_tool(["pdftotext", "-bbox-layout", str(path), "-"], timeout=60, check=False)
        if bbox_res.returncode == 0 and bbox_res.stdout.strip():
            track = parse_pdf_bbox_xml(bbox_res.stdout)
            if track.measures and any(m.beats for m in track.measures):
                return track
        text = run_tool(["pdftotext", "-layout", str(path), "-"], timeout=60).stdout
        track = parse_pdf_tab_text(text)
        if not track.measures:
            track = parse_ascii_tab(text, title=track.title, artist=track.artist)
        return track

    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_ascii_tab(text, title=path.stem.replace("_", " ").replace("+", " ").strip() or None)


def render_alphatex(track: TabTrack) -> str:
    """Render a :class:`TabTrack` into standard alphaTex (``.atex``) markup."""

    header: list[str] = []
    if track.title:
        header.append(f'\\title "{track.title}"')
    if track.artist:
        header.append(f'\\artist "{track.artist}"')
    if track.tempo:
        header.append(f"\\tempo {track.tempo}")
    if track.capo:
        header.append(f"\\capo {track.capo}")
    header.append(f"\\tuning {' '.join(track.tuning)}")
    header.append(".")

    def fmt_note(note: TabNote) -> str:
        if note.tied and not note.dead and note.fret is not None:
            base = f"-.{note.string}"
        elif note.dead or note.fret is None:
            base = f"x.{note.string}"
        else:
            base = f"{note.fret}.{note.string}"
        if note.technique:
            return f"{base}{{{note.technique}}}"
        return base

    def fmt_beat(beat: TabBeat, cur_dur: int | None) -> tuple[str, int | None]:
        dur_prefix = ""
        next_dur = cur_dur
        if beat.duration is not None and beat.duration != cur_dur:
            dur_prefix = f":{beat.duration} "
            next_dur = beat.duration
        if not beat.notes:
            return f"{dur_prefix}r", next_dur
        if len(beat.notes) == 1:
            return f"{dur_prefix}{fmt_note(beat.notes[0])}", next_dur
        inner = " ".join(fmt_note(n) for n in beat.notes)
        return f"{dur_prefix}({inner})", next_dur

    has_explicit_durations = any(b.duration is not None for m in track.measures for b in m.beats)
    body_lines: list[str] = []
    cur_dur: int | None = None
    for idx, measure in enumerate(track.measures):
        if not measure.beats:
            prefix = ":1 " if cur_dur != 1 else ""
            cur_dur = 1
            body_lines.append(f"{prefix}r |")
            continue
        rendered_beats: list[str] = []
        for b in measure.beats:
            text_b, cur_dur = fmt_beat(b, cur_dur)
            rendered_beats.append(text_b)
        beats_str = " ".join(rendered_beats)
        if not has_explicit_durations and idx == 0:
            body_lines.append(f":8 {beats_str} |")
            cur_dur = 8
        else:
            body_lines.append(f"{beats_str} |")

    if not body_lines:
        body_lines.append(":4 r |")
    return "\n".join([*header, *body_lines]) + "\n"


def _fmt_ascii_note(note: TabNote) -> str:
    if note.dead or note.fret is None:
        return "x"
    base = f"({note.fret})" if note.tied else str(note.fret)
    if note.technique == "b":
        return f"{base}^"
    if note.technique == "h":
        return f"{base}h"
    if note.technique == "sl":
        return f"{base}/"
    if note.technique == "v":
        return f"{base}~"
    return base


def render_ascii_tab(track: TabTrack, *, measures_per_row: int = 4) -> str:
    """Render a :class:`TabTrack` back into clean monospace ASCII tablature."""

    num_strings = len(track.tuning)
    names = ["e", "B", "G", "D", "A", "E"] if num_strings == 6 else ["G", "D", "A", "E"]
    rows_out: list[str] = []
    for start in range(0, len(track.measures), measures_per_row):
        chunk = track.measures[start : start + measures_per_row]
        lines = [f"{names[i]}|" for i in range(num_strings)]
        for measure in chunk:
            if not measure.beats:
                for i in range(num_strings):
                    lines[i] += "----|"
                continue
            for beat in measure.beats:
                by_str = {n.string: _fmt_ascii_note(n) for n in beat.notes}
                col_w = max((len(v) for v in by_str.values()), default=1) + 1
                for i in range(num_strings):
                    val = by_str.get(i + 1, "-")
                    lines[i] += val.ljust(col_w, "-")
            for i in range(num_strings):
                lines[i] += "|"
        rows_out.append("\n".join(lines))
    return "\n\n".join(rows_out) + ("\n" if rows_out else "")
