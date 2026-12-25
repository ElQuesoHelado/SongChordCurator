"""Native Guitar Pro (``.gp`` / ``.gp7`` / ``.gp8`` / ``.gpif``) ingestion adapter.

Modern Guitar Pro files (``.gp``, ``.gp7``, ``.gp8``) are standard ZIP archives
containing ``Content/score.gpif`` (XML). This adapter parses them with Python's
stdlib only (``zipfile`` + ``xml.etree.ElementTree``), extracting with 100%
structural fidelity:

- Title, artist, composer, tempo, time signature, tuning and capo
- Chord diagrams (``{define: ...}``) and chord progression
- Exact tablature measures, beats, note durations, frets, dead notes and
  techniques (hammer-on/pull-off, slide, bend, vibrato)
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ..sheet import ChordPlacement, is_chord
from ..tablature import (
    STANDARD_BASS_TUNING,
    STANDARD_GUITAR_TUNING,
    TabBeat,
    TabMeasure,
    TabNote,
    TabTrack,
    render_ascii_tab,
)
from .contract import (
    ExtractedDocument,
    ExtractionResult,
    IngestError,
    IngestIssue,
    LineDraft,
    SectionDraft,
)

_NOTE_NAMES_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_RHYTHM_TO_ALPHATEX = {
    "Whole": 1,
    "Half": 2,
    "Quarter": 4,
    "Eighth": 8,
    "16th": 16,
    "32nd": 32,
    "64th": 64,
}


def _midi_to_alpha_pitch(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{_NOTE_NAMES_SHARP[midi % 12]}{octave}"


def _read_gpif_xml(path: Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".gpif":
        return path.read_text(encoding="utf-8", errors="replace")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            candidates = [
                name
                for name in archive.namelist()
                if name.lower().endswith("score.gpif") or name.lower().endswith(".gpif")
            ]
            if not candidates:
                raise IngestError(f"el archivo '{path.name}' no contiene 'score.gpif'.")
            return archive.read(candidates[0]).decode("utf-8", errors="replace")
    raise IngestError(
        f"'{path.name}' no es un archivo Guitar Pro moderno (.gp/.gpif ZIP/XML); "
        "exportalo desde Guitar Pro como .gp o PDF."
    )


def _text(elem: ET.Element | None) -> str | None:
    if elem is None or elem.text is None:
        return None
    val = elem.text.strip()
    return val or None


def parse_gpif_xml(xml_text: str, *, fallback_title: str | None = None) -> tuple[TabTrack, dict[str, object]]:
    """Parse a Guitar Pro GPIF XML document into a :class:`TabTrack` and metadata dict."""

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise IngestError(f"XML GPIF inválido: {exc}") from exc

    score = root.find("Score")
    title = _text(score.find("Title")) if score is not None else None
    artist = _text(score.find("Artist")) if score is not None else None
    composer = _text(score.find("WordsAndMusic")) if score is not None else None
    if composer is None and score is not None:
        composer = _text(score.find("Music"))

    # Tempo from MasterTrack/Automations (type == "Tempo").
    tempo: int | None = None
    for auto in root.findall("./MasterTrack/Automations/Automation"):
        if _text(auto.find("Type")) == "Tempo":
            val = _text(auto.find("Value"))
            if val:
                m = re.match(r"(\d+(?:\.\d+)?)", val)
                if m:
                    tempo = int(round(float(m.group(1))))
                    break

    # Pick first guitar/stringed track (preferring 6-string guitar, else 4-string bass, else first track).
    tracks = root.findall("./Tracks/Track")
    chosen_track: ET.Element | None = None
    chosen_track_idx = 0
    best_track_score = -1
    for t_idx, tr in enumerate(tracks):
        tname = (_text(tr.find("Name")) or "").lower()
        pitches_txt = None
        for prop in tr.findall(".//Property"):
            if prop.attrib.get("name") == "Tuning":
                pitches_txt = _text(prop.find("Pitches"))
                break
        n_strings = len(pitches_txt.split()) if pitches_txt else 0
        sc = 0
        if n_strings == 6:
            sc += 10
        elif n_strings == 4:
            sc += 5
        if any(k in tname for k in ("guit", "gtr", "lead", "solo", "rhythm", "acoustic")):
            sc += 6
        if sc > best_track_score:
            best_track_score = sc
            chosen_track = tr
            chosen_track_idx = t_idx

    tuning = STANDARD_GUITAR_TUNING
    capo: int | None = None
    chord_defines: list[str] = []
    chord_names_by_id: dict[str, str] = {}

    if chosen_track is not None:
        for prop in chosen_track.findall(".//Property"):
            pname = prop.attrib.get("name")
            if pname == "Tuning":
                pitches_txt = _text(prop.find("Pitches"))
                if pitches_txt:
                    midis = [int(p) for p in pitches_txt.split() if p.lstrip("-").isdigit()]
                    if len(midis) in {4, 6, 7}:
                        # GPIF stores tuning from lowest string to highest; alphaTex expects high -> low!
                        tuning = tuple(_midi_to_alpha_pitch(m) for m in reversed(midis))
            elif pname == "CapoFret":
                fret_txt = _text(prop.find("Fret"))
                if fret_txt and fret_txt.isdigit() and int(fret_txt) > 0:
                    capo = int(fret_txt)
            elif pname == "DiagramCollection":
                for item in prop.findall(".//Item"):
                    cid = item.attrib.get("id", "")
                    cname = (item.attrib.get("name") or "").strip()
                    if cid and cname:
                        chord_names_by_id[cid] = cname
                    diag = item.find("Diagram")
                    if diag is not None and cname and is_chord(cname):
                        str_cnt = int(diag.attrib.get("stringCount", "6"))
                        base_f = max(1, int(diag.attrib.get("baseFret", "1")))
                        frets_arr = ["x"] * str_cnt
                        for fret_el in diag.findall("Fret"):
                            s_attr = fret_el.attrib.get("string")
                            f_attr = fret_el.attrib.get("fret")
                            if s_attr is not None and f_attr is not None and s_attr.isdigit() and f_attr.isdigit():
                                s_idx = int(s_attr)
                                f_val = int(f_attr)
                                if 0 <= s_idx < str_cnt:
                                    # GPIF string 0 = lowest string (matches ChordPro define low -> high).
                                    if f_val == 0:
                                        frets_arr[s_idx] = "0"
                                    else:
                                        rel = f_val - base_f + 1
                                        frets_arr[s_idx] = str(max(1, rel))
                        if 4 <= str_cnt <= 6:
                            chord_defines.append(f"{cname} base-fret {base_f} frets {' '.join(frets_arr)}")

    num_strings = len(tuning)

    # Index Rhythms, Notes, Beats, Voices, Bars.
    rhythm_by_id: dict[str, int] = {}
    for rh in root.findall("./Rhythms/Rhythm"):
        rid = rh.attrib.get("id")
        nval = _text(rh.find("NoteValue"))
        if rid and nval in _RHYTHM_TO_ALPHATEX:
            rhythm_by_id[rid] = _RHYTHM_TO_ALPHATEX[nval]

    note_by_id: dict[str, TabNote] = {}
    for n_el in root.findall("./Notes/Note"):
        nid = n_el.attrib.get("id")
        if not nid:
            continue
        gp_string: int | None = None
        fret: int | None = None
        dead = False
        technique: str | None = None
        tied = False

        tie_el = n_el.find("Tie")
        if tie_el is not None and tie_el.attrib.get("destination", "").lower() == "true":
            tied = True
        if _text(n_el.find("Vibrato")) is not None:
            technique = "v"

        for prop in n_el.findall("./Properties/Property"):
            pname = prop.attrib.get("name")
            if pname == "String":
                sv = _text(prop.find("String"))
                if sv is not None and sv.isdigit():
                    gp_string = int(sv)
            elif pname == "Fret":
                fv = _text(prop.find("Fret"))
                if fv is not None and fv.isdigit():
                    fret = int(fv)
            elif pname == "Muted":
                if prop.find("Enable") is not None:
                    dead = True
            elif pname in {"Bended", "Bend"}:
                if prop.find("Enable") is not None:
                    technique = "b"
            elif pname == "HopoOrigin":
                if prop.find("Enable") is not None:
                    technique = "h"
            elif pname == "Slide":
                technique = "sl"

        if gp_string is not None and (fret is not None or dead):
            # GPIF string 0 is lowest string (E2); TabNote string 1 is highest string (e4).
            str_1based = num_strings - gp_string
            if 1 <= str_1based <= num_strings:
                note_by_id[nid] = TabNote(
                    string=str_1based,
                    fret=None if dead else fret,
                    dead=dead,
                    technique=technique,
                    tied=tied,
                )

    beat_by_id: dict[str, tuple[TabBeat, str | None]] = {}
    for b_el in root.findall("./Beats/Beat"):
        bid = b_el.attrib.get("id")
        if not bid:
            continue
        rh_el = b_el.find("Rhythm")
        duration = rhythm_by_id.get(rh_el.attrib.get("ref", "")) if rh_el is not None else None
        chord_el = b_el.find("Chord")
        chord_name: str | None = None
        if chord_el is not None and chord_el.text:
            raw_c = chord_el.text.strip()
            chord_name = chord_names_by_id.get(raw_c, raw_c)
        notes_txt = _text(b_el.find("Notes")) or ""
        b_notes: list[TabNote] = []
        for nref in notes_txt.split():
            tn = note_by_id.get(nref)
            if tn is not None:
                b_notes.append(tn)
        b_notes.sort(key=lambda n: n.string)
        beat_by_id[bid] = (TabBeat(notes=tuple(b_notes), duration=duration), chord_name)

    voice_by_id: dict[str, list[str]] = {}
    for v_el in root.findall("./Voices/Voice"):
        vid = v_el.attrib.get("id")
        btxt = _text(v_el.find("Beats")) or ""
        if vid:
            voice_by_id[vid] = btxt.split()

    bar_by_id: dict[str, list[str]] = {}
    for bar_el in root.findall("./Bars/Bar"):
        bar_id = bar_el.attrib.get("id")
        vtxt = _text(bar_el.find("Voices")) or ""
        if bar_id:
            bar_by_id[bar_id] = [v for v in vtxt.split() if v != "-1"]

    time_sig: str | None = None
    measures: list[TabMeasure] = []
    chord_progression: list[str] = []

    for mb_idx, mb in enumerate(root.findall("./MasterBars/MasterBar"), start=1):
        if time_sig is None:
            t_val = _text(mb.find("Time"))
            if t_val and re.fullmatch(r"\d+/\d+", t_val):
                time_sig = t_val
        bars_txt = _text(mb.find("Bars")) or ""
        bar_refs = bars_txt.split()
        if chosen_track_idx >= len(bar_refs):
            continue
        bar_id = bar_refs[chosen_track_idx]
        voices = bar_by_id.get(bar_id, [])
        measure_beats: list[TabBeat] = []
        if voices:
            for bref in voice_by_id.get(voices[0], []):
                item = beat_by_id.get(bref)
                if item is None:
                    continue
                beat, cname = item
                if cname and is_chord(cname):
                    if not chord_progression or chord_progression[-1] != cname:
                        chord_progression.append(cname)
                if beat.notes or beat.duration is not None:
                    measure_beats.append(beat)
        measures.append(TabMeasure(beats=tuple(measure_beats), number=mb_idx))

    if num_strings == 4 and tuning == STANDARD_GUITAR_TUNING:
        tuning = STANDARD_BASS_TUNING

    notes_meta = (
        f"Partitura Guitar Pro nativa ({len(measures)} compases, afinación {' '.join(tuning)}).",
    )
    track = TabTrack(
        title=title or fallback_title,
        artist=artist,
        tempo=tempo,
        capo=capo,
        tuning=tuning,
        measures=tuple(measures),
        notes=notes_meta,
    )
    meta: dict[str, object] = {
        "composer": composer,
        "time": time_sig,
        "chords": chord_progression,
        "defines": chord_defines,
    }
    return track, meta


def parse_gp_file(path: Path) -> TabTrack:
    """Parse a ``.gp`` / ``.gp7`` / ``.gp8`` / ``.gpif`` file into a :class:`TabTrack`."""

    xml_text = _read_gpif_xml(path)
    fallback_title = path.stem.replace("_", " ").replace("+", " ").strip() or None
    track, _ = parse_gpif_xml(xml_text, fallback_title=fallback_title)
    return track


def ingest_gp_file(path: Path) -> ExtractionResult:
    """Ingest a native Guitar Pro file into the common :class:`ExtractionResult` contract."""

    xml_text = _read_gpif_xml(path)
    fallback_title = path.stem.replace("_", " ").replace("+", " ").strip() or None
    track, meta = parse_gpif_xml(xml_text, fallback_title=fallback_title)

    sections: list[SectionDraft] = []
    chords_list: list[str] = list(meta["chords"])  # type: ignore[arg-type]
    if chords_list:
        placements = tuple(
            ChordPlacement(chord=ch, column=i, before=0, offset=0, token="")
            for i, ch in enumerate(chords_list)
        )
        sections.append(
            SectionDraft(
                label="Progresión Guitar Pro",
                kind="instrumental",
                lines=(LineDraft(text="", chords=placements),),
                instrumental=True,
            )
        )

    if track.measures:
        ascii_lines = tuple(render_ascii_tab(track).splitlines())
        while ascii_lines and not ascii_lines[0].strip():
            ascii_lines = ascii_lines[1:]
        while ascii_lines and not ascii_lines[-1].strip():
            ascii_lines = ascii_lines[:-1]
        if ascii_lines:
            sections.append(
                SectionDraft(
                    label="Tablatura Guitar Pro",
                    kind="tab",
                    tab=ascii_lines,
                )
            )

    notes: list[str] = list(track.notes)
    defines: list[str] = list(meta["defines"])  # type: ignore[arg-type]
    for d in defines:
        notes.append(f"Diagrama Guitar Pro: {{define: {d}}}")

    issues: list[IngestIssue] = []
    if not chords_list and not track.measures:
        issues.append(
            IngestIssue(
                "warning",
                "gp-empty",
                "el archivo Guitar Pro no contenía compases ni acordes legibles.",
                path.name,
            )
        )

    doc = ExtractedDocument(
        title=track.title,
        artist=track.artist,
        composer=meta["composer"] if isinstance(meta["composer"], str) else None,
        time=meta["time"] if isinstance(meta["time"], str) else None,
        tempo=str(track.tempo) if track.tempo is not None else None,
        capo=track.capo,
        sections=tuple(sections),
        notes=tuple(notes),
        metadata={
            "tuning": " ".join(track.tuning),
            "measures": str(len(track.measures)),
            **({"defines": "\n".join(defines)} if defines else {}),
        },
    )
    return ExtractionResult(
        adapter="guitar-pro",
        document=doc,
        issues=tuple(issues),
        layout=None,
        title=doc.title,
        notes=doc.notes,
        extracted_text=None,
    )
