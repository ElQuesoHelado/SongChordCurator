"""Web page and Google Docs ingestion adapter.

- Google Docs URLs are exported directly as ``.docx`` (preserving the real
  font family in ``word/styles.xml``) with automatic fallback to plain text.
- Generic web pages check ``robots.txt`` first, save the raw response verbatim
  into ``sources/`` and extract ``<pre>`` chord sheets or clean body text using
  Python's stdlib ``html.parser``.
"""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from html.parser import HTMLParser
from pathlib import Path

from .chordpro_in import extract_chordpro
from .chords_text import extract_text_sheet
from .contract import ExtractionResult, IngestError, IngestIssue, slugify
from .docx_in import ingest_docx_file

_USER_AGENT = "Songcurator/0.1 (local personal music library; +https://campfire-songbook.com)"
_GOOGLE_DOC_RE = re.compile(r"https?://docs\.google\.com/document/d/([A-Za-z0-9_-]+)")
_HTTP_TIMEOUT = 30


def is_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def google_doc_id(url: str) -> str | None:
    match = _GOOGLE_DOC_RE.match(url.strip())
    return match.group(1) if match else None


def _check_robots(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(robots_url)
    try:
        req = urllib.request.Request(robots_url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        rp.parse(raw.splitlines())
    except Exception:
        # If robots.txt does not exist or is unreachable, allow fetch.
        return
    if not rp.can_fetch(_USER_AGENT, url):
        raise IngestError(
            f"robots.txt de '{parsed.netloc}' prohíbe lectura automatizada de esta URL. "
            "Guardá el contenido manualmente y pasalo como archivo local."
        )


def _fetch_bytes(url: str) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
            content_type = resp.headers.get("Content-Type", "")
            return resp.read(), content_type
    except urllib.error.HTTPError as exc:
        raise IngestError(f"error HTTP {exc.code} al descargar '{url}': {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise IngestError(f"no se pudo acceder a '{url}': {exc.reason}") from exc


class _HtmlSheetExtractor(HTMLParser):
    """Extract <title>, <pre> blocks and visible text from HTML without extra deps."""

    def __init__(self) -> None:
        super().__init__()
        self.title_parts: list[str] = []
        self.pre_blocks: list[str] = []
        self.body_parts: list[str] = []
        self._in_title = False
        self._in_pre = False
        self._skip_depth = 0
        self._current_pre: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        elif lower == "title":
            self._in_title = True
        elif lower == "pre":
            self._in_pre = True
            self._current_pre = []
        elif lower in {"br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4"}:
            if self._in_pre:
                self._current_pre.append("\n")
            elif self._skip_depth == 0:
                self.body_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript", "svg"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif lower == "title":
            self._in_title = False
        elif lower == "pre":
            self._in_pre = False
            block = "".join(self._current_pre)
            if block.strip():
                self.pre_blocks.append(block)
            self._current_pre = []
        elif lower in {"p", "div", "li", "tr", "h1", "h2", "h3", "h4"} and self._skip_depth == 0:
            self.body_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        elif self._in_pre:
            self._current_pre.append(data)
        else:
            self.body_parts.append(data)


def extract_html_sheet(
    raw_html: str,
    *,
    layout: str | None = None,
    where: str = "",
) -> ExtractionResult:
    parser = _HtmlSheetExtractor()
    parser.feed(raw_html)
    title = html.unescape(" ".join("".join(parser.title_parts).split())).strip() or None

    # Prefer the largest <pre> block that yields chords (standard on chord sites).
    best_result: ExtractionResult | None = None
    best_score = -1
    for block in parser.pre_blocks:
        candidate = extract_text_sheet(
            block,
            is_markdown=False,
            layout=layout,
            where=where,
            fallback_title=title,
        )
        score = sum(len(line.chords) for line in candidate.document.lines) * 10 + len(candidate.document.lines)
        if score > best_score:
            best_score = score
            best_result = candidate

    if best_result is not None and (best_result.document.has_chords or best_result.document.has_lyrics):
        return ExtractionResult(
            adapter="web-html",
            document=best_result.document,
            issues=best_result.issues,
            layout=best_result.layout,
            title=best_result.title or title,
            notes=best_result.notes,
            extracted_text=best_result.extracted_text,
        )

    body_text = html.unescape("".join(parser.body_parts))
    result = extract_text_sheet(
        body_text,
        is_markdown=False,
        layout=layout,
        where=where,
        fallback_title=title,
    )
    issues = list(result.issues)
    if not result.document.has_chords and not result.document.has_lyrics:
        issues.append(
            IngestIssue(
                "warning",
                "web-empty-or-js",
                "la página HTML no entregó cifra ni letra legible (puede requerir JavaScript o inicio de sesión).",
                where,
            )
        )
    return ExtractionResult(
        adapter="web-html",
        document=result.document,
        issues=tuple(issues),
        layout=result.layout,
        title=result.title or title,
        notes=result.notes,
        extracted_text=body_text,
    )


def download_and_ingest_url(
    url: str,
    sources_dir: Path,
    *,
    source_id: str | None = None,
    layout: str | None = None,
) -> tuple[Path, str, ExtractionResult]:
    """Download a Google Doc or web URL verbatim into ``sources_dir`` and extract it.

    Returns ``(saved_path, source_kind, extraction_result)``.
    """

    sources_dir.mkdir(parents=True, exist_ok=True)
    doc_id = google_doc_id(url)
    if doc_id is not None:
        base_id = source_id or f"gdoc-{doc_id[:12].lower()}"
        docx_url = f"https://docs.google.com/document/d/{doc_id}/export?format=docx"
        try:
            data, _ = _fetch_bytes(docx_url)
            target = sources_dir / f"{base_id}.docx"
            target.write_bytes(data)
            result = ingest_docx_file(target, layout=layout)
            return target, "docx", result
        except IngestError:
            txt_url = f"https://docs.google.com/document/d/{doc_id}/export?format=txt"
            data, _ = _fetch_bytes(txt_url)
            target = sources_dir / f"{base_id}.txt"
            target.write_bytes(data)
            text = data.decode("utf-8", errors="replace")
            result = extract_text_sheet(text, layout=layout or "Arial", where=target.name)
            return target, "text", result

    _check_robots(url)
    data, content_type = _fetch_bytes(url)
    parsed = urllib.parse.urlparse(url)
    path_slug = slugify(Path(parsed.path).stem or parsed.netloc, fallback="web")
    base_id = source_id or path_slug
    ct_lower = content_type.lower()
    url_suffix = Path(parsed.path).suffix.lower()

    if url_suffix in {".cho", ".chopro", ".crd", ".chordpro"}:
        target = sources_dir / f"{base_id}{url_suffix}"
        target.write_bytes(data)
        text = data.decode("utf-8", errors="replace")
        return target, "chordpro", extract_chordpro(text, where=target.name)

    if "text/plain" in ct_lower or url_suffix in {".txt", ".md"}:
        ext = url_suffix if url_suffix in {".txt", ".md"} else ".txt"
        target = sources_dir / f"{base_id}{ext}"
        target.write_bytes(data)
        text = data.decode("utf-8", errors="replace")
        return target, ("markdown" if ext == ".md" else "text"), extract_text_sheet(
            text, is_markdown=(ext == ".md"), layout=layout, where=target.name
        )

    target = sources_dir / f"{base_id}.html"
    target.write_bytes(data)
    raw_html = data.decode("utf-8", errors="replace")
    return target, "web", extract_html_sheet(raw_html, layout=layout, where=target.name)
