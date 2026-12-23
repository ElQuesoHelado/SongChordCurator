"""Assisted web search and ranking for chord charts and guitar tablatures.

Strictly respects ``robots.txt`` and never bypasses anti-bot gates. Produces a
ranked list of candidate URLs with provenance (site, query, timestamp,
robots.txt permission, relevance score) for human approval. Never auto-ingests
or writes canonical song files.
"""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from typing import Callable

from .contract import utc_now

_USER_AGENT = "Songcurator/0.1 (local personal music library; +https://campfire-songbook.com)"
_TIMEOUT = 15

_DOMAIN_WEIGHTS: dict[str, tuple[int, str]] = {
    "lacuerda.net": (25, "cifra de guitarra en español"),
    "acordes.lacuerda.net": (28, "cifra de guitarra en español"),
    "cifraclub.com": (25, "cifras y tablaturas"),
    "cifraclub.com.br": (25, "cifras y tablaturas"),
    "acordesweb.com": (20, "cifras de acordes"),
    "songsterr.com": (24, "tablatura interactiva"),
    "tabs.ultimate-guitar.com": (22, "cifras y tablaturas"),
    "ultimate-guitar.com": (18, "cifras y tablaturas"),
    "docs.google.com": (20, "documento enlazado"),
    "github.com": (16, "repositorio ChordPro/tabs"),
}
_BOT_CHALLENGE_HINTS = (
    "captcha",
    "verify you are human",
    "unusual traffic",
    "anomaly-modal",
    "cf-turnstile",
    "recaptcha",
)


@dataclass(frozen=True)
class TabCandidate:
    title: str
    url: str
    domain: str
    snippet: str
    score: int
    reason: str
    robots_allowed: bool | None
    query: str
    retrieved_at: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SearchReport:
    query: str
    queries_built: tuple[str, ...]
    candidates: tuple[TabCandidate, ...]
    warnings: tuple[str, ...]
    retrieved_at: str


def build_search_queries(
    title: str,
    *,
    artist: str | None = None,
    kind: str = "chords",
) -> list[str]:
    """Generate focused search queries for chords, tabs or Guitar Pro scores."""

    base = f"{title} {artist}".strip() if artist else title.strip()
    kind_lower = kind.lower()
    if kind_lower in {"tab", "solo", "tablature"}:
        return [
            f'"{base}" tablatura guitarra',
            f'"{base}" guitar tab solo',
            f'"{base}" filetype:pdf tab OR guitar pro',
        ]
    if kind_lower == "chordpro":
        return [
            f'"{base}" chordpro OR filetype:cho',
            f'"{base}" acordes guitarra',
        ]
    return [
        f'"{base}" acordes guitarra',
        f'"{base}" chords lyrics',
        f'"{base}" tablatura',
    ]


class _DdgHtmlParser(HTMLParser):
    """Minimal parser for DuckDuckGo HTML search result links."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[tuple[str, str, str]] = []
        self._in_result_a = False
        self._in_snippet = False
        self._cur_href: str | None = None
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            self._in_result_a = True
            self._cur_href = attr_map.get("href")
            self._cur_title = []
            self._cur_snippet = []
        elif tag in {"a", "div", "span"} and "result__snippet" in cls:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_result_a:
            self._in_result_a = False
            if self._cur_href:
                url = _unwrap_ddg_url(self._cur_href)
                title = html.unescape(" ".join("".join(self._cur_title).split())).strip()
                if url and title:
                    self.results.append((title, url, ""))
        elif self._in_snippet and tag in {"a", "div", "span"}:
            self._in_snippet = False
            snippet = html.unescape(" ".join("".join(self._cur_snippet).split())).strip()
            if self.results and snippet:
                t, u, _ = self.results[-1]
                self.results[-1] = (t, u, snippet)

    def handle_data(self, data: str) -> None:
        if self._in_result_a:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def _unwrap_ddg_url(href: str) -> str:
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    qs = urllib.parse.parse_qs(parsed.query)
    if "uddg" in qs and qs["uddg"]:
        return qs["uddg"][0]
    return href if parsed.scheme in {"http", "https"} else ""


def _check_robots_allowed(url: str) -> bool | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(robots_url)
    try:
        req = urllib.request.Request(robots_url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        rp.parse(raw.splitlines())
        return rp.can_fetch(_USER_AGENT, url)
    except Exception:
        return None


def score_candidate(
    title: str,
    url: str,
    snippet: str,
    *,
    song_title: str,
    artist: str | None = None,
    kind: str = "chords",
) -> tuple[int, str]:
    """Score a candidate URL transparently using domain, format and keyword signals."""

    parsed = urllib.parse.urlparse(url)
    domain = parsed.netloc.lower().removeprefix("www.")
    score = 0
    reasons: list[str] = []

    for dom, (weight, label) in _DOMAIN_WEIGHTS.items():
        if domain == dom or domain.endswith("." + dom):
            score += weight
            reasons.append(label)
            break

    lower_url = url.lower()
    if lower_url.endswith((".cho", ".chopro", ".crd")):
        score += 30
        reasons.append("archivo ChordPro directo")
    elif lower_url.endswith((".gp", ".gp5", ".gpx", ".atex")):
        score += 25
        reasons.append("archivo de tablatura")
    elif lower_url.endswith(".pdf"):
        score += 15
        reasons.append("PDF")

    haystack = f"{title} {snippet} {url}".lower()
    title_tokens = [tok for tok in re.findall(r"[a-z0-9áéíóúñ]+", song_title.lower()) if len(tok) > 2]
    if title_tokens:
        hits = sum(1 for tok in title_tokens if tok in haystack)
        score += int(30 * hits / len(title_tokens))
    if artist:
        artist_tokens = [tok for tok in re.findall(r"[a-z0-9áéíóúñ]+", artist.lower()) if len(tok) > 2]
        if artist_tokens:
            hits = sum(1 for tok in artist_tokens if tok in haystack)
            score += int(15 * hits / len(artist_tokens))

    if kind in {"tab", "solo", "tablature"} and any(w in haystack for w in ("tab", "tablatura", "punteo", "solo", "gp5")):
        score += 15
        reasons.append("coincide con tablatura/solo")
    elif any(w in haystack for w in ("acorde", "chord", "cifra", "letra")):
        score += 10
        reasons.append("coincide con acordes/cifra")

    return score, ", ".join(reasons) or "coincidencia general"


def _default_fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return resp.read().decode("utf-8", errors="replace")


def search_tabs(
    song_title: str,
    *,
    artist: str | None = None,
    kind: str = "chords",
    limit: int = 10,
    check_robots: bool = True,
    fetcher: Callable[[str], str] | None = None,
) -> SearchReport:
    """Search for chord/tab candidates and return a ranked :class:`SearchReport`.

    If the search endpoint blocks automated access or shows a CAPTCHA/anti-bot
    challenge, stops immediately without attempting to bypass it and reports
    the block honestly alongside ready-to-use manual queries.
    """

    queries = build_search_queries(song_title, artist=artist, kind=kind)
    now = utc_now()
    fetch = fetcher or _default_fetch_html
    warnings: list[str] = []
    seen_urls: set[str] = set()
    candidates: list[TabCandidate] = []
    robots_cache: dict[str, bool | None] = {}

    for query in queries:
        search_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(query)}"
        try:
            body = fetch(search_url)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            warnings.append(f"No se pudo consultar el buscador para «{query}»: {exc}")
            continue

        body_lower = body.lower()
        if any(hint in body_lower for hint in _BOT_CHALLENGE_HINTS):
            warnings.append(
                f"El buscador devolvió un desafío anti-bot/CAPTCHA para «{query}»; "
                "se detuvo sin intentar evadirlo. Usá las consultas sugeridas en tu navegador."
            )
            break

        parser = _DdgHtmlParser()
        parser.feed(body)
        for title, url, snippet in parser.results:
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            domain = urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")
            if check_robots:
                if domain not in robots_cache:
                    robots_cache[domain] = _check_robots_allowed(url)
                allowed = robots_cache[domain]
            else:
                allowed = None
            score, reason = score_candidate(
                title, url, snippet, song_title=song_title, artist=artist, kind=kind
            )
            if allowed is False:
                score = max(0, score - 10)
                reason = f"{reason} (robots.txt prohíbe descarga automática; abrir manualmente)"
            candidates.append(
                TabCandidate(
                    title=title,
                    url=url,
                    domain=domain,
                    snippet=snippet,
                    score=score,
                    reason=reason,
                    robots_allowed=allowed,
                    query=query,
                    retrieved_at=now,
                )
            )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return SearchReport(
        query=f"{song_title} {artist}".strip() if artist else song_title,
        queries_built=tuple(queries),
        candidates=tuple(candidates[:limit]),
        warnings=tuple(warnings),
        retrieved_at=now,
    )


def render_search_markdown(report: SearchReport) -> str:
    lines: list[str] = [
        f"# Candidatos de búsqueda: {report.query}",
        "",
        f"Fecha UTC: `{report.retrieved_at}` · **Aprobación humana requerida** (ningún candidato se importa automáticamente).",
        "",
        "## Consultas generadas",
        "",
    ]
    for q in report.queries_built:
        lines.append(f"- `{q}`")
    lines.append("")

    if report.warnings:
        lines.append("## Avisos")
        lines.append("")
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## Candidatos rankeados")
    lines.append("")
    if not report.candidates:
        lines.append("_Sin candidatos automáticos. Abrí las consultas anteriores en el navegador y pasá el archivo o URL a `songs ingest`._")
    else:
        lines.append("| # | Puntaje | Sitio | Robots | Título / Enlace | Evidencia |")
        lines.append("|---|---:|---|---|---|---|")
        for idx, cand in enumerate(report.candidates, start=1):
            rob = "OK" if cand.robots_allowed is True else ("Bloqueado" if cand.robots_allowed is False else "—")
            title_clean = cand.title.replace("|", "\\|")
            reason_clean = cand.reason.replace("|", "\\|")
            lines.append(
                f"| {idx} | {cand.score} | `{cand.domain}` | {rob} | [{title_clean}]({cand.url}) | {reason_clean} |"
            )
    lines.append("")
    return "\n".join(lines)
