"""Collect human-written reference text by genre.

Everything is fetched with a date cutoff before ChatGPT's public launch
(30 Nov 2022), so the samples are almost certainly human-written.

Sources (all free, no API key):
  academic      arXiv abstracts
  professional  Federal Register abstracts + Wikipedia
  encyclopedic  Wikipedia (article revisions as of the cutoff date)
  literary      Project Gutenberg (public-domain books, via gutendex)
  custom        your own folder of .txt files (--from-folder)

Samples are cached in ~/.cache/detector-lab/corpus/<genre>/.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import statistics
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .metrics import analyze, words

CUTOFF = "2022-10-31"
CACHE = Path.home() / ".cache" / "detector-lab" / "corpus"
UA = {"User-Agent": "detector-lab/0.2 (https://github.com/; hobby research tool)"}

GENRES = {
    "academic": ["arxiv"],
    "professional": ["federal_register", "wikipedia"],
    "encyclopedic": ["wikipedia"],
    "literary": ["gutenberg"],
}


# ---------------------------------------------------------------- fetching

def _get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"\[\d+\]|\[citation needed\]", "", text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def fetch_arxiv(topic: str, n: int) -> list[str]:
    q = f'all:"{topic}" AND submittedDate:[199001010000 TO {CUTOFF.replace("-", "")}2359]'
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": q, "max_results": n, "sortBy": "relevance"})
    root = ET.fromstring(_get(url, 60))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    return [re.sub(r"\s+", " ", e.findtext("a:summary", "", ns)).strip()
            for e in root.findall("a:entry", ns)]


def fetch_federal_register(topic: str, n: int) -> list[str]:
    params = [("conditions[term]", topic),
              ("conditions[publication_date][lte]", CUTOFF),
              ("per_page", str(min(n, 100))), ("order", "relevance"),
              ("fields[]", "abstract")]
    url = "https://www.federalregister.gov/api/v1/documents.json?" + urllib.parse.urlencode(params)
    data = json.loads(_get(url))
    return [d["abstract"] for d in data.get("results", []) if d.get("abstract")]


def fetch_wikipedia(topic: str, n: int) -> list[str]:
    api = "https://en.wikipedia.org/w/api.php?"
    search = json.loads(_get(api + urllib.parse.urlencode(
        {"action": "query", "list": "search", "srsearch": topic,
         "srlimit": n, "format": "json"})))
    out = []
    for hit in search["query"]["search"]:
        # the revision that was live at the cutoff date
        revs = json.loads(_get(api + urllib.parse.urlencode(
            {"action": "query", "prop": "revisions", "titles": hit["title"],
             "rvlimit": 1, "rvstart": CUTOFF + "T00:00:00Z", "rvdir": "older",
             "rvprop": "ids", "format": "json", "formatversion": 2})))
        page = revs["query"]["pages"][0]
        if "revisions" not in page:
            continue
        parsed = json.loads(_get(api + urllib.parse.urlencode(
            {"action": "parse", "oldid": page["revisions"][0]["revid"],
             "prop": "text", "format": "json", "formatversion": 2})))
        paras = re.findall(r"<p>(.*?)</p>", parsed["parse"]["text"], re.S)
        body = "\n\n".join(p for p in (_clean(x) for x in paras) if len(p.split()) > 25)
        if body:
            out.append(body)
    return out


def fetch_gutenberg(topic: str, n: int) -> list[str]:
    data = json.loads(_get("https://gutendex.com/books?" + urllib.parse.urlencode(
        {"search": topic, "languages": "en"})))
    out = []
    for book in data.get("results", [])[:n]:
        url = next((u for k, u in book["formats"].items()
                    if k.startswith("text/plain")), None)
        if not url:
            continue
        txt = _get(url, 60).decode("utf-8", "ignore")
        m = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", txt, re.S)
        txt = (m.group(1) if m else txt)
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", txt)]
        paras = [p for p in paras if len(p.split()) > 40]
        mid = len(paras) // 3   # skip front matter
        out.append("\n\n".join(paras[mid:mid + 12]))
    return out


FETCHERS = {"arxiv": fetch_arxiv, "federal_register": fetch_federal_register,
            "wikipedia": fetch_wikipedia, "gutenberg": fetch_gutenberg}


# ---------------------------------------------------------------- cache

def genre_dir(genre: str) -> Path:
    return CACHE / genre


def save(genre: str, texts: list[str], source: str) -> int:
    d = genre_dir(genre)
    d.mkdir(parents=True, exist_ok=True)
    added = 0
    for t in texts:
        if len(words(t)) < 60:
            continue
        h = hashlib.sha1(t.encode()).hexdigest()[:12]
        p = d / f"{source}_{h}.txt"
        if not p.exists():
            p.write_text(t, encoding="utf-8")
            added += 1
    return added


def fetch(genre: str, topic: str, n: int = 15, log=print) -> int:
    if genre not in GENRES:
        raise ValueError(f"unknown genre {genre!r}; choose from {list(GENRES)} or use --from-folder")
    total = 0
    for src in GENRES[genre]:
        try:
            got = FETCHERS[src](topic, n)
            added = save(genre, got, src)
            log(f"  {src}: {len(got)} fetched, {added} new")
            total += added
        except Exception as e:  # one source failing shouldn't stop the others
            log(f"  {src}: failed ({e})")
    return total


def import_folder(genre: str, folder: str) -> int:
    texts = [p.read_text(encoding="utf-8", errors="ignore") for p in Path(folder).glob("*.txt")]
    return save(genre, texts, "local")


def load(genre: str) -> list[str]:
    d = genre_dir(genre)
    return [p.read_text(encoding="utf-8") for p in sorted(d.glob("*.txt"))] if d.exists() else []


# ---------------------------------------------------------------- using it

def _sentence_chunks(para: str, hi: int) -> list[str]:
    from .metrics import split_sentences
    out, buf = [], []
    for s in split_sentences(para):
        buf.append(s)
        if len(words(" ".join(buf))) >= hi * 0.7:
            out.append(" ".join(buf))
            buf = []
    return out


def passages(texts: list[str], lo: int = 60, hi: int = 260) -> list[str]:
    """Cut documents into passages of roughly lo..hi words on paragraph breaks."""
    out = []
    for t in texts:
        if lo <= len(words(t)) <= hi:
            out.append(t.strip())
            continue
        buf = []
        for para in (p.strip() for p in re.split(r"\n\s*\n", t)):
            if not para:
                continue
            buf.append(para)
            n = len(words(" ".join(buf)))
            if n > hi and len(buf) == 1:
                out += _sentence_chunks(para, hi)
                buf = []
            elif n > hi:
                prev = "\n\n".join(buf[:-1])
                if len(words(prev)) >= lo:
                    out.append(prev)
                buf = [para]
            elif n >= lo:
                out.append("\n\n".join(buf))
                buf = []
    return list(dict.fromkeys(p for p in out if len(words(p)) >= lo))


def pick_references(genre: str, text: str, k: int = 3) -> list[str]:
    """The k cached passages most similar in topic to `text` (word overlap)."""
    target = set(w for w in words(text) if len(w) > 3)
    cands = passages(load(genre))
    scored = sorted(cands, key=lambda p: -len(target & set(words(p))) / (len(set(words(p))) ** 0.5 + 1))
    return scored[:k]


def profile(genre: str) -> dict | None:
    """Average style statistics of the human samples for a genre.
    Used as the 'what human writing in this genre looks like' target."""
    ps = passages(load(genre))
    if len(ps) < 3:
        return None
    stats = [analyze(p) for p in ps]
    keys = ["mean_sentence_len", "burstiness", "contraction_rate",
            "punctuation_variety", "ai_tell_rate", "type_token_ratio"]
    return {"genre": genre, "n_passages": len(ps),
            **{k: round(statistics.median(getattr(s, k) for s in stats), 3) for k in keys}}


def shared_ngrams(a: str, b: str, n: int = 8) -> list[str]:
    """Runs of n identical words between two texts, to catch copying from references."""
    def grams(t):
        w = words(t)
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    return sorted(grams(a) & grams(b))
