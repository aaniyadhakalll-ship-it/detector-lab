"""Lightweight, dependency-free text statistics that AI detectors are known to lean on.

None of these is a detector on its own. Together they approximate the
"burstiness" and "predictability" signals that tools like GPTZero describe
publicly, plus some stylistic tells common in LLM output.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, asdict

# Phrases that show up far more often in LLM output than in typical human prose.
AI_TELLS = [
    "delve", "delves", "delving", "tapestry", "testament to", "in today's",
    "ever-evolving", "ever-changing", "landscape", "realm", "navigate the",
    "navigating the", "it is important to note", "it's important to note",
    "it is worth noting", "it's worth noting", "furthermore", "moreover",
    "additionally", "in conclusion", "overall,", "in summary", "crucial",
    "pivotal", "multifaceted", "nuanced", "foster", "fostering", "leverage",
    "leveraging", "underscore", "underscores", "showcase", "showcasing",
    "seamless", "seamlessly", "robust", "holistic", "vibrant", "intricate",
    "embark", "unlock", "unleash", "elevate", "plays a crucial role",
    "plays a vital role", "a myriad of", "not only", "but also",
    "whether you're", "when it comes to", "at the end of the day",
    "serves as", "stands as", "game-changer", "paradigm",
]

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_WORD = re.compile(r"[A-Za-z']+")
# real contractions only: "don't", "we're", "it's" -- not possessives like "today's"
_CONTRACTION = re.compile(
    r"(?:n't|'re|'ve|'ll|'d|'m)$|^(?:it|that|there|here|what|who|he|she|let|where|how)'s$")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    return [s for s in _SENT_SPLIT.split(text) if s]


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


@dataclass
class TextStats:
    n_words: int
    n_sentences: int
    mean_sentence_len: float
    sentence_len_stdev: float
    burstiness: float          # coefficient of variation of sentence length
    type_token_ratio: float    # vocabulary richness (moving-window, length-robust)
    ai_tell_rate: float        # AI-typical phrases per 100 words
    ai_tells_found: list[str]
    punctuation_variety: int   # distinct non-basic punctuation marks used
    contraction_rate: float    # contractions per 100 words
    paragraph_len_stdev: float

    def to_dict(self) -> dict:
        return asdict(self)


def _mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-average type-token ratio, which doesn't collapse on long texts."""
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    ratios = [
        len(set(tokens[i:i + window])) / window
        for i in range(len(tokens) - window + 1)
    ]
    return sum(ratios) / len(ratios)


def analyze(text: str) -> TextStats:
    sents = split_sentences(text)
    toks = words(text)
    lens = [len(words(s)) for s in sents] or [0]
    mean = statistics.fmean(lens)
    stdev = statistics.pstdev(lens) if len(lens) > 1 else 0.0

    lower = " " + re.sub(r"\s+", " ", text.lower()) + " "
    found = Counter()
    for phrase in AI_TELLS:
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        hits = len(re.findall(pattern, lower))
        if hits:
            found[phrase] = hits
    n = max(len(toks), 1)

    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    para_lens = [len(words(p)) for p in paras]

    return TextStats(
        n_words=len(toks),
        n_sentences=len(sents),
        mean_sentence_len=round(mean, 2),
        sentence_len_stdev=round(stdev, 2),
        burstiness=round(stdev / mean, 3) if mean else 0.0,
        type_token_ratio=round(_mattr(toks), 3),
        ai_tell_rate=round(100 * sum(found.values()) / n, 2),
        ai_tells_found=[p for p, _ in found.most_common()],
        punctuation_variety=len(set(re.findall(r"[;:()\-—–?!\"]", text))),
        contraction_rate=round(100 * sum(bool(_CONTRACTION.search(w)) for w in toks) / n, 2),
        paragraph_len_stdev=round(statistics.pstdev(para_lens), 2) if len(para_lens) > 1 else 0.0,
    )


def _squash(x: float, mid: float, scale: float) -> float:
    """Logistic map to 0..1; higher x -> closer to 1."""
    return 1 / (1 + math.exp(-(x - mid) / scale))


def heuristic_ai_score(s: TextStats, profile: dict | None = None) -> float:
    """Combine stats into a 0-100 'reads like AI' score.

    If a genre `profile` (from corpus.profile) is given, thresholds come from
    what real human writing in that genre looks like, so e.g. academic text
    isn't penalised for having no contractions.

    Weights are hand-tuned starting points. Calibrate them with
    `detector-lab calibrate` on your own labelled samples.
    """
    if s.n_words < 40:
        return 50.0  # too short to say anything
    burst_mid = 0.8 * profile["burstiness"] if profile else 0.45
    contr_mid = 0.5 * profile["contraction_rate"] if profile else 1.0
    punct_mid = max(1.0, profile["punctuation_variety"] - 1) if profile else 3
    contr_w = 0.10 if contr_mid > 0.2 else 0.0   # genre doesn't use contractions
    parts = {
        # low burstiness -> AI-like
        "burstiness": (1 - _squash(s.burstiness, burst_mid, 0.08), 0.35),
        # many AI tells -> AI-like
        "tells": (_squash(s.ai_tell_rate, 0.8, 0.3), 0.30 + 0.10 - contr_w),
        # few contractions -> AI-like (only where the genre uses them)
        "contractions": (1 - _squash(s.contraction_rate, contr_mid, 0.4), contr_w),
        # little punctuation variety -> AI-like
        "punct": (1 - _squash(s.punctuation_variety, punct_mid, 1), 0.10),
        # very even paragraph lengths -> AI-like
        "paras": (1 - _squash(s.paragraph_len_stdev, 15, 6), 0.15),
    }
    total = sum(v * w for v, w in parts.values())
    return round(100 * total, 1)
