"""Model fingerprints: the words, phrases and habits each AI model overuses.

Two layers:
  1. BUILTIN: hand-collected tells widely reported for each model family.
     These are a starting point. Models change with every release.
  2. Learned: generate samples from a model, compare them against your
     human corpus, and keep the n-grams the model uses far more often than
     humans (log-odds ratio with an informative Dirichlet prior,
     Monroe et al. 2008). Re-run `fingerprint learn` whenever a new model ships.

Learned fingerprints are cached in ~/.cache/detector-lab/fingerprints/<model>.json
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .metrics import split_sentences, words

FP_DIR = Path.home() / ".cache" / "detector-lab" / "fingerprints"

# Phrases (matched case-insensitively on word boundaries)
BUILTIN: dict[str, list[str]] = {
    "chatgpt": [
        "delve", "delve into", "tapestry", "testament to", "in today's fast-paced",
        "ever-evolving", "it's important to note", "it is important to note",
        "in conclusion", "game-changer", "unlock the", "unleash", "embark on",
        "a rich tapestry", "navigate the complexities", "in the realm of",
        "plays a pivotal role", "plays a crucial role", "foster", "elevate",
        "seamlessly", "dive into", "let's dive", "bustling", "beacon",
        "the intricacies of", "a myriad of", "at its core", "boast",
    ],
    "claude": [
        "i'd be happy to", "certainly", "it's worth noting", "it is worth noting",
        "nuanced", "genuinely", "thoughtful", "here's the thing", "that said",
        "rather than", "importantly", "fundamentally", "meaningful",
        "this isn't about", "isn't just", "the key insight", "at its heart",
        "worth considering", "speaks to", "grapple with", "in other words",
        "the reality is", "notably", "honestly",
    ],
    "gemini": [
        "here's a breakdown", "let's break down", "in essence", "key takeaways",
        "crucially", "it's crucial to", "it is crucial to", "essentially",
        "ultimately", "here's a look at", "consider the following",
        "a comprehensive", "landscape of", "keep in mind", "in summary",
        "overall,", "aims to", "serves as a", "a wide range of",
        "provides valuable", "key aspects", "various factors",
    ],
}

# Structural habits shared across modern chat models (regex, rate per 100 sentences)
STRUCTURAL = {
    "em-dash overuse": r"—",
    "'not X, but Y' / 'isn't X, it's Y'": r"\b(?:not (?:just|only|merely) [^.,;]{1,40}, but|isn't [^.,;]{1,40}[,—–-]+ it's|it's not [^.,;]{1,40}[,—–-]+ it's)\b",
    "rule-of-three lists": r"\b\w+, \w+,? and \w+\b",
    "colon set-up ('The result: ...')": r"^\s*(?:The|Here's|The answer|The result|The catch|The upshot)[^:.]{0,30}:",
    "rhetorical question openers": r"^\s*(?:So|But|And) (?:what|why|how)\b[^?]*\?",
}
STRUCT_HUMAN_MAX = {  # per 100 sentences; rough ceilings for edited human prose
    "em-dash overuse": 12, "'not X, but Y' / 'isn't X, it's Y'": 4,
    "rule-of-three lists": 25, "colon set-up ('The result: ...')": 3,
    "rhetorical question openers": 4,
}

GEN_PROMPTS = [
    "Write a {genre} piece of about 300 words on: {topic}",
    "Explain {topic} in about 250 words, {genre} register.",
    "Write a short {genre} overview (3 paragraphs) about {topic}.",
    "Write 300 words arguing a position on {topic}, in a {genre} style.",
]


# ---------------------------------------------------------------- loading

def load(model: str) -> list[str]:
    phrases = list(BUILTIN.get(model, []))
    p = FP_DIR / f"{model}.json"
    if p.exists():
        phrases += [g for g, _ in json.loads(p.read_text())["ngrams"]]
    return list(dict.fromkeys(phrases))


def all_models() -> list[str]:
    learned = [p.stem for p in FP_DIR.glob("*.json")] if FP_DIR.exists() else []
    return list(dict.fromkeys(list(BUILTIN) + learned))


# ---------------------------------------------------------------- checking

def _hits(text: str, phrases: list[str]) -> Counter:
    lower = " " + re.sub(r"\s+", " ", text.lower()) + " "
    c = Counter()
    for ph in phrases:
        k = len(re.findall(r"(?<![a-z])" + re.escape(ph) + r"(?![a-z])", lower))
        if k:
            c[ph] = k
    return c


def structural(text: str) -> dict:
    sent_list = split_sentences(text)
    sents = max(len(sent_list), 1)
    out = {}
    for name, pat in STRUCTURAL.items():
        if pat.startswith("^"):   # sentence-initial pattern
            n = sum(bool(re.search(pat, s, re.I)) for s in sent_list)
        else:
            n = len(re.findall(pat, text, re.I))
        rate = round(100 * n / sents, 1)
        out[name] = {"per_100_sentences": rate, "flag": rate > STRUCT_HUMAN_MAX[name]}
    return out


def check(text: str) -> dict:
    """Which model's habits does this text resemble, and which phrases give it away."""
    n = max(len(words(text)), 1)
    models = {}
    for m in all_models():
        h = _hits(text, load(m))
        models[m] = {"per_1000_words": round(1000 * sum(h.values()) / n, 1),
                     "phrases": [p for p, _ in h.most_common(15)]}
    ranked = sorted(models, key=lambda m: -models[m]["per_1000_words"])
    return {"models": models, "closest": ranked[0] if models[ranked[0]]["per_1000_words"] else None,
            "structure": structural(text)}


def flagged_phrases(text: str) -> list[str]:
    seen = []
    for m in all_models():
        seen += list(_hits(text, load(m)))
    return list(dict.fromkeys(seen))


def flagged_structures(text: str) -> list[str]:
    return [k for k, v in structural(text).items() if v["flag"]]


# ---------------------------------------------------------------- learning

def _ngrams(texts: list[str], nmax: int = 3) -> Counter:
    c = Counter()
    for t in texts:
        w = words(t)
        for n in range(1, nmax + 1):
            c.update(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))
    return c


def distinctive(ai_texts: list[str], human_texts: list[str], top: int = 60,
                min_count: int = 3) -> list[tuple[str, float]]:
    """n-grams most over-represented in ai_texts vs human_texts
    (weighted log-odds, informative Dirichlet prior)."""
    a, h = _ngrams(ai_texts), _ngrams(human_texts)
    prior = a + h
    na, nh, n0 = sum(a.values()), sum(h.values()), sum(prior.values())
    scale = 500 / max(1, n0)  # prior strength
    stop = {"the", "a", "an", "of", "to", "and", "in", "is", "it", "that", "for", "on",
            "as", "with", "this", "be", "are", "by", "or", "at", "from", "its", "was"}
    res = []
    for g, ca in a.items():
        if ca < min_count or all(t in stop for t in g.split()):
            continue
        ch, a0 = h.get(g, 0), prior[g] * scale
        a_all = n0 * scale
        la = math.log((ca + a0) / (na + a_all - ca - a0))
        lh = math.log((ch + a0) / (nh + a_all - ch - a0))
        var = 1 / (ca + a0) + 1 / (ch + a0)
        res.append((g, round((la - lh) / math.sqrt(var), 2)))
    res.sort(key=lambda x: -x[1])
    # drop n-grams fully contained in a higher-ranked one
    kept = []
    for g, z in res:
        if not any(g in k for k, _ in kept):
            kept.append((g, z))
        if len(kept) >= top:
            break
    return kept


def learn(model_key: str, ai_texts: list[str], human_texts: list[str], top: int = 60) -> Path:
    grams = distinctive(ai_texts, human_texts, top)
    FP_DIR.mkdir(parents=True, exist_ok=True)
    p = FP_DIR / f"{model_key}.json"
    p.write_text(json.dumps({"model": model_key, "n_ai_samples": len(ai_texts),
                             "n_human_samples": len(human_texts), "ngrams": grams}, indent=2))
    return p


def generate_samples(provider: str, model: str | None, genre: str, topics: list[str],
                     log=print) -> list[str]:
    from .rewrite import call_llm
    out = []
    for topic in topics:
        for tmpl in GEN_PROMPTS:
            prompt = tmpl.format(genre=genre, topic=topic)
            try:
                out.append(call_llm(prompt, provider, model, 0.8,
                                    system="You are a helpful assistant."))
                log(f"  generated: {prompt[:60]}...")
            except Exception as e:
                log(f"  failed: {e}")
    return out
