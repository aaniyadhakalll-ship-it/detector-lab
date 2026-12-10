"""Optional perplexity scoring with a small local language model (GPT-2 by default).

This is the core idea behind GPTZero-style detectors: AI text has low
perplexity (each next token is predictable) and low variance in perplexity
across sentences. Requires `pip install torch transformers`.
"""

from __future__ import annotations

import math
import statistics
from functools import lru_cache

from .metrics import split_sentences


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


@lru_cache(maxsize=2)
def _load(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return tok, model


def _ppl(text: str, tok, model) -> float:
    import torch
    enc = tok(text, return_tensors="pt", truncation=True, max_length=1024)
    if enc.input_ids.shape[1] < 2:
        return float("nan")
    with torch.no_grad():
        loss = model(**enc, labels=enc.input_ids).loss
    return math.exp(loss.item())


def perplexity_report(text: str, model_name: str = "gpt2") -> dict:
    tok, model = _load(model_name)
    overall = _ppl(text, tok, model)
    per_sent = [p for s in split_sentences(text) if len(s.split()) >= 4
                for p in [_ppl(s, tok, model)] if not math.isnan(p)]
    return {
        "model": model_name,
        "perplexity": round(overall, 2),
        "sentence_ppl_mean": round(statistics.fmean(per_sent), 2) if per_sent else None,
        "sentence_ppl_stdev": round(statistics.pstdev(per_sent), 2) if len(per_sent) > 1 else None,
        "sentence_ppl_max": round(max(per_sent), 2) if per_sent else None,
    }


def ppl_ai_score(report: dict) -> float:
    """0-100, higher = more AI-like. Thresholds are rough GPT-2 numbers;
    recalibrate if you switch models."""
    ppl = report["perplexity"]
    spread = report.get("sentence_ppl_stdev") or 0
    low_ppl = 1 / (1 + math.exp((ppl - 35) / 8))       # ppl < ~35 looks AI
    low_spread = 1 / (1 + math.exp((spread - 40) / 12))  # flat ppl looks AI
    return round(100 * (0.6 * low_ppl + 0.4 * low_spread), 1)
