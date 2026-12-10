"""Iterative rewriter: score -> tell an LLM what to fix -> rescore -> repeat.

When a genre is given, the rewriter
  * pulls the most topic-relevant human-written passages from your corpus
    and shows them to the model as style references,
  * scores against that genre's human style profile instead of generic thresholds,
  * bans every phrase in the Claude / ChatGPT / Gemini fingerprints,
  * checks that nothing was copied verbatim from the references.

Uses plain HTTP (urllib), so no SDK is needed. Providers: Anthropic, OpenAI,
Gemini (via Google's OpenAI-compatible endpoint), or any OpenAI-compatible
local server (Ollama, LM Studio, llama.cpp) via OPENAI_BASE_URL.
"""

from __future__ import annotations

import json
import os
import urllib.request

from . import corpus, fingerprint
from .score import score_text, weaknesses

SYSTEM = (
    "You are an editor. Rewrite the user's text so it reads like natural human prose "
    "in the requested genre. Keep every fact, claim and the overall meaning. Do not add "
    "new information, headings, or commentary. Return only the rewritten text."
)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


def _post(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def call_llm(prompt: str, provider: str, model: str | None, temperature: float,
             system: str = SYSTEM) -> str:
    if provider == "anthropic":
        data = _post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": os.environ["ANTHROPIC_API_KEY"],
             "anthropic-version": "2023-06-01",
             "content-type": "application/json"},
            {"model": model or "claude-sonnet-5-5", "max_tokens": 4096,
             "temperature": min(temperature, 1.0), "system": system,
             "messages": [{"role": "user", "content": prompt}]},
        )
        return "".join(b.get("text", "") for b in data["content"]).strip()

    if provider == "gemini":
        base, key, default = GEMINI_BASE, os.environ["GEMINI_API_KEY"], "gemini-2.5-flash"
    else:  # openai or OpenAI-compatible local server
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        key, default = os.environ.get("OPENAI_API_KEY"), "gpt-4o-mini"
    headers = {"content-type": "application/json"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    data = _post(
        f"{base}/chat/completions", headers,
        {"model": model or default, "temperature": temperature,
         "messages": [{"role": "system", "content": system},
                      {"role": "user", "content": prompt}]},
    )
    return data["choices"][0]["message"]["content"].strip()


def build_prompt(text: str, issues: list[str], style: str | None,
                 genre: str | None, references: list[str]) -> str:
    parts = []
    if genre:
        parts.append(f"Target genre: {genre}.")
    if references:
        parts.append(
            "Below are passages written by humans in this genre. Study their sentence "
            "rhythm, vocabulary level, how they open and close paragraphs, hedging, and "
            "punctuation. Imitate the STYLE only. Do not copy any of their wording or content.")
        for i, r in enumerate(references, 1):
            parts.append(f"<reference {i}>\n{r}\n</reference {i}>")
    if style:
        parts.append(f"Additional style notes: {style}")
    parts.append("Specific problems in the current draft to fix:")
    parts += [f"- {i}" for i in issues] or ["- Make it read more naturally."]
    parts.append("Never use these words or phrases, which are typical of AI models: "
                 + ", ".join(sorted({p for m in fingerprint.all_models()
                                     for p in fingerprint.load(m)})[:120]) + ".")
    parts.append("\n<draft>\n" + text + "\n</draft>")
    return "\n\n".join(parts)


def rewrite_loop(text: str, provider: str = "anthropic", model: str | None = None,
                 target: float = 35, max_rounds: int = 4, style: str | None = None,
                 genre: str | None = None, n_refs: int = 3, use_ppl: bool = True,
                 on_round=None, log=lambda *_: None) -> dict:
    prof = corpus.profile(genre) if genre else None
    refs = corpus.pick_references(genre, text, n_refs) if genre else []
    if genre and not refs:
        log(f"no '{genre}' samples cached; run `detector-lab corpus fetch --genre {genre} "
            f"--topic ...` first. Continuing without references.")
    elif genre:
        log(f"using {len(refs)} human '{genre}' reference passages"
            + (f"; profile from {prof['n_passages']} passages" if prof else ""))

    history = []
    current = text
    report = score_text(current, use_ppl, profile=prof)
    best_text, best = current, report
    history.append({"round": 0, "ai_score": report["ai_score"]})
    if on_round:
        on_round(0, report)

    for rnd in range(1, max_rounds + 1):
        if report["ai_score"] <= target:
            break
        issues = weaknesses(report)
        prompt = build_prompt(current, issues, style, genre, refs)
        current = call_llm(prompt, provider, model, min(0.7 + 0.1 * rnd, 1.0))

        copied = [g for r in refs for g in corpus.shared_ngrams(current, r)]
        report = score_text(current, use_ppl, profile=prof)
        if copied:  # never keep a draft that lifted wording from a reference
            log(f"round {rnd}: copied wording from a reference passage; discarding")
            history.append({"round": rnd, "ai_score": None, "discarded": "copied reference"})
            current, report = best_text, best
            continue
        history.append({"round": rnd, "ai_score": report["ai_score"]})
        if on_round:
            on_round(rnd, report)
        if report["ai_score"] < best["ai_score"]:
            best_text, best = current, report

    return {"text": best_text, "report": best, "history": history, "references": refs}
