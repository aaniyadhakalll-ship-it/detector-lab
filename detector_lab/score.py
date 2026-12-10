"""Combine the heuristic, perplexity and fingerprint signals into one report."""

from __future__ import annotations

from . import fingerprint, perplexity
from .metrics import analyze, heuristic_ai_score


def score_text(text: str, use_ppl: bool = True, model_name: str = "gpt2",
               profile: dict | None = None) -> dict:
    stats = analyze(text)
    h = heuristic_ai_score(stats, profile)
    fp = fingerprint.check(text)
    report = {"stats": stats.to_dict(), "heuristic_score": h, "fingerprint": fp,
              "profile": profile}

    # fingerprint penalty: model-specific phrases + structural habits
    worst = max((m["per_1000_words"] for m in fp["models"].values()), default=0)
    n_struct = sum(v["flag"] for v in fp["structure"].values())
    fp_score = min(100.0, worst * 6 + n_struct * 15)
    report["fingerprint_score"] = round(fp_score, 1)

    if use_ppl and perplexity.available():
        ppl = perplexity.perplexity_report(text, model_name)
        p = perplexity.ppl_ai_score(ppl)
        report["perplexity"] = ppl
        report["perplexity_score"] = p
        report["ai_score"] = round(0.4 * h + 0.4 * p + 0.2 * fp_score, 1)
    else:
        report["ai_score"] = round(0.75 * h + 0.25 * fp_score, 1)
        if use_ppl:
            report["note"] = "torch/transformers not installed; using heuristics only"
    return report


def weaknesses(report: dict) -> list[str]:
    """Plain-language list of what's making the text look AI-written.
    Fed to the rewriter so each pass targets the actual problems."""
    s, prof = report["stats"], report.get("profile")
    out = []

    burst_target = prof["burstiness"] if prof else 0.5
    if s["burstiness"] < 0.85 * burst_target:
        out.append(f"Sentence lengths are too uniform (variation {s['burstiness']}; human "
                   f"{prof['genre'] if prof else ''} writing is around {burst_target}). "
                   "Mix short sentences with long ones.")
    if prof and abs(s["mean_sentence_len"] - prof["mean_sentence_len"]) > 6:
        out.append(f"Average sentence is {s['mean_sentence_len']} words; human {prof['genre']} "
                   f"writing averages about {prof['mean_sentence_len']}.")

    fp = report.get("fingerprint", {})
    phrases = list(dict.fromkeys(s["ai_tells_found"] +
                                 [p for m in fp.get("models", {}).values() for p in m["phrases"]]))
    if phrases:
        closest = fp.get("closest")
        who = f" (closest match: {closest} habits)" if closest else ""
        out.append(f"Remove or replace these AI-typical words/phrases{who}: "
                   + ", ".join(phrases[:20]) + ".")
    for name, v in fp.get("structure", {}).items():
        if v["flag"]:
            out.append(f"Cut back on {name} ({v['per_100_sentences']} per 100 sentences).")

    contr_target = prof["contraction_rate"] if prof else 1.0
    if contr_target >= 0.5 and s["contraction_rate"] < 0.5 * contr_target:
        out.append("Register is stiff for this genre; use contractions where natural.")
    if prof and contr_target < 0.2 and s["contraction_rate"] > 1.0:
        out.append(f"Human {prof['genre']} writing rarely uses contractions; remove them.")

    if s["punctuation_variety"] < (prof["punctuation_variety"] - 1 if prof else 3):
        out.append("Punctuation is monotonous; vary it the way the reference samples do.")
    if s["paragraph_len_stdev"] < 15 and s["n_words"] > 150:
        out.append("Paragraphs are all about the same length; vary them.")
    ppl = report.get("perplexity")
    if ppl and ppl["perplexity"] < 35:
        out.append("Word choice is very predictable; prefer specific, concrete, less generic wording.")
    return out
