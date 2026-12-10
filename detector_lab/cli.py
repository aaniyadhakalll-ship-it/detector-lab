"""Command-line interface.

  detector-lab score FILE [--genre G]
  detector-lab rewrite FILE [--genre G] [--provider anthropic|openai|gemini]
  detector-lab corpus fetch --genre G --topic T     # collect human samples
  detector-lab corpus import --genre G FOLDER       # add your own samples
  detector-lab corpus list
  detector-lab fingerprint check FILE               # which model does it sound like?
  detector-lab fingerprint learn --provider P --genre G --topics ...
  detector-lab fingerprint show MODEL
  detector-lab calibrate --human DIR --ai DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import corpus, fingerprint
from .score import score_text, weaknesses


def _read(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def _err(*a):
    print(*a, file=sys.stderr)


def _bar(score: float) -> str:
    n = int(score / 5)
    return "[" + "#" * n + "." * (20 - n) + f"] {score:5.1f}/100"


def _profile(genre):
    if not genre:
        return None
    p = corpus.profile(genre)
    if not p:
        _err(f"(no '{genre}' corpus yet; scoring with generic thresholds)")
    return p


# ---------------------------------------------------------------- score / rewrite

def cmd_score(a):
    r = score_text(_read(a.file), use_ppl=not a.no_ppl, model_name=a.ppl_model,
                   profile=_profile(a.genre))
    if a.json:
        print(json.dumps(r, indent=2))
        return
    print("AI-likeness", _bar(r["ai_score"]))
    if r["profile"]:
        print(f"  (compared against {r['profile']['n_passages']} human '{r['profile']['genre']}' passages)")
    for k, v in r["stats"].items():
        print(f"  {k:22} {v}")
    for k, v in r.get("perplexity", {}).items():
        print(f"  {k:22} {v}")
    fp = r["fingerprint"]
    if fp["closest"]:
        print(f"  {'closest model style':22} {fp['closest']}")
    if r.get("note"):
        print("  note:", r["note"])
    issues = weaknesses(r)
    if issues:
        print("\nWhat stands out:")
        for i in issues:
            print("  -", i)


def cmd_rewrite(a):
    from .rewrite import rewrite_loop

    def show(rnd, rep):
        _err(f"round {rnd}: {_bar(rep['ai_score'])}")

    out = rewrite_loop(_read(a.file), provider=a.provider, model=a.model,
                       target=a.target, max_rounds=a.rounds, style=a.style,
                       genre=a.genre, n_refs=a.refs, use_ppl=not a.no_ppl,
                       on_round=show, log=_err)
    if a.out:
        Path(a.out).write_text(out["text"], encoding="utf-8")
        _err(f"saved -> {a.out}")
    else:
        print(out["text"])


# ---------------------------------------------------------------- corpus

def cmd_corpus(a):
    if a.action == "fetch":
        _err(f"fetching human-written '{a.genre}' samples on '{a.topic}' (before {corpus.CUTOFF})")
        n = corpus.fetch(a.genre, a.topic, a.n, log=_err)
        _err(f"{n} new samples saved to {corpus.genre_dir(a.genre)}")
    elif a.action == "import":
        n = corpus.import_folder(a.genre, a.folder)
        _err(f"{n} samples imported into '{a.genre}'")
    elif a.action == "list":
        if not corpus.CACHE.exists():
            print("no corpus yet")
            return
        for d in sorted(p for p in corpus.CACHE.iterdir() if p.is_dir()):
            prof = corpus.profile(d.name)
            n = len(list(d.glob("*.txt")))
            extra = (f"  sent_len {prof['mean_sentence_len']}, burstiness {prof['burstiness']}, "
                     f"contractions {prof['contraction_rate']}/100w") if prof else ""
            print(f"{d.name:14} {n:4} docs{extra}")


# ---------------------------------------------------------------- fingerprint

def cmd_fingerprint(a):
    if a.action == "check":
        r = fingerprint.check(_read(a.file))
        print("Model-style matches (AI phrases per 1000 words):")
        for m, v in sorted(r["models"].items(), key=lambda kv: -kv[1]["per_1000_words"]):
            print(f"  {m:10} {v['per_1000_words']:5}  {', '.join(v['phrases'][:8])}")
        print("\nStructural habits (per 100 sentences):")
        for k, v in r["structure"].items():
            print(f"  {'!' if v['flag'] else ' '} {k:40} {v['per_100_sentences']}")
    elif a.action == "show":
        for p in fingerprint.load(a.model):
            print(p)
    elif a.action == "learn":
        human = corpus.load(a.genre)
        if len(human) < 5:
            sys.exit(f"need human samples first: detector-lab corpus fetch --genre {a.genre} --topic ...")
        key = a.name or {"anthropic": "claude", "openai": "chatgpt"}.get(a.provider, a.provider)
        if a.from_folder:
            ai = [p.read_text(encoding="utf-8") for p in Path(a.from_folder).glob("*.txt")]
        else:
            _err(f"generating samples from {a.provider} {a.model or ''}")
            ai = fingerprint.generate_samples(a.provider, a.model, a.genre, a.topics, log=_err)
            save = fingerprint.FP_DIR / f"{key}_samples"
            save.mkdir(parents=True, exist_ok=True)
            for i, t in enumerate(ai):
                (save / f"{a.genre}_{i:03}.txt").write_text(t, encoding="utf-8")
        if len(ai) < 5:
            sys.exit("not enough AI samples to learn from")
        p = fingerprint.learn(key, ai, human, a.top)
        _err(f"learned fingerprint saved to {p}")
        for g, z in json.loads(p.read_text())["ngrams"][:25]:
            print(f"  {z:7.2f}  {g}")


# ---------------------------------------------------------------- calibrate

def cmd_calibrate(a):
    """Score folders of known-human and known-AI .txt files and report how
    well the current score separates them."""
    prof = _profile(a.genre)

    def scores(folder):
        return [score_text(p.read_text(encoding="utf-8"), use_ppl=not a.no_ppl, profile=prof)["ai_score"]
                for p in sorted(Path(folder).glob("*.txt"))]
    h, ai = scores(a.human), scores(a.ai)
    if not h or not ai:
        sys.exit("need .txt files in both folders")
    best = max(range(0, 101), key=lambda t: sum(s < t for s in h) + sum(s >= t for s in ai))
    acc = (sum(s < best for s in h) + sum(s >= best for s in ai)) / (len(h) + len(ai))
    print(f"human mean {sum(h)/len(h):.1f}  |  ai mean {sum(ai)/len(ai):.1f}")
    print(f"best threshold {best}  ->  accuracy {acc:.0%} on {len(h)+len(ai)} samples")


# ---------------------------------------------------------------- parser

def main(argv=None):
    p = argparse.ArgumentParser(prog="detector-lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    genres = list(corpus.GENRES)
    providers = ["anthropic", "openai", "gemini"]

    s = sub.add_parser("score", help="analyse a text file ('-' for stdin)")
    s.add_argument("file")
    s.add_argument("--genre", help="compare against your human corpus for this genre")
    s.add_argument("--json", action="store_true")
    s.add_argument("--ppl-model", default="gpt2")
    s.set_defaults(func=cmd_score)

    r = sub.add_parser("rewrite", help="iteratively rewrite until the score drops")
    r.add_argument("file")
    r.add_argument("--genre", help=f"use human reference samples: {', '.join(genres)} or any imported genre")
    r.add_argument("--refs", type=int, default=3, help="reference passages to show the model")
    r.add_argument("--provider", choices=providers, default="anthropic")
    r.add_argument("--model")
    r.add_argument("--target", type=float, default=35)
    r.add_argument("--rounds", type=int, default=4)
    r.add_argument("--style", help="extra notes on the voice to match")
    r.add_argument("-o", "--out")
    r.set_defaults(func=cmd_rewrite)

    c = sub.add_parser("corpus", help="collect human-written reference samples")
    csub = c.add_subparsers(dest="action", required=True)
    cf = csub.add_parser("fetch")
    cf.add_argument("--genre", required=True, choices=genres)
    cf.add_argument("--topic", required=True)
    cf.add_argument("-n", type=int, default=15, help="documents per source")
    ci = csub.add_parser("import")
    ci.add_argument("--genre", required=True, help="any name, e.g. 'my-essays' or 'legal'")
    ci.add_argument("folder")
    csub.add_parser("list")
    c.set_defaults(func=cmd_corpus)

    f = sub.add_parser("fingerprint", help="per-model AI writing habits")
    fsub = f.add_subparsers(dest="action", required=True)
    fc = fsub.add_parser("check")
    fc.add_argument("file")
    fs = fsub.add_parser("show")
    fs.add_argument("model")
    fl = fsub.add_parser("learn", help="learn a model's tells vs your human corpus")
    fl.add_argument("--provider", choices=providers, required=True)
    fl.add_argument("--model")
    fl.add_argument("--name", help="fingerprint name (default: provider, e.g. 'claude')")
    fl.add_argument("--genre", required=True, help="human corpus to compare against")
    fl.add_argument("--topics", nargs="+", default=["climate policy", "remote work",
                                                     "machine learning", "urban housing",
                                                     "public health"])
    fl.add_argument("--from-folder", help="use existing AI samples instead of generating")
    fl.add_argument("--top", type=int, default=60)
    f.set_defaults(func=cmd_fingerprint)

    k = sub.add_parser("calibrate", help="test accuracy on labelled samples")
    k.add_argument("--human", required=True)
    k.add_argument("--ai", required=True)
    k.add_argument("--genre")
    k.set_defaults(func=cmd_calibrate)

    for sp in (s, r, k):
        sp.add_argument("--no-ppl", action="store_true", help="skip the GPT-2 perplexity check")

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
