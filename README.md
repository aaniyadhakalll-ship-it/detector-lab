# detector-lab

A hackable toolkit for exploring how AI-text detectors (GPTZero, Turnitin, Originality, etc.) work, and how text can be rewritten to move their scores.

- **`score`** measures the signals detectors rely on and gives a 0–100 "reads like AI" score with a plain-English list of what's driving it.
- **`corpus`** collects **human-written** reference text by genre (academic, professional, encyclopedic, literary, or your own), all dated **before ChatGPT launched**, so it's almost certainly not AI-written.
- **`fingerprint`** profiles the writing habits of specific models (Claude, ChatGPT, Gemini). There's a built-in list, and it can *learn* new tells by comparing model output with the human corpus.
- **`rewrite`** loops: score, then send the model the exact problems, human reference passages in the target genre, and every fingerprinted phrase to avoid. Then it rescores and repeats until the score is under your target.

> ⚠️ This is an approximation. Commercial detectors use private, frequently updated classifiers, so a low score here is **not** a guarantee of anything there. Detectors also produce false positives on human writing, especially from non-native English speakers.

## How it works

```
             ┌──────────────┐   human passages in genre   ┌──────────────┐
 your text ─►│    score     │◄────── style profile ───────│    corpus    │◄─ arXiv / Fed. Register /
             │ burstiness   │                             │ (pre-Nov-22) │   Wikipedia / Gutenberg /
             │ perplexity   │◄── model tells ──┐          └──────┬───────┘   your folder
             │ fingerprints │                  │                 │ reference passages
             └──────┬───────┘          ┌───────┴──────┐          ▼
                    │ weaknesses       │ fingerprint  │   ┌──────────────┐
                    └─────────────────►│ claude / gpt │──►│   rewrite    │──► rescore ──► repeat
                                       │ / gemini     │   │  (any LLM)   │
                                       └──────────────┘   └──────────────┘
```

### Signals

| Signal | Why detectors care |
|---|---|
| **Perplexity** (optional, GPT-2) | LLM output is statistically predictable: low perplexity. |
| **Perplexity spread** across sentences | Humans swing between plain and surprising sentences; LLMs stay flat. |
| **Burstiness** (sentence-length variation) | Human writing mixes 4-word and 40-word sentences. |
| **Model fingerprints** | Phrases each model overuses ("delve", "it's worth noting", "here's a breakdown"...). |
| **Structural habits** | Em-dash overuse, "not X, but Y", rule-of-three lists, "The result:" set-ups. |
| **Genre profile** | When a genre is set, everything is compared with *real human writing in that genre*, so academic text isn't penalised for lacking contractions. |

## Install

```bash
git clone https://github.com/aaniyadhakalll-ship-it/detector-lab
cd detector-lab
pip install -e .                 # core: zero dependencies
pip install -e ".[perplexity]"   # optional: torch + transformers for GPT-2 perplexity
pip install pytest && pytest     # run the tests (offline)
```

## Quick start

```bash
# 1. Build a human reference corpus for the genre you care about
detector-lab corpus fetch --genre academic     --topic "climate adaptation"
detector-lab corpus fetch --genre professional --topic "data privacy"
detector-lab corpus import --genre my-voice ./my_old_essays/   # your own writing, any genre name
detector-lab corpus list

# 2. See what gives a text away
detector-lab score draft.txt --genre academic
detector-lab fingerprint check draft.txt

# 3. Rewrite against it
export ANTHROPIC_API_KEY=...
detector-lab rewrite draft.txt --genre academic --target 30 --rounds 5 -o draft_v2.txt
```

### Genres and sources

| `--genre` | Source | Notes |
|---|---|---|
| `academic` | arXiv abstracts | Filtered to submissions before Nov 2022. |
| `professional` | Federal Register abstracts + Wikipedia | Formal, institutional register. |
| `encyclopedic` | Wikipedia | Uses each article's revision **as of Oct 2022**. |
| `literary` | Project Gutenberg (via gutendex) | Public-domain books. |
| anything else | `corpus import` | A folder of your own `.txt` files: your old essays, a blog you like, etc. |

Samples are cached in `~/.cache/detector-lab/corpus/<genre>/`. More, and more on-topic, samples give better results.

### Providers

| `--provider` | Env var | Default model |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` |
| local (Ollama, LM Studio…) | `OPENAI_BASE_URL=http://localhost:11434/v1`, `--provider openai --model llama3.1` | |

## Model fingerprints

```bash
detector-lab fingerprint check draft.txt   # which model's habits does this match?
detector-lab fingerprint show claude       # list the phrases for a model
```

The built-in lists are community-observed tells and go stale as models update. To learn a fresh fingerprint, the tool generates ~20 samples from the model and keeps the n-grams it uses far more than your human corpus does (weighted log-odds ratio, [Monroe et al. 2008](https://doi.org/10.1093/pan/mpn018)):

```bash
detector-lab fingerprint learn --provider anthropic --genre academic
detector-lab fingerprint learn --provider openai    --genre academic --model gpt-4o
detector-lab fingerprint learn --provider gemini    --genre professional --topics "tax policy" "cloud computing"

# or from samples you already have
detector-lab fingerprint learn --provider openai --name gpt5 --genre academic --from-folder ./gpt5_outputs
```

Learned fingerprints are saved to `~/.cache/detector-lab/fingerprints/` and are automatically used by `score`, `check` and `rewrite`.

## Safeguards built in

- **No copying from references.** Every draft is checked for 8-word runs shared with the reference passages. Any draft that copies is thrown away. The references teach style, not content.
- **Meaning preserved.** The rewrite prompt forbids adding information. Still, always read the output.

## Calibrating

```bash
detector-lab calibrate --human samples/human --ai samples/ai --genre academic
```

Reports how well the score separates known-human from known-AI text. Tune the weights in `metrics.heuristic_ai_score()`, `perplexity.ppl_ai_score()` and `score.score_text()`.

## Ideas for extending it

- Swap GPT-2 for a bigger local model (`--ppl-model gpt2-medium`).
- Add a trained classifier (fine-tune RoBERTa on your corpus vs. generated samples).
- Implement [Binoculars](https://arxiv.org/abs/2401.12070) or [DetectGPT](https://arxiv.org/abs/2301.11305).
- More corpus sources: Project Gutenberg essays, pre-2022 news archives, CORE open-access full texts.
- A web UI that highlights the most AI-like sentences.

## Layout

```
detector_lab/
  metrics.py      # text statistics + heuristic score (genre-aware)
  perplexity.py   # optional GPT-2 perplexity
  corpus.py       # human-writing fetchers, cache, references, genre profiles
  fingerprint.py  # per-model tells: built-in, learned, structural
  score.py        # combines signals, explains weaknesses
  rewrite.py      # LLM rewrite loop
  cli.py
tests/            # offline tests (fake corpus, stubbed LLM)
```

## License

MIT
