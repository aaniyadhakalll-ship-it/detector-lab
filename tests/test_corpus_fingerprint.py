"""Offline tests: no network. Uses a fake corpus in a temp directory."""

from pathlib import Path

from detector_lab import corpus, fingerprint, rewrite
from detector_lab.score import score_text, weaknesses

ACADEMIC = [
    "We study the convergence of stochastic gradient descent under heavy-tailed noise. "
    "Prior analyses assume bounded variance, an assumption that fails for many deep learning "
    "workloads. We relax it. Under a weaker moment condition, we show that a clipped variant "
    "attains the optimal rate up to logarithmic factors, and we give a matching lower bound. "
    "Experiments on language modelling benchmarks suggest the clipping threshold matters less "
    "than theory predicts; we offer a partial explanation in terms of gradient alignment.",
    "Urban heat islands raise night-time temperatures in dense neighbourhoods by several degrees. "
    "Using satellite land-surface temperature for 41 cities (2003-2019), we estimate the cooling "
    "effect of street trees. The effect is non-linear: canopy cover below roughly 20% yields "
    "little benefit, whereas gains above 40% are substantial. These results are robust to "
    "controls for elevation and distance to water. We discuss implications for planting policy, "
    "though causal claims remain tentative given the observational design.",
    "This paper revisits the measurement of household wealth inequality using linked tax and "
    "survey records. Survey-only estimates understate the top share, largely because "
    "non-response rises with wealth. Reweighting with administrative totals increases the "
    "estimated top-1% share by between four and seven percentage points, depending on the year. "
    "We also find that the trend since 1990 is steeper than previously reported. Limitations "
    "include the treatment of pension assets, which we address in a sensitivity analysis.",
    "Protein folding simulations remain costly. We propose a coarse-grained model in which "
    "side chains are represented by a single bead whose interactions are learned from data. "
    "On a benchmark of 112 small proteins the model recovers native contacts with 83% accuracy "
    "at a fraction of the cost of all-atom simulation. Larger proteins are harder: accuracy drops "
    "for chains over 200 residues, and we identify long-range electrostatics as the likely cause.",
]

AI_TEXT = (
    "In today's fast-paced world, it is important to note that machine learning plays a pivotal "
    "role in research. Furthermore, it serves as a testament to human ingenuity. Researchers "
    "delve into the intricacies of data, and they navigate the complexities of modern science. "
    "Moreover, it fosters collaboration, innovation, and growth. In conclusion, machine learning "
    "is not just a tool, but a transformative force that will continue to shape the landscape."
)


def _fake_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "CACHE", tmp_path / "corpus")
    monkeypatch.setattr(fingerprint, "FP_DIR", tmp_path / "fp")
    corpus.save("academic", ACADEMIC, "test")


def test_profile_and_references(tmp_path, monkeypatch):
    _fake_cache(tmp_path, monkeypatch)
    prof = corpus.profile("academic")
    assert prof and prof["n_passages"] == 4 and prof["contraction_rate"] < 0.5
    refs = corpus.pick_references("academic", "trees cooling cities temperature canopy", 1)
    assert "canopy" in refs[0]


def test_fingerprint_check_flags_ai():
    r = fingerprint.check(AI_TEXT)
    assert r["closest"] == "chatgpt"
    assert "delve" in r["models"]["chatgpt"]["phrases"]


def test_learned_fingerprint(tmp_path, monkeypatch):
    _fake_cache(tmp_path, monkeypatch)
    ai = [AI_TEXT.replace("machine learning", t) for t in ["biology", "economics", "physics", "art", "law"]]
    fingerprint.learn("testbot", ai, ACADEMIC, top=30)
    learned = fingerprint.load("testbot")
    assert any("testament" in g or "pivotal" in g for g in learned)
    assert "testbot" in fingerprint.all_models()


def test_genre_profile_changes_advice(tmp_path, monkeypatch):
    _fake_cache(tmp_path, monkeypatch)
    rep = score_text(AI_TEXT, use_ppl=False, profile=corpus.profile("academic"))
    advice = " ".join(weaknesses(rep))
    assert "contractions where natural" not in advice   # academic genre doesn't want them
    assert "delve" in advice


def test_copy_check():
    a = "the effect is non-linear and canopy cover below roughly twenty percent yields little"
    assert corpus.shared_ngrams(a, ACADEMIC[1].lower().replace("20%", "twenty percent"))


def test_rewrite_loop_with_stub_llm(tmp_path, monkeypatch):
    _fake_cache(tmp_path, monkeypatch)
    calls = []

    def fake_llm(prompt, *a, **k):
        calls.append(prompt)
        return ACADEMIC[0].replace("We study", "This note examines")

    monkeypatch.setattr(rewrite, "call_llm", fake_llm)
    out = rewrite.rewrite_loop(AI_TEXT, genre="academic", use_ppl=False, max_rounds=2, target=10)
    assert "<reference 1>" in calls[0] and "Never use these words" in calls[0]
    # the stub copies a reference verbatim, so every draft must be discarded
    assert out["text"] == AI_TEXT
    assert all(h.get("discarded") for h in out["history"][1:])
