from detector_lab.metrics import analyze, heuristic_ai_score

AI_LIKE = (
    "In today's ever-evolving landscape, technology plays a crucial role in education. "
    "Furthermore, it is important to note that students leverage digital tools to enhance learning. "
    "Moreover, teachers foster collaboration through robust online platforms and seamless systems. "
    "Additionally, schools navigate the complex realm of data privacy with nuanced policies. "
    "In conclusion, technology serves as a testament to the multifaceted nature of modern learning."
)

HUMAN_LIKE = (
    "My first laptop was a hand-me-down from my uncle, and the S key stuck. "
    "I didn't care. "
    "For two years I wrote everything on it: bad poems, worse essays, one very long email to a girl "
    "who never answered (fair enough, honestly — it was four pages). "
    "Did it make me a better student? Probably not. "
    "But it made me want to write, which I think matters more."
)


def test_ai_like_scores_higher():
    assert heuristic_ai_score(analyze(AI_LIKE)) > heuristic_ai_score(analyze(HUMAN_LIKE)) + 20


def test_finds_tells():
    s = analyze(AI_LIKE)
    assert "furthermore" in s.ai_tells_found and "delve" not in s.ai_tells_found


def test_short_text_is_neutral():
    assert heuristic_ai_score(analyze("Too short.")) == 50.0
