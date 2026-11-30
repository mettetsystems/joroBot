import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jorobot.eval.behaviors import classify_answer, detect_repetition, is_token_cut


def test_repetition_detected():
    text = "step one is to consider the options. " * 12
    assert detect_repetition(text)


def test_normal_text_not_flagged():
    text = (
        "We consider the problem in three parts. First, parse the input into "
        "tokens. Second, apply the transformation on each token. Finally, we "
        "join the results and return them to the caller with a short summary."
    )
    assert not detect_repetition(text)


def test_token_cut_by_finish_reason():
    assert is_token_cut("length", "partial answer that got trunca")


def test_token_cut_by_open_think_tag():
    assert is_token_cut("stop", "<think reasoning continues forever without closing>")
    assert not is_token_cut("stop", "<think hmm </think final answer")


def test_classify_combined():
    flags = classify_answer("stop", "I think we should " + "try again. " * 20)
    assert flags == ["repetition"]
