import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from model import Model, build, corrupt, edits1, tokenize  # noqa: E402
import train  # noqa: E402

TEXT = ("the cat sat on the mat and the cat ate the rat . the dog sat on the mat . "
        "a cat and a dog and the rat sat .")


def small_model():
    return build(tokenize(TEXT), min_count=1, vocab_size=50)


def test_tokenize_lowercases_and_keeps_apostrophes():
    assert tokenize("Don't STOP, the Cat's here!") == ["don't", "stop", "the", "cat's", "here"]


def test_edits1_covers_the_four_single_character_errors():
    got = edits1("cat")
    assert "at" in got            # deletion
    assert "act" in got           # transposition
    assert "cot" in got           # replacement
    assert "cart" in got          # insertion


def test_candidates_are_always_in_the_vocabulary():
    m = small_model()
    for cand in m.candidates("cta"):
        assert cand in m.vocab


def test_a_known_word_gets_no_suggestions():
    m = small_model()
    assert m.correct("cat") == []


def test_the_more_frequent_candidate_wins():
    m = build(tokenize("form form form from"), min_count=1, vocab_size=10)
    assert m.correct("frm", use_context=False)[0][0] == "form"


def test_context_can_change_the_answer():
    # "cat" is more frequent overall, but after "dog" the corpus only has "sat"
    text = "the dog sat . the dog sat . cat cat cat cat cat cat cat cat cat ."
    m = build(tokenize(text), min_count=1, vocab_size=20)
    unigram_only = m.correct("satt", previous="dog", use_context=False)[0][0]
    with_context = m.correct("satt", previous="dog", use_context=True)[0][0]
    assert unigram_only == "sat"          # only one candidate here
    assert with_context == "sat"
    # a case where two candidates exist and context decides
    text2 = ("i read a book . i read a book . i read a book . "
             "he red the sign . he red the sign . he red the sign .")
    m2 = build(tokenize(text2), min_count=1, vocab_size=20)
    assert "reed" not in m2.vocab
    assert m2.correct("reed", previous="i", use_context=True)[0][0] == "read"
    assert m2.correct("reed", previous="he", use_context=True)[0][0] == "red"
    assert m2.correct("reed", previous="i", use_context=False)[0][0] in {"read", "red"}


def test_prediction_backs_off_to_unigrams_for_an_unknown_word():
    m = small_model()
    preds = m.predict("zzzz")
    assert preds and preds[0][0] == "the"


def test_prediction_uses_the_bigram_when_it_has_one():
    m = small_model()
    words = [w for w, _ in m.predict("cat")]
    assert words and set(words) <= {"and", "ate", "sat"}
    assert set(words) != {"the"}          # not the unigram fallback


def test_build_prunes_to_the_requested_sizes():
    m = build(tokenize(TEXT), min_count=1, vocab_size=5, next_words=2)
    assert len(m.vocab) == 5
    assert all(len(row) <= 2 for row in m.bigram.values())


def test_corruption_always_changes_the_word():
    rng = random.Random(7)
    for word in ["house", "garden", "ship", "letter"]:
        for _ in range(20):
            broken = corrupt(word, rng)
            assert broken != word
            assert broken


def test_evaluation_is_deterministic_for_a_fixed_seed():
    toks = tokenize(TEXT * 40)
    m = build(toks[: int(len(toks) * 0.9)], min_count=1, vocab_size=200)
    held = toks[int(len(toks) * 0.9):]
    first = train.evaluate(m, held)
    second = train.evaluate(m, held)
    assert first == second
    assert first["checked"] > 0


def test_the_shipped_model_has_the_shape_the_page_reads():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "assets", "model.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    assert set(data) == {"meta", "unigram", "bigram"}
    assert data["meta"]["vocabulary"] == len(data["unigram"])
    assert data["meta"]["eval"]["checked"] > 0
    assert all(isinstance(v, list) and len(v) == 2 for row in list(data["bigram"].values())[:5]
               for v in row)
