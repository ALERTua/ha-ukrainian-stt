import sys

import numpy as np
import pytest

from ukrainian_stt import decoder
from ukrainian_stt.decoder import KnownBeginnings, WordDecoder, WordScorer, words_of

PIECES = ["<pad>", "<unk>", "▁Так", "▁о", "сь", ".", "▁світло", "'"]
BLANK, UNKNOWN, YES, O, S, DOT, LIGHT, _APOSTROPHE = range(len(PIECES))


def scores(*frames):
    """Return scores that make one piece certain in each frame."""
    result = np.zeros((len(frames), len(PIECES)), dtype=np.float32)
    result[np.arange(len(frames)), frames] = 20
    return result


@pytest.fixture
def plain_decoder():
    return WordDecoder(PIECES, [UNKNOWN], None)


def test_words_come_with_their_frames(plain_decoder):
    # a repeated piece is one piece, and a blank between two pieces does not end the word
    frames = scores(BLANK, YES, YES, DOT, BLANK, BLANK, O, BLANK, S)
    assert plain_decoder.decode(frames) == [("Так.", 1, 4), ("ось", 6, 9)]


def test_no_frames_and_only_blanks_give_no_words(plain_decoder):
    assert plain_decoder.decode(np.zeros((0, len(PIECES)), dtype=np.float32)) == []
    assert plain_decoder.decode(scores(BLANK, BLANK)) == []


def test_silent_piece_never_goes_into_the_text(plain_decoder):
    assert [word for word, *_ in plain_decoder.decode(scores(YES, UNKNOWN, BLANK, LIGHT))] == ["Так", "світло"]


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("Ёлка", ["елка"]),
        ("Комп'ютер’ний", ["компʼютерʼний"]),
        ("штабі,міноборони.", ["штабі", "міноборони"]),
        ("[музика] Так!", ["так"]),
        ("…", []),
    ],
)
def test_words_of_the_language_model(text, words):
    assert words_of(text) == words


def test_known_beginnings():
    known = KnownBeginnings(["світло", "світ", "так"])
    assert all(known.has_node(beginning) for beginning in ("", "с", "світ", "світло", "так"))
    assert not any(known.has_node(beginning) for beginning in ("а", "світа", "такий", "я"))


class FakeKenlm:
    """A language model in which each word that starts with "т" costs 1 and each other word costs 2."""

    order = 1

    def __contains__(self, word):
        return True

    def BeginSentenceWrite(self, state):
        pass

    def BaseScore(self, state, word, out):
        return {"</s>": -0.5}.get(word, -1.0 if word.startswith("т") else -2.0)


@pytest.fixture
def scorer(monkeypatch):
    # kenlm has no wheel for Windows, so the state of the model is a stand-in too
    monkeypatch.setattr("flashctc.language_model._get_empty_lm_state", object)
    return WordScorer(FakeKenlm(), ["так", "світло", "штабі", "міноборони"])


def raw(score, words=1):
    """Return the score of the language model without its weight, its base and the bonus of ``words`` words."""
    return (score - words * decoder.WORD_BONUS) / decoder.LANGUAGE_WEIGHT / decoder.LOG_BASE_CHANGE_FACTOR


def test_score_ignores_case_and_punctuation(scorer):
    start = scorer.get_start_state()
    assert raw(scorer.score(start, "Так.")[0]) == pytest.approx(-1)
    assert raw(scorer.score(start, "«Світло»")[0]) == pytest.approx(-2)
    assert raw(scorer.score(start, "…")[0], words=0) == 0


def test_unknown_word_and_glued_words_get_a_penalty(scorer):
    start = scorer.get_start_state()
    assert raw(scorer.score(start, "абв")[0]) == pytest.approx(-2 + decoder.UNKNOWN_WORD_SCORE)
    assert raw(scorer.score(start, "штабі,міноборони")[0], words=2) == pytest.approx(-4 + decoder.UNKNOWN_WORD_SCORE)


def test_end_of_the_speech_is_scored_once(scorer):
    start = scorer.get_start_state()
    assert raw(scorer.score(start, "Так", is_last_word=True)[0]) == pytest.approx(-1.5)
    assert raw(scorer.score(start, "", is_last_word=True)[0], words=0) == pytest.approx(-0.5)


def test_beginning_of_a_word(scorer):
    assert scorer.score_partial_token("Сві") == 0
    assert scorer.score_partial_token("«") == 0
    assert scorer.score_partial_token("абв") == decoder.UNKNOWN_WORD_SCORE
    assert scorer.score_partial_token("так,сві") == decoder.UNKNOWN_WORD_SCORE


def test_language_model_chooses_between_equal_pieces(scorer):
    frames = scores(BLANK, YES, BLANK)
    frames[1, LIGHT] = frames[1, YES] + 0.5
    # the acoustic scores alone prefer "світло"
    assert [word for word, *_ in WordDecoder(PIECES, [], None).decode(frames)] == ["світло"]
    assert [word for word, *_ in WordDecoder(PIECES, [], scorer).decode(frames)] == ["Так"]


ARPA = """\\data\\
ngram 1=6
ngram 2=2

\\1-grams:
-99\t<s>\t-0.3
-1.0\t</s>
-3.0\t<unk>
-1.0\tтак\t-0.3
-2.0\tсвітло\t-0.3
-2.0\tось

\\2-grams:
-0.1\t<s> так
-0.2\tтак ось

\\end\\
"""


def test_scores_of_the_real_language_model(tmp_path):
    kenlm = pytest.importorskip("kenlm", reason="kenlm has no wheel for Windows")
    file = tmp_path / "words.arpa"
    file.write_text(ARPA, encoding="utf-8")
    scorer = WordScorer(kenlm.Model(str(file)), ["так", "світло", "ось"])
    first, state = scorer.score(scorer.get_start_state(), "Так,")
    assert raw(first) == pytest.approx(-0.1, abs=1e-3)
    assert raw(scorer.score(state, "ось.")[0]) == pytest.approx(-0.2, abs=1e-3)
    # "світло" does not follow "так" in the model, so the score adds the back-off of "так"
    assert raw(scorer.score(state, "світло")[0]) == pytest.approx(-2.3, abs=1e-3)


def test_load_takes_the_most_frequent_words_and_the_silent_pieces(monkeypatch, tmp_path):
    class Tokenizer:
        def __init__(self, model_file):
            assert model_file.endswith("tokenizer.model")

        def get_piece_size(self):
            return len(PIECES)

        def id_to_piece(self, number):
            return PIECES[number]

        def is_unknown(self, number):
            return number == UNKNOWN

        def is_control(self, number):
            return number == BLANK

    words = tmp_path / "unigrams.txt"
    words.write_text("так\nсвітло\nрідкісне\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "kenlm", type("kenlm", (), {"Model": lambda path: FakeKenlm()}))
    monkeypatch.setattr(decoder.sentencepiece, "SentencePieceProcessor", Tokenizer)
    monkeypatch.setattr(decoder, "model_file", lambda name: str(words) if name.endswith(".txt") else name)
    monkeypatch.setattr(decoder, "KNOWN_WORDS", 2)

    loaded = WordDecoder.load()
    assert loaded._silent == [UNKNOWN]
    scorer = loaded._search._language_model
    assert scorer.score_partial_token("світло") == 0
    assert scorer.score_partial_token("рідк") == decoder.UNKNOWN_WORD_SCORE
