import pytest

from ukrainian_stt.transcript import LONGEST_SUBTITLE_SECONDS, Word, to_srt, to_text


def words(text, seconds=0.5):
    return [Word(word, index * seconds, (index + 1) * seconds) for index, word in enumerate(text.split())]


def test_text_joins_the_words():
    assert to_text(words("Двері відчинені. Так.")) == "Двері відчинені. Так."
    assert to_text([]) == ""


def test_each_sentence_gets_a_subtitle():
    assert to_srt(words("Двері відчинені. Так?")) == (
        "1\n00:00:00,000 --> 00:00:01,000\nДвері відчинені.\n\n2\n00:00:01,000 --> 00:00:01,500\nТак?\n"
    )
    assert to_srt([]) == ""


def test_long_speech_without_sentence_ends_is_cut():
    # three words of half the limit: two of them fit exactly
    subtitles = to_srt(words("раз два три", LONGEST_SUBTITLE_SECONDS / 2)).split("\n\n")
    assert [subtitle.splitlines()[2] for subtitle in subtitles] == ["раз два", "три"]


@pytest.mark.parametrize(
    ("seconds", "clock"),
    [(0.0004, "00:00:00,000"), (59.9996, "00:01:00,000"), (3599.999, "00:59:59,999"), (36000.5, "10:00:00,500")],
)
def test_time_of_a_subtitle(seconds, clock):
    assert to_srt([Word("Так.", seconds, seconds)]).splitlines()[1] == f"{clock} --> {clock}"
