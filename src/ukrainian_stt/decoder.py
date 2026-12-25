"""
Beam search that turns the scores of the acoustic model into words, with the help of a language model.

The language model is a word 4-gram KenLM on Wikipedia in Ukrainian, Russian and English. The scoring of the words is
adapted from ``lm/decode_lm.py`` of https://huggingface.co/speech-uk/w2v-bert-v6 (Apache-2.0) for flashctc.
"""

from __future__ import annotations

import bisect
import itertools
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import sentencepiece
from flashctc import BeamSearchDecoderCTC
from flashctc.alphabet import Alphabet
from flashctc.constants import LOG_BASE_CHANGE_FACTOR
from flashctc.language_model import LanguageModel

from .acoustic import model_file

if TYPE_CHECKING:
    from collections.abc import Iterable

TOKENIZER_FILE = "tokenizer.model"
LANGUAGE_MODEL_FILE = "lm-wiki/lm.bin"
# the words of the language model, the most frequent word first
WORDS_FILE = "lm-wiki/unigrams.txt"

# These values fit only this model. The values of its author (0.4, 0, -10) drop short words of live speech: a recorded
# meeting lost 14 words of 100, and with these values it loses 8. A rarer word than KNOWN_WORDS counts as unknown.
LANGUAGE_WEIGHT = 0.3
WORD_BONUS = 2.5
UNKNOWN_WORD_SCORE = -4.0
KNOWN_WORDS = 500_000
BEAMS = 64
NEVER = -1e4

_BRACKETED = re.compile(r"\[[^\]]*\]")
_WORD = re.compile(r"[\wʼ]+")
# Words that punctuation joins with no space, for example "штабі,міноборони". One long word costs less than two words,
# so the search would prefer it. A hyphen or an apostrophe inside a word is fine.
_GLUED = re.compile(r"[^\W\d_][^\w\s'’ʼ-]+[^\W\d_]|[^\W\d_]-[^\w\s]|[^\w\s'’ʼ]-[^\W\d_]")


def words_of(text: str) -> list[str]:
    """Return the words of ``text`` as the language model knows them: lower case, no punctuation, one apostrophe."""
    text = _BRACKETED.sub(" ", text).replace("ё", "е").replace("Ё", "Е")
    folded = unicodedata.normalize("NFKC", text).casefold().replace("'", "ʼ").replace("’", "ʼ")
    return _WORD.findall(folded)


class KnownBeginnings:
    """Tell if a known word starts with some letters. It loads in 0.1 s, and the trie of flashctc takes 4 s."""

    def __init__(self, words: Iterable[str]) -> None:
        self._words = sorted(words)

    def has_node(self, beginning: str) -> bool:
        """Return True when a known word starts with ``beginning``. flashctc calls this method of its trie."""
        place = bisect.bisect_left(self._words, beginning)
        return place < len(self._words) and self._words[place].startswith(beginning)


class WordScorer(LanguageModel):
    """Score the words of a transcript, which has upper case and punctuation, with a model that knows neither."""

    def __init__(self, model: Any, words: Iterable[str]) -> None:
        super().__init__(model, [], alpha=LANGUAGE_WEIGHT, beta=WORD_BONUS, unk_score_offset=UNKNOWN_WORD_SCORE)
        self._unigram_set = set(words)
        self._char_trie = KnownBeginnings(self._unigram_set)

    def score_partial_token(self, partial_token: str) -> float:
        """Return the penalty of the beginning of a word that no known word has."""
        if _GLUED.search(partial_token):
            return self.unk_score_offset

        words = words_of(partial_token)
        return super().score_partial_token(words[-1]) if words else 0.0

    def score(self, prev_state: Any, word: str, is_last_word: bool = False) -> tuple[float, Any]:
        """Return the score of ``word`` after the words of ``prev_state``, and the next state."""
        words = words_of(word)
        if not words:
            # only punctuation, or the end of the speech right after a word
            end = self._get_raw_end_score(prev_state.state) if is_last_word else 0.0
            return self.alpha * end * LOG_BASE_CHANGE_FACTOR, prev_state

        total, state = 0.0, prev_state
        for index, part in enumerate(words, start=1):
            score, state = super().score(state, part, is_last_word and index == len(words))
            total += score

        if _GLUED.search(word):
            total += self.alpha * self.unk_score_offset * LOG_BASE_CHANGE_FACTOR

        return total, state


class WordDecoder:
    """The beam search with the word pieces of the acoustic model."""

    def __init__(self, pieces: list[str], silent: list[int], scorer: LanguageModel | None) -> None:
        """``silent`` holds the pieces that never go into the text, for example the unknown piece."""
        self._silent = silent
        self._search = BeamSearchDecoderCTC(Alphabet.build_alphabet(pieces), scorer)

    @classmethod
    def load(cls) -> WordDecoder:
        """Load the word pieces and the language model."""
        # kenlm has no wheel for Windows, where the tests also run
        import kenlm

        tokenizer = sentencepiece.SentencePieceProcessor(model_file=model_file(TOKENIZER_FILE))
        numbers = range(tokenizer.get_piece_size())
        # piece 0 is the blank of CTC, which the search itself removes
        silent = [n for n in numbers if n and (tokenizer.is_unknown(n) or tokenizer.is_control(n))]
        with Path(model_file(WORDS_FILE)).open(encoding="utf-8") as lines:
            words = [line.strip() for line in itertools.islice(lines, KNOWN_WORDS)]

        scorer = WordScorer(kenlm.Model(model_file(LANGUAGE_MODEL_FILE)), words)
        return cls([tokenizer.id_to_piece(n) for n in numbers], silent, scorer)

    def decode(self, scores: np.ndarray) -> list[tuple[str, int, int]]:
        """Return each word with its first frame and the frame after its last one."""
        if not len(scores):
            return []

        shifted = scores - scores.max(axis=-1, keepdims=True)
        log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        log_probabilities[:, self._silent] = NEVER
        best = self._search.decode_beams(log_probabilities, beam_width=BEAMS)[0]
        return [(word, start, end) for word, (start, end) in best.text_frames]
