"""The words of a transcript with their times, as a plain text and as subtitles."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

SENTENCE_ENDS = (".", "!", "?", "…")
# a sentence with no end mark still gets a new subtitle after this time
LONGEST_SUBTITLE_SECONDS = 7.0


class Word(NamedTuple):
    """One word with its times in seconds from the start of the recording."""

    text: str
    start: float
    end: float


def to_text(words: Iterable[Word]) -> str:
    """Return the words as one line."""
    return " ".join(word.text for word in words)


def _subtitles(words: Iterable[Word]) -> Iterator[list[Word]]:
    current: list[Word] = []
    for word in words:
        if current and word.end - current[0].start > LONGEST_SUBTITLE_SECONDS:
            yield current
            current = []

        current.append(word)
        if word.text.endswith(SENTENCE_ENDS):
            yield current
            current = []

    if current:
        yield current


def _clock(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{milliseconds // 1000:02},{milliseconds % 1000:03}"


def to_srt(words: Iterable[Word]) -> str:
    """Return the words as SRT subtitles, a new subtitle for each sentence."""
    return "\n".join(
        f"{number}\n{_clock(subtitle[0].start)} --> {_clock(subtitle[-1].end)}\n{to_text(subtitle)}\n"
        for number, subtitle in enumerate(_subtitles(words), start=1)
    )
