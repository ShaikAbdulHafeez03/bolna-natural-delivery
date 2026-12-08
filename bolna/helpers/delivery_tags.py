"""Delivery tags: how a reply should sound, written by the LLM inline and taken out before anything is spoken.

With natural delivery on, the prompt lets the LLM open a reply with a tone tag and put pauses between
sentences:

    [soft] I'm really sorry to hear that. [pause] There's no pressure to sort it out today.

`DeliveryTagParser` reads the reply as it streams. Each fed chunk gives back:
  * spoken: the words alone, for history, transcripts and logs. No tag ever reaches them.
  * voiced: the words for the synthesizer, with each [pause] as the synthesizer's pause marker (an invisible
    character the synthesizer turns into silence and never sends to the voice), or nothing when it has none.
  * tone: the reply's tone ("soft" or "brisk"), once, from a tag that opens the reply.

A chunk can end anywhere, inside a tag too, so a trailing "[" that could still become a tag is held until the
next chunk settles it. Nothing else is held, so a reply with no tag is released exactly as it arrives, and its
first words are not delayed.
"""

import re
from dataclasses import dataclass
from typing import Optional

TONES = ("soft", "brisk")
PAUSE = "pause"

# A tag is a single word in square brackets, as the prompt asks for. Anything else in brackets is speech.
_TAG = re.compile(r"\[\s*([A-Za-z_]+)\s*\]")
# The start of something that could still turn into a tag once more text arrives.
_TAG_PREFIX = re.compile(r"\[\s*[A-Za-z_]*\s*$")
# Longer than any tag we accept; past this an unclosed "[" is speech and is released.
_MAX_TAG_CHARS = 20


@dataclass
class DeliveryPiece:
    spoken: str
    voiced: str
    tone: Optional[str] = None


class DeliveryTagParser:
    """One per reply: takes the reply's chunks in order and separates delivery tags from the words."""

    def __init__(self, pause_markup=""):
        self.pause_markup = pause_markup
        self.tone = None
        self._held = ""
        self._started = False  # some words of the reply have been released

    def feed(self, text, end_of_stream=False):
        buffer = self._held + (text or "")
        self._held = ""
        spoken, voiced = [], []
        tone = None
        index = 0
        while index < len(buffer):
            start = buffer.find("[", index)
            if start == -1:
                self._release(buffer[index:], spoken, voiced)
                break
            self._release(buffer[index:start], spoken, voiced)

            match = _TAG.match(buffer, start)
            if match and match.end() - start <= _MAX_TAG_CHARS:
                name = match.group(1).lower()
                if name in TONES:
                    # Only a tag opening the reply sets its tone: the voice is chosen before the first word.
                    if not self._started and self.tone is None:
                        self.tone = tone = name
                elif name == PAUSE:
                    # A pause before the first word would only delay the reply, so it is dropped.
                    if self._started and self.pause_markup:
                        voiced.append(f" {self.pause_markup} ")
                # Any other tag is not speech: dropped.
                index = match.end()
                continue

            rest = buffer[start:]
            if _TAG_PREFIX.match(rest) and len(rest) < _MAX_TAG_CHARS:
                # Could still become a tag. Wait for the next chunk; at the end of the reply it never will.
                if not end_of_stream:
                    self._held = rest
                break

            self._release("[", spoken, voiced)  # a bracket that is not a tag is just text
            index = start + 1

        return DeliveryPiece("".join(spoken), "".join(voiced), tone)

    def _release(self, text, spoken, voiced):
        if not text:
            return
        if text.strip():
            self._started = True
        spoken.append(text)
        voiced.append(text)
