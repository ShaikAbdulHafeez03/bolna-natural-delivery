"""Delivery tags ([soft], [brisk], [pause]) come out of a streamed reply wherever the stream splits them.

The clean text is what history and transcripts keep; the voiced text is what the synthesizer gets, with each
pause as the synthesizer's own pause marker. A tag is never spoken and never reaches history, and the first words
are never held back for longer than it takes to see whether a tag is starting.
"""

import pytest

from bolna.helpers.delivery_tags import DeliveryTagParser

BREAK = "<pause marker>"  # any synthesizer's marker; the parser only places it


def run(chunks, pause_markup=BREAK):
    """Feed chunks as the LLM wrapper does (end of stream on the last) and join what comes out."""
    parser = DeliveryTagParser(pause_markup=pause_markup)
    spoken, voiced, tones = [], [], []
    for index, chunk in enumerate(chunks):
        piece = parser.feed(chunk, end_of_stream=index == len(chunks) - 1)
        spoken.append(piece.spoken)
        voiced.append(piece.voiced)
        tones.append(piece.tone)
    return spoken, voiced, tones


def joined(parts):
    # Chunks here are cut anywhere, mid-word too, so they join back as they were cut; spacing is then tidied.
    return " ".join("".join(parts).split())


LOAN = "[soft] I'm really sorry to hear that. [pause] There's no pressure to sort it out today."


@pytest.mark.parametrize("cut", range(1, len(LOAN)))
def test_any_two_way_split_gives_the_same_reply(cut):
    spoken, voiced, tones = run([LOAN[:cut], LOAN[cut:]])
    assert joined(spoken) == "I'm really sorry to hear that. There's no pressure to sort it out today."
    assert joined(voiced) == f"I'm really sorry to hear that. {BREAK} There's no pressure to sort it out today."
    assert [t for t in tones if t] == ["soft"]


def test_one_character_at_a_time():
    spoken, voiced, tones = run(list(LOAN))
    assert joined(spoken) == "I'm really sorry to hear that. There's no pressure to sort it out today."
    assert BREAK in joined(voiced)
    assert [t for t in tones if t] == ["soft"]


def test_tone_is_known_before_any_text_is_released():
    _, voiced, tones = run(["[so", "ft] I'm sorry", " to hear that."])
    assert tones[0] is None
    assert voiced[0] == ""  # a half tag is held, never voiced
    assert tones[1] == "soft" and voiced[1].strip() == "I'm sorry"


def test_untagged_reply_passes_straight_through():
    # Most replies carry no tag and must sound exactly as they do today.
    spoken, voiced, tones = run(["Your EMI of 8,500 rupees ", "is due on the 15th."])
    assert spoken == voiced == ["Your EMI of 8,500 rupees ", "is due on the 15th."]
    assert tones == [None, None]


def test_first_words_are_not_held_when_no_tag_is_starting():
    parser = DeliveryTagParser(pause_markup=BREAK)
    assert parser.feed("Sure, I can help").voiced == "Sure, I can help"


def test_leading_pause_is_dropped_so_first_audio_is_not_delayed():
    spoken, voiced, _ = run(["[pause] Okay. ", "Quick answer: yes."])
    assert joined(spoken) == joined(voiced) == "Okay. Quick answer: yes."


def test_tone_tag_after_the_reply_has_started_is_dropped():
    spoken, voiced, tones = run(["Okay. [brisk] It's due on the 15th."])
    assert joined(spoken) == "Okay. It's due on the 15th."
    assert tones == [None]


def test_unknown_tags_are_never_spoken():
    spoken, voiced, _ = run(["[whisper] Hello [laughs] there."])
    assert joined(spoken) == joined(voiced) == "Hello there."


def test_brackets_that_are_not_tags_stay():
    spoken, _, _ = run(["Option [1] or option [2 and 3]."])
    assert joined(spoken) == "Option [1] or option [2 and 3]."


def test_partial_tag_left_at_end_of_stream_is_not_spoken():
    spoken, voiced, _ = run(["Thank you. ", "[pau"])
    assert joined(spoken) == joined(voiced) == "Thank you."


def test_unclosed_bracket_long_text_is_released():
    # Something that cannot be a tag is not held back for the rest of the reply.
    text = "[this is a long aside that is clearly not a tag"
    spoken, _, _ = run([text, " and more."])
    assert joined(spoken) == f"{text} and more."


def test_pause_without_markup_support_is_simply_dropped():
    spoken, voiced, _ = run([LOAN], pause_markup="")
    assert joined(voiced) == joined(spoken)


def test_brisk_tone():
    _, _, tones = run(["[brisk] Due on the 15th. ", "Pay by UPI?"])
    assert tones == ["brisk", None]


def test_tags_are_case_and_space_tolerant():
    spoken, _, tones = run(["[ Soft ] I'm sorry."])
    assert tones == ["soft"] and joined(spoken) == "I'm sorry."
