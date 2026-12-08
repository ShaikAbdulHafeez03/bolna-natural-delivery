"""ElevenLabs voices a reply's delivery. Its tone sets the context's voice settings. A [pause] is real silence that
bolna plays between two separately flushed sentences: the marker is never sent to ElevenLabs, the silence carries
no text, and a pause that can't land between sentences is dropped rather than played inside one."""

import asyncio
import base64
import json

from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from bolna.synthesizer.elevenlabs_synthesizer import PAUSE_MARKER, PAUSE_MS, ElevenlabsSynthesizer


class FakeWS:
    def __init__(self, messages=()):
        self.messages = list(messages)
        self.sent = []
        self.state = State.OPEN

    async def recv(self):
        if not self.messages:
            raise ConnectionClosed(None, None)
        return self.messages.pop(0)

    async def send(self, data):
        self.sent.append(json.loads(data))


class StubTaskManager:
    def is_sequence_id_in_current_ids(self, sequence_id):
        return True


def _make_synth(speed=1.0, stability=0.5):
    return ElevenlabsSynthesizer(
        voice="v",
        voice_id="vid",
        synthesizer_key="test",
        caching=False,
        speed=speed,
        temperature=stability,
        task_manager_instance=StubTaskManager(),
    )


def test_tone_shifts_speed_and_stability_from_the_agents_own():
    synth = _make_synth(speed=1.0, stability=0.5)
    assert synth._voice_settings()["speed"] == 1.0
    soft = synth._voice_settings("soft")
    assert soft["speed"] == 0.88 and soft["stability"] == 0.65
    brisk = synth._voice_settings("brisk")
    assert brisk["speed"] == 1.12 and brisk["stability"] == 0.5


def test_tone_stays_inside_elevenlabs_speed_range():
    assert _make_synth(speed=1.15)._voice_settings("brisk")["speed"] == 1.2
    assert _make_synth(speed=0.75)._voice_settings("soft")["speed"] == 0.7


async def _push(synth, text, sequence_id, end, tone=None):
    meta_info = {"sequence_id": sequence_id, "end_of_llm_stream": end, "turn_id": sequence_id}
    if tone:
        meta_info["delivery_tone"] = tone
    await synth.push({"data": text, "meta_info": meta_info})
    await synth.sender_task


def _texts(ws):
    return [m["text"] for m in ws.sent if m.get("text", "").strip()]


async def test_a_replys_tone_goes_on_its_contexts_first_message_only():
    synth = _make_synth()
    synth.websocket = FakeWS()
    await _push(synth, "I'm really sorry to hear that.", 1, False, tone="soft")
    await _push(synth, f"{PAUSE_MARKER} There's no pressure.", 1, True, tone="soft")
    first_turn = [m for m in synth.websocket.sent if m.get("text", "").strip()]
    assert first_turn[0]["voice_settings"]["speed"] == 0.88
    assert "voice_settings" not in first_turn[1]

    # The next reply has no tone: the agent's own voice again.
    synth.websocket.sent.clear()
    await _push(synth, "Your EMI is due on the 15th.", 2, True)
    [opening] = [m for m in synth.websocket.sent if "voice_settings" in m]
    assert opening["voice_settings"]["speed"] == 1.0


async def test_the_pause_marker_is_never_sent_and_splits_the_flush():
    synth = _make_synth()
    synth.websocket = FakeWS()
    # The marker can arrive mid-chunk, with the sentence after it still unfinished.
    await _push(synth, f"I'm sorry. {PAUSE_MARKER} No", 1, False, tone="soft")
    await _push(synth, "pressure.", 1, True, tone="soft")
    assert _texts(synth.websocket) == ["I'm sorry. ", "No pressure. "]
    assert not any(PAUSE_MARKER in m.get("text", "") for m in synth.websocket.sent)
    # Nor does it count as text the turn must hear spoken before it ends.
    assert PAUSE_MARKER not in synth.current_text


def _audio(ctx, chars, payload=b"\x01\x02"):
    return json.dumps({"audio": base64.b64encode(payload).decode(), "alignment": {"chars": list(chars)}, "contextId": ctx})


async def _collect(gen, idle_s=0.3):
    out = []
    try:
        while True:
            try:
                out.append(await asyncio.wait_for(gen.__anext__(), timeout=idle_s))
            except (asyncio.TimeoutError, StopAsyncIteration):
                break
    finally:
        await gen.aclose()
    return out


async def _reply_with_pause(synth):
    synth.websocket = FakeWS()
    await _push(synth, f"I'm sorry. {PAUSE_MARKER} No pressure.", 1, True, tone="soft")
    return synth.websocket.sent[0]["context_id"]


def _silent(audio):
    return len(audio) > 1 and set(audio) == {0xFF}  # mu-law silence, the default telephony wire format


async def test_pause_plays_as_silence_between_the_sentences_and_the_turn_still_ends():
    synth = _make_synth()
    ctx = await _reply_with_pause(synth)
    synth.websocket.messages = [_audio(ctx, "I'm sorry. "), _audio(ctx, "No pressure. ")]
    items = await _collect(synth.receiver())
    kinds = ["eos" if a == b"\x00" else "silence" if _silent(a) else t for a, t in items]
    assert kinds == ["I'm sorry. ", "silence", "No pressure. ", "eos"]  # ended by the text match, no isFinal
    [silence] = [a for a, _ in items if _silent(a)]
    assert len(silence) == 8 * PAUSE_MS  # 8 kHz mu-law: 0.7 s
    assert [t for a, t in items if _silent(a)] == [""]  # the silence credits no words to marks or history


async def test_pcm_silence_is_zeros_at_the_wire_rate():
    synth = _make_synth()
    synth.wire_format, synth.wire_pcm_rate = "pcm_16000", 16000
    assert synth._silence(PAUSE_MS) == b"\x00" * (2 * 16000 * PAUSE_MS // 1000)


async def test_a_pause_the_speech_ran_past_is_dropped_not_played_mid_sentence():
    synth = _make_synth()
    ctx = await _reply_with_pause(synth)
    # One audio message covering both sentences: there is no gap to put the silence in.
    synth.websocket.messages = [_audio(ctx, "I'm sorry. No pressure. ")]
    items = await _collect(synth.receiver())
    assert not any(_silent(a) for a, _ in items)
    assert not synth.pending_pauses


async def test_a_pause_waits_when_audio_ends_just_short_of_the_sentence_end():
    synth = _make_synth()
    ctx = await _reply_with_pause(synth)
    synth.websocket.messages = [_audio(ctx, "I'm sorr"), _audio(ctx, "y. "), _audio(ctx, "No pressure. ")]
    items = await _collect(synth.receiver())
    kinds = ["eos" if a == b"\x00" else "silence" if _silent(a) else t for a, t in items]
    assert kinds == ["I'm sorr", "y. ", "silence", "No pressure. ", "eos"]


def test_no_pause_marker_without_the_streaming_sender():
    synth = _make_synth()
    synth.stream = False
    assert synth.pause_markup() == ""


async def test_interruption_drops_pending_pauses():
    synth = _make_synth()
    await _reply_with_pause(synth)
    assert synth.pending_pauses
    await synth.handle_interruption()
    assert not synth.pending_pauses


async def test_no_pause_before_the_first_word_or_after_the_last():
    synth = _make_synth()
    synth.websocket = FakeWS()
    await _push(synth, f"{PAUSE_MARKER} Sure. {PAUSE_MARKER}", 1, True)
    assert _texts(synth.websocket) == ["Sure. "]
    assert not synth.pending_pauses
