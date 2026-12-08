"""Natural delivery through the call pipeline: the LLM's tagged reply, cut anywhere, reaches the voice with its
tone and pause and reaches history as words only; a barge-in during the pause keeps only what was heard.

These run the real TaskManager generation loop and sync_history, the real ElevenLabs sender and receiver, and the
real web (default) output and input handlers. Only the LLM, the TTS socket and the browser are stubs.
"""

import asyncio
import base64
import json
import time
from unittest.mock import MagicMock, patch

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.input_handlers.default import DefaultInputHandler
from bolna.llms.types import LLMStreamChunk
from bolna.output_handlers.default import DefaultOutputHandler
from bolna.synthesizer.elevenlabs_synthesizer import PAUSE_MARKER, ElevenlabsSynthesizer

LLM_REPLY = "[soft] I'm really sorry to hear that. [pause] There's no pressure to sort it out today."
WORDS = "I'm really sorry to hear that. There's no pressure to sort it out today."
FIRST_SENTENCE = "I'm really sorry to hear that."


# ----------------------------------------------------------------- the generation loop


class _Synth:
    def pause_markup(self):
        return PAUSE_MARKER


def _generation_tm(natural_delivery=True):
    tm = TaskManager.__new__(TaskManager)
    tm.hangup_triggered = False
    tm.conversation_ended = False
    tm.run_id = "run"
    tm.language = "en"
    tm.stream = True
    tm.turn_based_conversation = False
    tm.natural_delivery = natural_delivery
    tm.llm_config = {"model": "gemini-2.5-flash", "provider": "google"}
    tm.llm_latencies = {"turn_latencies": []}
    tm.llm_latencies = MagicMock(turn_latencies=[])
    tm.rag_latencies = {"turn_latencies": []}
    tm.tools = {"input": MagicMock(), "llm_agent": MagicMock(), "synthesizer": _Synth()}
    tm.conversation_history = ConversationHistory()
    tm._inject_language_instruction = lambda messages: messages
    tm.prompt_transcript_due = lambda speculative=False: False
    tm.graph_node = lambda: None
    tm.response_in_pipeline = False
    tm._synthesis_awaiting_first_audio = False

    sent = []  # (text to the voice, the reply's tone at that moment)

    async def _handle_llm_output(next_step, text_chunk, should_bypass_synth, meta_info, **kwargs):
        sent.append((text_chunk, meta_info.get("delivery_tone")))

    tm._handle_llm_output = _handle_llm_output
    stored = {}

    def _store(meta_info, messages, llm_response, **kwargs):
        stored["history"] = llm_response

    tm._TaskManager__store_into_history = _store
    return tm, sent, stored


async def _generate(tm, chunks):
    async def _stream(*args, **kwargs):
        for index, chunk in enumerate(chunks):
            yield LLMStreamChunk(data=chunk, end_of_stream=index == len(chunks) - 1)

    tm.tools["llm_agent"].generate = _stream
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        await TaskManager._TaskManager__do_llm_generation_impl(tm, [], {"turn_id": 1, "sequence_id": 1}, "synthesizer")


def _cuts():
    """Ways the reply reaches the loop. bolna's LLM wrappers cut at a space and drop it, and both history and the
    ElevenLabs buffer put one back, so a cut can fall at any space; a tag has no space, so a stream can also split
    it anywhere inside. (Cuts anywhere at all are covered at the parser, in test_delivery_tags.py.)"""
    for index, char in enumerate(LLM_REPLY):
        if char == " ":
            yield [LLM_REPLY[:index], LLM_REPLY[index + 1 :]]
    for tag in ("[soft]", "[pause]"):
        start = LLM_REPLY.index(tag)
        for offset in range(1, len(tag)):
            yield [LLM_REPLY[: start + offset], LLM_REPLY[start + offset :]]
    yield LLM_REPLY.split(" ")  # word by word


@pytest.mark.parametrize("chunks", list(_cuts()), ids=lambda c: f"{len(c)}-chunks-{len(c[0])}")
async def test_a_tagged_reply_cut_anywhere(chunks):
    tm, sent, stored = _generation_tm()
    await _generate(tm, chunks)

    voiced = " ".join(" ".join(text for text, _ in sent).split())
    assert voiced == f"I'm really sorry to hear that. {PAUSE_MARKER} There's no pressure to sort it out today."
    # The tone is known before any words reach the voice: no word goes out on the default voice.
    assert all(tone == "soft" for text, tone in sent if text.strip())
    # History keeps the words only.
    assert " ".join(stored["history"].split()) == WORDS
    assert "[" not in stored["history"] and "<" not in stored["history"]


async def test_an_untagged_reply_is_untouched():
    tm, sent, stored = _generation_tm()
    chunks = ["Your EMI of 8,500 rupees is due", "on the 15th. Would you like to pay by UPI?"]
    await _generate(tm, chunks)
    assert [text for text, _ in sent] == chunks
    assert all(tone is None for _, tone in sent)


async def test_with_natural_delivery_off_nothing_changes():
    # Off by default: even a bracketed word in a reply is left exactly as it was.
    tm, sent, stored = _generation_tm(natural_delivery=False)
    await _generate(tm, [LLM_REPLY])
    assert [text for text, _ in sent] == [LLM_REPLY]
    assert stored["history"].strip() == LLM_REPLY


# ----------------------------------------------------------------- an interrupted turn


class _FakeElevenLabs:
    def __init__(self):
        self.messages = []
        self.sent = []
        self.state = State.OPEN

    async def recv(self):
        if not self.messages:
            raise ConnectionClosed(None, None)
        return self.messages.pop(0)

    async def send(self, data):
        self.sent.append(json.loads(data))


class _Browser:
    def __init__(self):
        self.marks = []

    async def send_text(self, payload):
        self.marks.append(json.loads(payload)["name"])

    async def send_json(self, payload):
        pass


ALIGNMENT = ["I'm really sorry ", "to hear that. ", "There's no pressure ", "to sort it out today. "]
SPEECH_CHUNK = b"\x01\x00" * 12000  # 0.5 s of 24 kHz PCM per alignment chunk


async def _speak(pushes):
    """The real ElevenLabs synthesizer: the generation loop's pushes go out through its sender; ElevenLabs answers
    with audio per flushed sentence; its receiver yields (audio, text) per chunk, the pause's silence included."""

    class _Manager:
        def is_sequence_id_in_current_ids(self, sequence_id):
            return True

    synth = ElevenlabsSynthesizer(
        voice="v", voice_id="vid", synthesizer_key="test", caching=False, task_manager_instance=_Manager()
    )
    synth.wire_format, synth.wire_pcm_rate = "pcm_24000", 24000  # the web output handler's rate
    synth.websocket = _FakeElevenLabs()
    for index, (text, tone) in enumerate(pushes):
        meta = {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": index == len(pushes) - 1, "delivery_tone": tone}
        await synth.push({"data": text, "meta_info": meta})
        await synth.sender_task
    ctx = synth.websocket.sent[0]["context_id"]
    synth.websocket.messages = [
        json.dumps({"audio": base64.b64encode(SPEECH_CHUNK).decode(), "alignment": {"chars": list(c)}, "contextId": ctx})
        for c in ALIGNMENT
    ]
    out = []
    receiver = synth.receiver()
    try:
        while True:
            out.append(await asyncio.wait_for(receiver.__anext__(), timeout=0.3))
    except (asyncio.TimeoutError, StopAsyncIteration):
        pass
    finally:
        await receiver.aclose()
    sent_to_voice = [m["text"] for m in synth.websocket.sent if m.get("text", "").strip()]
    return sent_to_voice, [(audio, text) for audio, text in out if audio != b"\x00"]


async def _interrupted_turn():
    """The loan reply, from the LLM to the browser. Returns what each stage saw, and the marks and input handler."""
    tm_gen, pushes, stored = _generation_tm()
    await _generate(tm_gen, ["[soft] I'm really sorry", "to hear that. [pa", "use] There's no pressure", "to sort it out today."])
    sent_to_voice, spoken = await _speak(pushes)

    marks = MarkEventMetaData()
    browser = _Browser()
    output = DefaultOutputHandler(websocket=browser, mark_event_meta_data=marks)
    for audio, text in spoken:
        meta = {
            "type": "audio",
            "format": "pcm",
            "sequence_id": 1,
            "turn_id": 1,
            "response_uid": "r1",
            "message_category": "agent_response",
            "text_synthesized": text,
        }
        await output.handle({"data": audio, "meta_info": meta})
    caller = DefaultInputHandler(
        queues={"transcriber": asyncio.Queue(), "llm": asyncio.Queue()},
        websocket=browser,
        mark_event_meta_data=marks,
        observable_variables={},
    )
    return stored, sent_to_voice, spoken, marks, browser, caller


async def _sync(stored, marks, caller, interruption_at, extend=False):
    tm = TaskManager.__new__(TaskManager)
    history = ConversationHistory()
    history.append_user("I lost my job last month. I can't pay this week.")
    history.append_assistant(stored["history"].strip(), turn_id=1, response_uid="r1")
    tm.conversation_history = history
    tm.tools = {"input": caller}
    tm._turn_msg_map = {}
    tm._pending_assistant_history = {}
    tm._last_spoken_assistant = None
    tm.mark_event_meta_data = marks
    await tm.sync_history(list(marks.mark_event_meta_data.items()), interruption_at, extend_with_playback_estimate=extend)
    return history


def _kept(history):
    return next(m["content"] for m in reversed(history.messages) if m["role"] == "assistant")


async def test_barge_in_during_the_pause_keeps_only_what_was_heard(capsys):
    stored, sent_to_voice, spoken, marks, browser, caller = await _interrupted_turn()
    # The voice got two flushes, no marker; bolna put 0.7 s of silence, with no text, between them.
    assert [text for _, text in spoken] == ["I'm really sorry ", "to hear that. ", "", "There's no pressure ", "to sort it out today. "]
    assert not any(PAUSE_MARKER in text for text in sent_to_voice)

    # The browser played the first sentence and acked it; the caller cut in during the silence.
    for name in browser.marks[:4]:  # pre-mark and mark of each of the first two chunks
        caller.process_mark_message({"type": "mark", "name": name})
    history = await _sync(stored, marks, caller, time.time())
    kept = _kept(history)
    transcript = "\n".join(f"{getattr(m['role'], 'value', m['role'])}: {m['content']}" for m in history.messages if m["role"] != "system")

    with capsys.disabled():
        print("\n--- one interrupted turn ---")
        print(f"LLM wrote:        {LLM_REPLY}")
        print(f"voice was sent:   {' | '.join(t.strip() for t in sent_to_voice)}   (bolna plays 0.7 s of silence at the |)")
        print(f"caller heard:     {caller.get_response_heard_for_response('r1')}")
        print(f"history kept:     {kept}")
        print(f"transcript:\n{transcript}")

    assert kept == FIRST_SENTENCE
    assert "[" not in transcript and PAUSE_MARKER not in transcript


async def test_barge_in_during_the_pause_with_no_acks_credits_nothing_after_it():
    # Marks can be lost: sync_history then estimates from the clock. The silence is a text-less chunk with its own
    # length, so a clock inside it credits the first sentence and not one word of the second.
    stored, _, _, marks, _, caller = await _interrupted_turn()
    playable = [m for m in marks.mark_event_meta_data.values() if m.get("type") != "pre_mark_message"]
    start = 1000.0
    for mark in playable:
        mark["sent_ts"] = start
    speech_s = sum(m["duration"] for m in playable[:2])
    silence_s = playable[2]["duration"]
    assert abs(silence_s - 0.7) < 0.01
    history = await _sync(stored, marks, caller, start + speech_s + silence_s / 2)
    assert _kept(history) == FIRST_SENTENCE
