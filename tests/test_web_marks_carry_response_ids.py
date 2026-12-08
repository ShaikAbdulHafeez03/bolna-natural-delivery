"""A web call's audio marks carry the reply's turn_id and response_uid, as telephony marks do.

The caller's heard text is filed under those ids when a mark is acked, and sync_history looks the interrupted
reply up by them. Without them a web call's barge-in found nothing heard and kept the whole reply in history,
including the part the caller never heard.
"""

import asyncio
import json

from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.input_handlers.default import DefaultInputHandler
from bolna.output_handlers.default import DefaultOutputHandler


class _FakeWebSocket:
    def __init__(self):
        self.text = []

    async def send_text(self, payload):
        self.text.append(payload)

    async def send_json(self, payload):
        pass


def _send(handler, text, end=False):
    meta_info = {
        "type": "audio",
        "format": "pcm",
        "sequence_id": 3,
        "message_category": "agent_response",
        "text_synthesized": text,
        "turn_id": 7,
        "response_uid": "reply-7",
        "response_group_uid": "group-7",
        "end_of_llm_stream": end,
        "end_of_synthesizer_stream": end,
    }
    asyncio.run(handler.handle({"data": b"\x00\x01" * 2400, "meta_info": meta_info}))


def test_web_marks_carry_the_reply_ids():
    mark = MarkEventMetaData()
    handler = DefaultOutputHandler(websocket=_FakeWebSocket(), mark_event_meta_data=mark)
    _send(handler, "I'm really sorry to hear that.")
    [chunk] = [m for m in mark.mark_event_meta_data.values() if m["type"] != "pre_mark_message"]
    assert chunk["turn_id"] == 7
    assert chunk["response_uid"] == "reply-7"
    assert chunk["response_group_uid"] == "group-7"


def test_heard_text_is_filed_under_the_reply_when_marks_are_acked():
    mark = MarkEventMetaData()
    ws = _FakeWebSocket()
    output = DefaultOutputHandler(websocket=ws, mark_event_meta_data=mark)
    _send(output, "I'm really sorry to hear that. ")
    _send(output, "There's no pressure to sort it out today.")

    input_handler = DefaultInputHandler(
        queues={"transcriber": asyncio.Queue(), "llm": asyncio.Queue()},
        websocket=ws,
        mark_event_meta_data=mark,
        observable_variables={},
    )
    # The browser played only the first sentence before the caller cut in: ack that sentence's marks only.
    first_sentence_marks = [json.loads(t)["name"] for t in ws.text[:2]]
    for name in first_sentence_marks:
        input_handler.process_mark_message({"type": "mark", "name": name})

    assert input_handler.get_response_heard_for_response("reply-7") == "I'm really sorry to hear that."
    assert input_handler.get_response_heard_for_turn(7) == "I'm really sorry to hear that."
