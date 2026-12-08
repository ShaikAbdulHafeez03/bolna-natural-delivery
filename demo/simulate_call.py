r"""Simulate a web call through bolna's real pipeline: Gemini LLM -> ElevenLabs TTS -> default output handler.

No phone, no microphone. A fake websocket plays the browser: it opens the call, streams silent mic frames,
receives the agent's audio, and acknowledges each mark once that audio would have finished playing in real
time, so history and interruption logic see the same timing they would on a live call. The caller's lines
reach bolna as Deepgram transcripts, through a fake Deepgram socket.

Usage (from the repo root, with GOOGLE_API_KEY and ELEVENLABS_API_KEY in .env):
    .venv\Scripts\python demo\simulate_call.py --scenario loan --out demo\audio\loan_before.wav
    .venv\Scripts\python demo\simulate_call.py --scenario loan --natural --out demo\audio\loan_after.wav
    .venv\Scripts\python demo\simulate_call.py --scenario loan_bargein --natural   # cut in during the pause
    .venv\Scripts\python demo\simulate_call.py --interactive     # you type the caller, the agent talks

Writes one WAV of the agent's side of the call (what the caller heard, with the real gaps) and prints
the caller's lines and first-audio timing.
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import sys
import time
import wave

from dotenv import load_dotenv

load_dotenv()

# The simple LLM agent always builds OpenAI/Azure clients for its end-of-call and voicemail checks,
# which this demo leaves off. The clients only need a key to construct; a placeholder makes any
# unexpected call fail loudly instead of reaching a real account.
_UNUSED = {
    "OPENAI_API_KEY": "unused-placeholder",
    "AZURE_OPENAI_API_KEY": "unused-placeholder",
    "AZURE_OPENAI_ENDPOINT": "https://unused-placeholder.openai.azure.com",
}
for _key, _value in _UNUSED.items():
    if not os.getenv(_key):  # .env.sample leaves these present but empty
        os.environ[_key] = _value

from bolna.agent_manager.assistant_manager import AssistantManager  # noqa: E402
from bolna.models import AgentModel  # noqa: E402
from bolna.providers import SUPPORTED_TRANSCRIBER_PROVIDERS  # noqa: E402
from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber  # noqa: E402


CALLER_SPEECH = None  # asyncio.Queue of caller lines; created inside the running loop in main()


class FakeDeepgramSocket:
    """Plays Deepgram's server: for each caller line it sends the messages Deepgram sends for one turn.

    SpeechStarted, one interim Results, then a final Results with speech_final, so bolna's own
    Deepgram receiver and everything after it run exactly as on a live call. Audio the pipeline
    sends here (there is none from a text caller, plus keep-alives) is dropped.
    """

    def __init__(self):
        self.position = 0.0  # seconds of "audio" Deepgram has heard, so word timings keep increasing
        self.pending = []

    async def send(self, _data):
        pass

    async def close(self, *args, **kwargs):
        pass

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.pending:
            self.pending = self._turn_messages(await CALLER_SPEECH.get())
        return json.dumps(self.pending.pop(0))

    def _turn_messages(self, line):
        words = line.split()
        start = self.position + 0.3
        timed = [
            {"word": w, "punctuated_word": w, "start": start + 0.35 * i, "end": start + 0.35 * (i + 1)}
            for i, w in enumerate(words)
        ]
        duration = 0.35 * len(words)
        self.position = start + duration + 0.5

        def results(text, timed_words, is_final, speech_final):
            return {
                "type": "Results",
                "is_final": is_final,
                "speech_final": speech_final,
                "start": start,
                "duration": duration,
                "channel": {"alternatives": [{"transcript": text, "words": timed_words, "confidence": 0.99}]},
                "metadata": {"request_id": "simulated"},
            }

        half = max(1, len(words) // 2)
        return [
            {"type": "SpeechStarted", "timestamp": start},
            results(" ".join(words[:half]), timed[:half], False, False),
            results(line, timed, True, True),
        ]


class SimulatedDeepgramTranscriber(DeepgramTranscriber):
    """bolna's Deepgram transcriber, connected to FakeDeepgramSocket instead of Deepgram."""

    async def deepgram_connect(self):
        return FakeDeepgramSocket()


SUPPORTED_TRANSCRIBER_PROVIDERS["deepgram"] = SimulatedDeepgramTranscriber

SAMPLE_RATE = 24000  # web calls play raw 16-bit PCM at WEBCALL_TTS_SAMPLE_RATE
BYTES_PER_SECOND = SAMPLE_RATE * 2

SCENARIOS = {
    "loan": {
        "system_prompt": (
            "You are Priya, a polite loan repayment reminder agent from QuickLend calling on the phone. "
            "The customer's EMI of 8,500 rupees is due on the 15th. Remind them and offer UPI payment. "
            "Keep each reply to one or two short spoken sentences."
        ),
        "welcome": "Hi, this is Priya from QuickLend. Your EMI of 8,500 rupees is due on the 15th.",
        "caller": ["I lost my job last month. I can't pay this week."],
    },
    "driving": {
        "system_prompt": (
            "You are Priya, a polite loan repayment reminder agent from QuickLend calling on the phone. "
            "The customer's EMI of 8,500 rupees is due on the 15th. Remind them and offer UPI payment. "
            "Keep each reply to one or two short spoken sentences."
        ),
        "welcome": "Hi, this is Priya from QuickLend. Your EMI of 8,500 rupees is due on the 15th.",
        "caller": ["I'm driving, make it quick.", "Okay. How do I pay?"],
    },
}
# The loan moment again, but the caller cuts in 0.3 s into the agent's pause (run it with --natural).
SCENARIOS["loan_bargein"] = dict(SCENARIOS["loan"], barge_in=("Can I pay half of it now?", 0.3))


class FakeBrowserSocket:
    """Stands in for the browser's websocket in a web call."""

    def __init__(self, speaker=None):
        self.incoming = asyncio.Queue()
        self.speaker = speaker  # optional Speaker: play the agent out loud as the audio arrives
        self.play_clock = None  # wall time at which audio sent so far finishes playing
        self.t0 = time.monotonic()
        self.timeline = []  # (start_seconds, pcm bytes) of the agent's audio as the caller hears it
        self.sent_text = []  # text_synthesized of each chunk, from the marks
        self.closed = False

    # --- what the pipeline calls -------------------------------------------------
    async def receive_json(self):
        return await self.incoming.get()

    async def send_json(self, message):
        if message.get("type") == "audio" and message.get("data"):
            pcm = base64.b64decode(message["data"])
            now = time.monotonic()
            start = max(now, self.play_clock or now)
            self.play_clock = start + len(pcm) / BYTES_PER_SECOND
            self.timeline.append((start - self.t0, pcm))
            if self.speaker:
                self.speaker.write(pcm)
        elif message.get("type") == "clear":
            # Barge-in: the browser drops whatever has not played yet.
            now = time.monotonic()
            heard = now - self.t0
            kept = []
            for start, pcm in self.timeline:
                if start < heard:
                    kept.append((start, pcm[: int((heard - start) * SAMPLE_RATE) * 2]))
            self.timeline = kept
            self.play_clock = now
            if self.speaker:
                self.speaker.clear()
                print("   [agent cut off]")

    async def send_text(self, text):
        message = json.loads(text)
        if message.get("type") == "mark":
            # Ack the mark when the audio sent so far would have finished playing.
            delay = max(0.0, (self.play_clock or time.monotonic()) - time.monotonic())
            asyncio.get_running_loop().call_later(
                delay, self.incoming.put_nowait, {"type": "mark", "name": message["name"]}
            )

    async def close(self):
        self.closed = True

    # --- what the simulated caller does ------------------------------------------
    def say(self, text, echo=True):
        # The caller speaks: it reaches bolna the way speech does, as Deepgram transcripts.
        if echo:
            print(f"\n[{time.monotonic() - self.t0:6.2f}s] CALLER: {text}")
        CALLER_SPEECH.put_nowait(text)

    def idle_for(self):
        """Seconds since the agent's audio finished playing (0 while it is still playing)."""
        if self.play_clock is None:
            return 0.0
        return max(0.0, time.monotonic() - self.play_clock)

    def write_wav(self, path):
        if not self.timeline:
            return 0.0
        end = max(start + len(pcm) / BYTES_PER_SECOND for start, pcm in self.timeline)
        first = self.timeline[0][0]
        buf = bytearray(int((end - first) * SAMPLE_RATE) * 2 + 2)
        for start, pcm in self.timeline:
            offset = int((start - first) * SAMPLE_RATE) * 2
            buf[offset : offset + len(pcm)] = pcm
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(bytes(buf))
        return end - first


class Speaker:
    """Plays the agent's 24 kHz PCM on the default output device as it arrives, like the browser would."""

    def __init__(self):
        import sounddevice  # only needed for --interactive

        self.buffer = bytearray()
        self.stream = sounddevice.RawOutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=self._fill
        )
        self.stream.start()

    def _fill(self, outdata, frames, _time, _status):
        n = min(len(outdata), len(self.buffer))
        outdata[:n] = self.buffer[:n]
        outdata[n:] = b"\x00" * (len(outdata) - n)
        del self.buffer[:n]

    def write(self, pcm):
        self.buffer.extend(pcm)

    def clear(self):
        self.buffer.clear()

    def close(self):
        self.stream.stop()
        self.stream.close()


class AgentLinePrinter(logging.Handler):
    """Shows what the agent says on the console while bolna's full log goes to a file."""

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("Writing response to log "):
            print(f"   agent: {message[len('Writing response to log '):]}", flush=True)


def send_logs_to_file(path):
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s {%(module)s} [%(funcName)s] %(message)s", "%H:%M:%S")
    )
    root.addHandler(file_handler)
    root.addHandler(AgentLinePrinter())


def agent_config(scenario, voice_id, buffer_size, natural=False):
    # Validate through bolna's own model, as the server does, so missing keys get their defaults.
    return AgentModel(**_raw_agent_config(scenario, voice_id, buffer_size, natural)).model_dump()


def _raw_agent_config(scenario, voice_id, buffer_size, natural=False):
    return {
        "agent_name": "demo_agent",
        "agent_type": "other",
        "agent_welcome_message": scenario["welcome"],
        "tasks": [
            {
                "task_type": "conversation",
                # The same pipeline a real web call runs. The caller's words come out of bolna's Deepgram
                # transcriber, which is connected to FakeDeepgramSocket instead of Deepgram's servers.
                "toolchain": {"execution": "parallel", "pipelines": [["transcriber", "llm", "synthesizer"]]},
                "tools_config": {
                    "transcriber": {
                        "provider": "deepgram",
                        "model": "nova-2",
                        "language": "en",
                        "stream": True,
                        "encoding": "linear16",
                    },
                    "input": {"format": "wav", "provider": "default"},
                    "output": {"format": "wav", "provider": "default"},
                    "llm_agent": {
                        "agent_type": "simple_llm_agent",
                        "agent_flow_type": "streaming",
                        "llm_config": {
                            "provider": "google",
                            "model": "gemini-2.5-flash",
                            "max_tokens": 150,
                            "temperature": 0.3,
                        },
                    },
                    "synthesizer": {
                        "provider": "elevenlabs",
                        "provider_config": {
                            "voice": "Sarah",
                            "voice_id": voice_id,
                            "model": "eleven_turbo_v2_5",
                        },
                        "stream": True,
                        "audio_format": "wav",
                        "buffer_size": buffer_size,
                    },
                },
                "task_config": {"hangup_after_silence": 30, "natural_delivery": natural},
            }
        ],
    }


async def wait_for_agent_turn(sock, chunks_before, quiet_after_agent):
    """Wait until new agent audio has arrived and then finished playing for quiet_after_agent seconds."""
    while len(sock.timeline) <= chunks_before:
        await asyncio.sleep(0.1)
    while sock.idle_for() < quiet_after_agent:
        await asyncio.sleep(0.1)


async def stream_microphone(sock, frame_seconds=0.1, mic_rate=16000):
    """A browser streams the caller's microphone for the whole call; here it is silence.

    The words themselves reach Deepgram through FakeDeepgramSocket, but the audio stream is what
    a live call sends, and bolna's transcriber takes each request's meta_info from it.
    """
    frame = base64.b64encode(bytes(int(mic_rate * frame_seconds) * 2)).decode()
    while True:
        sock.incoming.put_nowait({"type": "audio", "data": frame})
        await asyncio.sleep(frame_seconds)


async def barge_in_during_pause(sock, chunks_before, line, into_pause):
    """Wait for the reply's pause to start playing, then cut in `into_pause` seconds into it."""
    while True:
        for start, pcm in sock.timeline[chunks_before:]:
            if len(pcm) >= BYTES_PER_SECOND // 2 and not any(pcm):
                await asyncio.sleep(max(0.0, start + into_pause - (time.monotonic() - sock.t0)))
                print(f"   (cutting in {into_pause}s into the agent's pause)")
                sock.say(line)
                return
        await asyncio.sleep(0.02)


async def drive_caller(sock, lines, quiet_after_agent, barge_in=None):
    asyncio.create_task(stream_microphone(sock))
    # A browser opens a web call with an init event; that is what makes the agent play its welcome.
    sock.incoming.put_nowait({"type": "init", "meta_data": {"context_data": {}}})
    await wait_for_agent_turn(sock, 0, quiet_after_agent)
    for line in lines:
        chunks_before = len(sock.timeline)
        sock.say(line)
        said_at = time.monotonic() - sock.t0
        if barge_in and line == lines[-1]:
            # Cut the reply off during its pause, then let the agent answer the interruption.
            await barge_in_during_pause(sock, chunks_before, *barge_in)
            chunks_before = len(sock.timeline)
        await wait_for_agent_turn(sock, chunks_before, quiet_after_agent)
        if not barge_in:
            first_audio = sock.timeline[chunks_before][0]
            print(f"   first agent audio {first_audio - said_at:.2f}s after the caller's line")


async def talk(sock):
    """You are the caller: each line you type is spoken to the agent. Type while it talks to cut in."""
    asyncio.create_task(stream_microphone(sock))
    sock.incoming.put_nowait({"type": "init", "meta_data": {"context_data": {}}})
    print("\nCall connected. Type what the caller says and press Enter; you can type while the agent talks.")
    print("Press Enter on an empty line, or type q, to hang up.\n")
    while True:
        line = (await asyncio.to_thread(sys.stdin.readline)).strip()
        if not line or line.lower() in ("q", "quit", "exit"):
            return
        sock.say(line, echo=False)


async def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="loan")
    parser.add_argument("--interactive", action="store_true", help="type the caller's lines yourself and hear the agent")
    parser.add_argument("--natural", action="store_true", help="turn on natural_delivery ([soft], [brisk], [pause])")
    parser.add_argument("--out", default=None)
    parser.add_argument("--voice-id", default="EXAVITQu4vr4xnSDxMaL")  # ElevenLabs "Sarah"
    parser.add_argument("--buffer-size", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=60, help="scripted mode only")
    args = parser.parse_args()

    for key in ("GOOGLE_API_KEY", "ELEVENLABS_API_KEY"):
        if not os.getenv(key):
            sys.exit(f"{key} is empty in .env.")

    global CALLER_SPEECH
    CALLER_SPEECH = asyncio.Queue()
    scenario = SCENARIOS[args.scenario]
    out = args.out or os.path.join("demo", "audio", f"{args.scenario}_call.wav")
    speaker = None
    if args.interactive:
        log_path = os.path.join("demo", "last_call.log")
        send_logs_to_file(log_path)
        print(f"bolna's full log: {log_path}")
        speaker = Speaker()
    sock = FakeBrowserSocket(speaker)
    manager = AssistantManager(
        agent_config(scenario, args.voice_id, args.buffer_size, natural=args.natural),
        ws=sock,
        assistant_id="demo",
        context_data={"recipient_data": {}},  # the init handler merges the browser's context into this
        is_web_based_call=True,
        prompt_responses={"task_1": {"system_prompt": scenario["system_prompt"]}},
    )

    async def run_manager():
        async for _, output in manager.run(local=True):
            return output

    run_task = asyncio.create_task(run_manager())
    if args.interactive:
        caller_task = asyncio.create_task(talk(sock))
        timeout = None
    else:
        caller_task = asyncio.create_task(drive_caller(sock, scenario["caller"], quiet_after_agent=1.5, barge_in=scenario.get("barge_in")))
        timeout = args.timeout
    try:
        # Stop early if the pipeline dies, and show why, instead of waiting out the timeout.
        done, _ = await asyncio.wait({caller_task, run_task}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if run_task in done and run_task.exception():
            raise run_task.exception()
        if not done:
            print(f"\nTIMEOUT after {args.timeout}s; agent audio so far is still written.")
    finally:
        await asyncio.sleep(0.5)
        run_task.cancel()
        try:
            await run_task
        except (asyncio.CancelledError, Exception):
            pass
        if speaker:
            speaker.close()

    seconds = sock.write_wav(out)
    print(f"\nwrote {out} ({seconds:.1f}s of agent audio, real gaps kept)")


if __name__ == "__main__":
    asyncio.run(main())
