"""Render one line of agent speech to a WAV file with bolna's own ElevenLabs synthesizer.

Usage (from the repo root, with ELEVENLABS_API_KEY set in .env):
    .venv\\Scripts\\python demo\\render_line.py "I'm really sorry to hear that." --speed 0.9 --out demo\\audio\\test.wav

Uses ElevenlabsSynthesizer.synthesize_pcm_clip, the same HTTP path the pipeline uses for one-shot clips,
so voice settings (speed etc.) go through bolna's code rather than a separate client.
"""

import argparse
import asyncio
import os
import sys
import wave

from dotenv import load_dotenv

load_dotenv()

from bolna.synthesizer.elevenlabs_synthesizer import ElevenlabsSynthesizer  # noqa: E402

SAMPLE_RATE = 16000
# "Sarah", an ElevenLabs default voice that free accounts can use over the API ("Rachel" is a
# library voice there and returns 402 on the free plan). Override with --voice-id.
DEFAULT_VOICE_ID = "EXAVITQu4vr4xnSDxMaL"
DEFAULT_TEXT = "I understand. Your EMI of 8,500 rupees is due on the 15th. Would you like to pay by UPI?"


async def render(text, out_path, voice_id, speed, model):
    synth = ElevenlabsSynthesizer(
        voice="demo",
        voice_id=voice_id,
        model=model,
        speed=speed,
        sampling_rate=str(SAMPLE_RATE),
        use_mulaw=False,
        caching=False,
    )
    pcm = await synth.synthesize_pcm_clip(text, SAMPLE_RATE)
    if not pcm:
        sys.exit("ElevenLabs returned no audio; see the error logged above (bad key, voice id or quota?).")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with wave.open(out_path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)  # 16-bit PCM
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    print(f"wrote {out_path} ({len(pcm) / (2 * SAMPLE_RATE):.1f}s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("text", nargs="?", default=DEFAULT_TEXT)
    parser.add_argument("--out", default=os.path.join("demo", "audio", "line.wav"))
    parser.add_argument("--voice-id", default=DEFAULT_VOICE_ID)
    parser.add_argument("--speed", type=float, default=1.0, help="ElevenLabs speed, roughly 0.7 to 1.2")
    parser.add_argument("--model", default="eleven_turbo_v2_5")
    args = parser.parse_args()

    if not os.getenv("ELEVENLABS_API_KEY"):
        sys.exit("ELEVENLABS_API_KEY is empty in .env. Add your key there, then run this again.")
    asyncio.run(render(args.text, args.out, args.voice_id, args.speed, args.model))


if __name__ == "__main__":
    main()
