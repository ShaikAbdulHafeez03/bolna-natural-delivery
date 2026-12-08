"""Measure a simulated call's agent audio: each stretch of speech, and the silences inside and between them.

Usage: .venv\\Scripts\\python demo\\measure_clip.py demo\\audio\\loan_before.wav demo\\audio\\loan_after.wav
A gap of 1.5 s or more is taken as the end of one agent turn (the caller speaks in between).
"""

import array
import sys
import wave

FRAME_MS = 10
SILENT = 300  # peak amplitude below this, out of 32767, is silence
TURN_GAP_S = 1.5


def segments(path):
    with wave.open(path, "rb") as wav:
        rate = wav.getframerate()
        samples = array.array("h", wav.readframes(wav.getnframes()))
    frame = rate * FRAME_MS // 1000
    loud = [max(abs(x) for x in samples[i : i + frame]) >= SILENT for i in range(0, len(samples) - frame, frame)]
    # runs of (is_loud, frames)
    runs = []
    for value in loud:
        if runs and runs[-1][0] == value:
            runs[-1][1] += 1
        else:
            runs.append([value, 1])
    turns, current, t = [], None, 0.0
    for is_loud, frames in runs:
        seconds = frames * FRAME_MS / 1000
        if is_loud:
            if current is None:
                current = {"start": t, "end": t, "pauses": []}
            current["end"] = t + seconds
        elif current is not None:
            if seconds >= TURN_GAP_S:
                turns.append(current)
                current = None
            else:
                current["pauses"].append(seconds)
        t += seconds
    if current:
        turns.append(current)
    return turns


for path in sys.argv[1:]:
    print(path)
    for index, turn in enumerate(segments(path)):
        length = turn["end"] - turn["start"]
        longest = max(turn["pauses"], default=0)
        label = "welcome" if index == 0 else f"reply {index}"
        print(f"  {label:8} {length:5.2f}s of speech, longest pause inside {longest:.2f}s")
