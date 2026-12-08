# Natural delivery: notes

**Moments picked.**
- **Hardship:** "I lost my job last month. I can't pay this week." Today the agent answers at its brisk reminder
  pace and goes straight from "sorry" to the next step.
- **Hurry:** "I'm driving, make it quick." Today the agent keeps its full, even pace.

Both are common on collections and reminder calls. They need opposite fixes (slow down, speed up), and in both it is
the delivery that sounds wrong, not the words.

**How it works.** `conversation_config.natural_delivery` is off by default; when it is off, no code path changes.
- *Tags.* With the switch on, the prompt (`DELIVERY_PROMPT`) lets the LLM open a reply with `[soft]` or `[brisk]` and
  put `[pause]` between sentences. Most replies stay untagged.
- *Parser.* `helpers/delivery_tags.py` sits in the generation loop and splits the words from the tags. It holds back
  only a trailing `[` that might still become a tag, so a chunk can split a tag anywhere and untagged text passes
  through unchanged. History, transcripts and logs get the words only.
- *Tone* travels in the push's `meta_info`. ElevenLabs applies it as voice settings on the reply's context: speed
  x0.88 with steadier stability for soft, x1.12 for brisk. The next reply opens a new context in the agent's own
  voice.
- *Pause* reaches the synthesizer as an invisible marker that is never sent to ElevenLabs. The sentences on either
  side go as separate flushes. Once the alignment shows the first sentence has been spoken, bolna inserts 0.7 s of
  real silence. That chunk carries no text, so marks, `sync_history` and the playback estimate credit nothing
  during it. A pause the speech has already run past is dropped rather than played mid-sentence. Pauses are
  cleared on interruption.
- *Bug fixed on the way.* Web-call marks lacked `turn_id`/`response_uid`, so a barge-in on a web call never trimmed
  history (`output_handlers/default.py`).

**Results** (`demo/audio`, measured with `demo/measure_clip.py`; the LLM's words differ between runs).
- `loan_after`: 5.66 s of speech, with the 0.77 s pause after the sympathy line. `loan_before`: 6.34 s, no gap over
  0.30 s.
- `driving_after`, reply 1: 3.83 s, `[brisk]`. `driving_before`: 5.09 s.
- `loan_bargein`: the caller cuts in 0.3 s into the pause, and history keeps "I am so sorry to hear that."
  (`demo/interrupted_turn.txt`).
- The time from LLM text to first audio is unchanged (~0.3 s). Before `driving_after`'s reply 2 there is a 4.5 s wait:
  that is Gemini free-tier latency, not this change.

**Tried, and changed.**
- *ElevenLabs `<break time="0.7s"/>`.* "700ms" is silently ignored. In a one-off probe "0.7s" cost about its
  length. In bolna's flushed streaming context it made the reply 3.6–4 s longer wherever the tag went, with or
  without `optimize_streaming_latency`; I did not isolate why. It also appeared in the alignment and needed
  stripping. I replaced it with bolna-side silence.
- *`[brisk]` dropped on turn 2.* History shows replies without their tags, so Gemini lost the tone. I added "keep
  [brisk] on later replies" to the prompt; the probe then passed 12/12.

**Not solved.**
- *Tone depends on the LLM.* In the final driving run Gemini still dropped `[brisk]` on reply 2. A sticky
  hurried-caller state in code would be steadier, but that is a product call.
- *Pause placement.* Gemini sometimes puts `[pause]` after a comma rather than between sentences.
- *ElevenLabs streaming only.* Other synthesizers return no marker, so pauses are dropped and tone is ignored.
- *Monitor.* `TtsAudioMonitor` counts the intended pause as a dead-air run (600 ms or more).
- *Tuning.* The speed and pause values were tuned on one voice ("Sarah").

**AI tools, and how their output was checked.** Claude Code wrote the code and tests and ran the experiments. Each
claim was checked against a measurement:
- *Break-tag cost:* A/B ElevenLabs renders, timed.
- *Audio splits at flush boundaries:* per-message alignment printouts.
- *Pause placement:* silence detection.
- *History trim:* a live barge-in run, plus pipeline tests on both the acked-mark and playback-estimate paths.
- *Tests fail without the change:* the four files were run on a clean `master` checkout. Three fail at import and
  the web-marks pair fails its assertions.

Gemini (`demo/prompt_probe.py`) checked prompt adherence. The clips still need a human ear.

**Tests:** `.venv\Scripts\python -X utf8 -m pytest tests/test_delivery_tags.py tests/test_elevenlabs_delivery.py tests/test_natural_delivery_pipeline.py tests/test_web_marks_carry_response_ids.py`
