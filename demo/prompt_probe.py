"""Ask Gemini, through bolna's GeminiLLM, how it would answer each caller line with the delivery prompt on.

Prints the raw reply, tags included, a few times per line, to see whether the tags come out where they should
(and stay out where they shouldn't). Cheap: text only, no voice.

    .venv\\Scripts\\python demo\\prompt_probe.py
"""

import asyncio
import sys

from dotenv import load_dotenv

load_dotenv(".env")

from bolna.llms import GeminiLLM  # noqa: E402
from bolna.prompts import DELIVERY_PROMPT  # noqa: E402

AGENT = (
    "You are Priya, a polite loan repayment reminder agent from QuickLend calling on the phone. "
    "The customer's EMI of 8,500 rupees is due on the 15th. Remind them and offer UPI payment. "
    "Keep each reply to one or two short spoken sentences."
)
WELCOME = "Hi, this is Priya from QuickLend. Your EMI of 8,500 rupees is due on the 15th."
# Each case: the conversation so far after the welcome (history keeps replies without tags), then the caller's line.
CASES = [
    ([], "I lost my job last month. I can't pay this week."),
    ([], "I'm driving, make it quick."),
    (  # second turn of the driving call: should stay brisk
        [("user", "I'm driving, make it quick."), ("assistant", "I understand. I can send a UPI link right now.")],
        "Okay. How do I pay?",
    ),
    ([], "Okay, I'll pay by UPI. Send me the link."),  # ordinary: should stay untagged
]


async def reply(llm, earlier, line):
    messages = [
        {"role": "system", "content": f"{AGENT}\n\n{DELIVERY_PROMPT}"},
        {"role": "assistant", "content": WELCOME},
        *({"role": role, "content": content} for role, content in earlier),
        {"role": "user", "content": line},
    ]
    text = ""
    async for chunk in llm.generate_stream(messages, synthesize=False, meta_info={}):
        if isinstance(chunk.data, str):
            text += chunk.data
    return text.strip()


async def main(samples):
    llm = GeminiLLM(max_tokens=150, model="gemini-2.5-flash", temperature=0.3)
    for earlier, line in CASES:
        print(f"\nCALLER: {line}" + (f"   (after {len(earlier) // 2} earlier turn)" if earlier else ""))
        for _ in range(samples):
            print("   ", await reply(llm, earlier, line))


asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
