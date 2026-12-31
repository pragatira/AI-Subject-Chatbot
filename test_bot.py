"""Checks reading, retrieval and chat memory with a stand-in model (no key needed)."""
import hashlib
import re

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import bot


def embed(texts):
    out = []
    for text in texts:
        v = [0.001] * 64
        for word in re.findall(r"[a-z]+", text.lower()):
            v[hashlib.md5(word.encode()).digest()[0] % 64] += 1
        out.append(v)
    return out


seen = []
llm = RunnableLambda(lambda p: seen.append(p.to_messages()) or AIMessage(content="ok"))
tutor = bot.Tutor(llm, embed)
assert "Bayesian Networks" in tutor.syllabus and "Dockers" in tutor.syllabus
history = [{"role": "user", "content": "what is bfs"}, {"role": "assistant", "content": "..."}]
assert tutor.answer("give example", history) == "ok"
assert "SYLLABUS" in seen[0][0].content and seen[0][-1].content == "give example"
assert seen[0][1].content == "what is bfs"
print("All tests passed.")
