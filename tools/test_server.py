"""End-to-end checks of the OpenAI-compatible server with the official `openai`
Python client. Start the server first:

    cargo run --release -- serve --addr 127.0.0.1:8000
    .venv/bin/python tools/test_server.py

Each check prints what it sent and got back, and asserts the property it is
testing. Greedy (temperature 0) is used wherever outputs are compared, so the
same request must give the same text.
"""

import time

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
PROMPT = 'def is_palindrome(s: str) -> bool:\n    """Return True if s reads the same forwards and backwards."""\n'


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}: {name}")
    assert cond, name


print("1. /v1/models")
models = client.models.list()
print("  ", [m.id for m in models.data])
check("lists Maincoder-1B", any(m.id == "Maincoder-1B" for m in models.data))

print("2. /v1/completions, non-streaming, greedy, stop sequences")
t0 = time.time()
r = client.completions.create(model="Maincoder-1B", prompt=PROMPT, max_tokens=64, temperature=0, stop=["\ndef", "\nclass"])
text = r.choices[0].text
print(f"   ({time.time() - t0:.1f}s, finish={r.choices[0].finish_reason}, usage={r.usage})")
print("   " + (PROMPT + text).replace("\n", "\n   "))
check("returns text", len(text) > 0)
check("stop sequence not included", "\ndef" not in text and "\nclass" not in text)
check("usage counts tokens", r.usage.completion_tokens > 0 and r.usage.prompt_tokens > 0)

print("3. /v1/completions, streaming gives the same text as non-streaming")
pieces = []
for chunk in client.completions.create(
    model="Maincoder-1B", prompt=PROMPT, max_tokens=64, temperature=0, stop=["\ndef", "\nclass"], stream=True
):
    pieces.append(chunk.choices[0].text)
streamed = "".join(pieces)
print(f"   {len(pieces)} chunks")
check("streamed == non-streamed", streamed == text)
check("arrived in several chunks", len(pieces) > 3)

print("4. max_tokens is respected and reported as finish_reason=length")
r = client.completions.create(model="Maincoder-1B", prompt=PROMPT, max_tokens=5, temperature=0)
print(f"   text={r.choices[0].text!r} finish={r.choices[0].finish_reason}")
check("5 tokens", r.usage.completion_tokens == 5)
check("finish_reason length", r.choices[0].finish_reason == "length")

print("5. /v1/chat/completions, non-streaming")
msgs = [{"role": "user", "content": "Write a Python one-liner that reverses a string s."}]
r = client.chat.completions.create(model="Maincoder-1B", messages=msgs, max_tokens=80, temperature=0)
reply = r.choices[0].message.content
print(f"   finish={r.choices[0].finish_reason} usage={r.usage}")
print("   " + reply.replace("\n", "\n   "))
check("assistant reply", r.choices[0].message.role == "assistant" and len(reply) > 0)

print("6. /v1/chat/completions, streaming matches non-streaming")
pieces = []
for chunk in client.chat.completions.create(model="Maincoder-1B", messages=msgs, max_tokens=80, temperature=0, stream=True):
    if chunk.choices and chunk.choices[0].delta.content:
        pieces.append(chunk.choices[0].delta.content)
check("streamed == non-streamed", "".join(pieces) == reply)

print("7. sampling with a seed is reproducible")
kw = dict(model="Maincoder-1B", prompt=PROMPT, max_tokens=24, temperature=0.8, top_p=0.95, seed=1234)
a = client.completions.create(**kw).choices[0].text
b = client.completions.create(**kw).choices[0].text
print(f"   {a!r}")
check("same seed, same text", a == b)

print("8. bad requests get a 400")
try:
    client.completions.create(model="Maincoder-1B", prompt=PROMPT, max_tokens=5, top_p=0)
    check("rejected top_p=0", False)
except Exception as e:  # openai.BadRequestError
    print(f"   {type(e).__name__}: {e}")
    check("rejected top_p=0", "400" in str(e) or "BadRequest" in type(e).__name__)

print("all checks passed")
