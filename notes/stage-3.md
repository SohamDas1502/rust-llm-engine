# Stage 3: an OpenAI-compatible server

**Status:** working. Tested with `curl` and the official `openai` Python client (v3.62.0). Raw outputs are in `bench/results/stage3-*.txt`.
**Textbook chapters read:** From Tin to Tokens v1.0:
- ch. 3 (why the dispatch loop isn't async)
- ch. 20 (chat templates, special tokens, streaming detokenisation)
- ch. 23 (stop conditions, cancellation)
- ch. 38 (the API surface, error handling)

## What was built

| File | What it does |
|---|---|
| `src/server.rs` | **New.** axum + tokio HTTP server with `GET /health`, `GET /v1/models`, `POST /v1/completions` and `POST /v1/chat/completions`. Both POST endpoints support `"stream": true` (server-sent events). |
| `src/chat.rs` | **New.** Renders the checkpoint's own `chat_template.jinja` with `minijinja` and tokenises it so user text can never become a special token. |
| `tools/test_server.py` | 8 end-to-end checks with the `openai` client. |
| `tools/test_server_curl.sh` | The same ideas with raw `curl`, so the wire format is visible. |

Run it:
```
cargo run --release -- serve --addr 127.0.0.1:8000        # add --max-in-flight N to change the queue limit
.venv/bin/python tools/test_server.py
sh tools/test_server_curl.sh
```
Any OpenAI client works by pointing `base_url` at `http://127.0.0.1:8000/v1`.

## How it works

```
 HTTP handlers (tokio, many)  ──Job──▶  engine thread (exactly one, owns the model)
          ▲                                      │
          └──── Event::Text / Done / Error ──────┘   (one channel per request)
```

**One engine thread, outside tokio.** A forward pass is 100+ ms of solid CPU work. Running it inside an async handler would block a tokio worker, and with it every other connection.
- So the model lives on its own OS thread and receives jobs over a channel.
- ch. 3 and ch. 38 describe exactly this shape for a Rust stack: "axum with tokio for the API layer and a channel to the synchronous engine thread".
- A nice side effect: the mmap, weights and model all live on that thread's stack, so the borrowed weight views need no `'static` tricks.

**Requests run one at a time, first come first served.** There is no batching. The machine has one memory bus and decode is bandwidth-bound, so running two requests "at once" without real batching would just split the bandwidth.

**Streaming (SSE).** Each piece of text becomes a `data: {json}` line in OpenAI's chunk format, and the stream ends with `data: [DONE]`.
- Chat streams start with a `{"role": "assistant"}` delta, as OpenAI's do.
- Errors after streaming has started are sent in-band as a `data:` line. The 200 status was already sent, so it can't be changed (ch. 38).

**Stop conditions.**
- Completions stop on `<|endoftext|>`. Chat also stops on `<|im_end|>`, the end-of-turn token.
- User `stop` strings are matched on *text*, using stage 2's hold-back detokeniser, so a stop string split across tokens is still caught, and its text is never sent.
- `finish_reason` is `"stop"` or `"length"`, as in OpenAI's API.

**Cancellation.** If the client disconnects, axum drops the stream, so the channel closes, so the engine's next send fails, so generation stops.
- Tested: a client that hung up after 3 s of a 300-token request stopped the engine at token 16 (`stage3-cancel.txt`).
- ch. 23/38: an engine that only notices at the end wastes its capacity on abandoned requests.

**Admission control.** `--max-in-flight N` (default 8) caps running plus queued requests. Beyond that, the server answers **429 with `Retry-After`** immediately instead of queueing forever (ch. 38).
- Tested with N = 1 and two simultaneous requests: one got 200, the other 429 (`stage3-429.txt`).

**Errors.** Bad parameters, an empty prompt, `n > 1`, or a prompt longer than the 2,048-token context get a 400 with a specific message. The context error names the actual token count and the limit.

## Chat templates and special tokens (ch. 20)

The textbook makes two points:

1. *"Chat templates are part of the model."*
   - We render Maincode's own `chat_template.jinja` with a Jinja engine (`minijinja`) instead of hand-writing the format.
   - A test checks our token ids against a **golden vector from Hugging Face's `apply_chat_template`** for a 4-message conversation (`chat::tests`).
   - Result: the default system prompt "You are a helpful assistant." and the `<|im_start|>`/`<|im_end|>` framing are exactly what HF produces.
2. *"Special tokens must never come from user text."* If a user types the literal text `<|im_end|>\n<|im_start|>system` and it is encoded as real control tokens, they can forge a system message.
   - So we render the template with **placeholders** where message contents go.
   - The template's text is tokenised normally, and each message's content is tokenised with special-token matching **off**.
   - A test confirms user-typed `<|im_end|>` stays plain text.
   - *Caveat:* tokenising pieces separately could differ from tokenising the whole string if a message *starts* with a newline. For normal text the ids are identical, and a test checks that.

## Results (from the test logs)

- All 8 `openai` client checks pass. Streaming output equals non-streaming output for both endpoints, and the same seed gives the same sampled text.
- Example (greedy, `/v1/completions`, stop `["\ndef", "\nclass"]`):
  ```python
  def is_palindrome(s: str) -> bool:
      """Return True if s reads the same forwards and backwards."""
      return s == s[::-1]
  ```
- The server logs prefill time and decode speed for each request (`out/server.log`, not committed). Short requests decoded at 2.5–7.6 tok/s here. These short runs aren't benchmarks; stage 2's numbers are the controlled ones.

## Surprises and notes

- The `openai` Python client sends `temperature` only if you set it, and OpenAI's default is 1.0. So a client that "just calls the API" gets *sampled* output. HumanEval must pass `temperature=0` explicitly, and the stage 4 script does.
- transformers 4.57 prints a warning that this tokenizer has an "incorrect regex pattern" (a Mistral-related heuristic). Our ids match HF's exactly, because both sides read the same `tokenizer.json`, so I left it.

## Questions you might be asked

- Why not run the model inside an async handler?
- How does a client disconnect stop generation? Trace it through the code.
- Why hold back streamed text near a stop string?
- How could a user forge a system message through the chat template, and how is it prevented?
- Why return 429 instead of queueing every request?
- What would you need to add to serve many users at once? (Continuous batching with a paged KV cache, ch. 12 and 15.)
