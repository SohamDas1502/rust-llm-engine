#!/bin/sh
# Raw HTTP checks of the server with curl, so the wire format is visible.
# Start the server first: cargo run --release -- serve --addr 127.0.0.1:8000
URL=${URL:-http://127.0.0.1:8000}
set -x
curl -s $URL/health; echo
curl -s $URL/v1/models; echo

# Non-streaming completion
curl -s $URL/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "Maincoder-1B",
  "prompt": "def add(a, b):\n",
  "max_tokens": 24, "temperature": 0, "stop": ["\ndef"]
}'; echo

# Streaming completion: server-sent events, one "data:" line per chunk, then [DONE]
curl -sN $URL/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "Maincoder-1B",
  "prompt": "def add(a, b):\n",
  "max_tokens": 12, "temperature": 0, "stream": true
}'; echo

# Streaming chat completion
curl -sN $URL/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Maincoder-1B",
  "messages": [{"role": "user", "content": "Say hi in Python."}],
  "max_tokens": 16, "temperature": 0, "stream": true
}'; echo

# A bad request
curl -s $URL/v1/completions -H 'Content-Type: application/json' -d '{"prompt": "x", "top_p": 0}'; echo
