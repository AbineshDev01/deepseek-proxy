# deepseek-proxy

A single Rust binary that exposes an **OpenAI-compatible API** (`/v1/chat/completions`, `/v1/models`) on top of the
**chat.deepseek.com web app**. Point any OpenAI client at it and use your DeepSeek web account instead of a paid API key.

> **Unofficial.** This reverse-engineers a private web API. It can break whenever DeepSeek changes it, and it may
> violate DeepSeek's Terms of Service. Use your own account, at your own risk. Not affiliated with DeepSeek.

## Features

- OpenAI-compatible chat completions, streaming (SSE) and non-streaming.
- Thinking mode with `reasoning_content`, and web search mode.
- **Tool / function calling**, so coding agents (e.g. OpenCode) can read files, edit files and run commands.
- Stateless: every request opens its own DeepSeek chat and deletes it afterwards, even when the client disconnects.
- Native proof-of-work solver (no browser, no WASM runtime). Single binary, rustls, no OpenSSL.

## Build

```bash
cargo build --release
# binary: target/release/deepseek-proxy
```

Requires a recent stable Rust toolchain (edition 2024).

## Run

Log in with a password:

```bash
./deepseek-proxy --email you@example.com --password 'your-password'
```

Or, for accounts that sign in with Google/Apple (no password), or that hit a captcha/SMS check, use the token from a
logged-in browser session. Open chat.deepseek.com, then DevTools → Application → Local Storage →
`chat.deepseek.com` → `userToken`:

```bash
./deepseek-proxy --token '<userToken>'
```

| Option | Env var | Default | Meaning |
|---|---|---|---|
| `-p, --port` | `PORT` | `8080` | Port to listen on |
| `--host` | `HOST` | `127.0.0.1` | Address to bind |
| `--email` / `--password` | `DEEPSEEK_EMAIL` / `DEEPSEEK_PASSWORD` | – | Password login (re-logs in on a 401) |
| `--token` | `DEEPSEEK_TOKEN` | – | Existing `userToken` (cannot be refreshed) |

Prefer the environment variables over flags for credentials, since command-line arguments are visible to other local
users in the process list.

## Security

- **There is no API key on the proxy itself.** Anyone who can reach the port can use your DeepSeek account. It binds
  to `127.0.0.1` by default; if you change `--host`, put your own authentication in front of it.
- Everything you send goes to DeepSeek's servers, including file contents an agent reads.
- Treat the token like a password. Never commit it.

## Models

| Model | Thinking | Search |
|---|---|---|
| `deepseek-chat` | off (default) | off |
| `deepseek-chat-search` | off (default) | on |
| `deepseek-reasoner` | on | off |
| `deepseek-reasoner-search` | on | on |

The `-reasoner` names exist for clients that cannot send per-request options. For other clients, turn thinking on
with any of these request fields (a request-level setting overrides the model default):

```json
{ "reasoning_effort": "high" }
{ "thinking": { "type": "enabled" } }
{ "reasoning": { "effort": "high" } }
```

`reasoning_effort: "none"` or `thinking.type: "disabled"` turns it off. Reasoning is returned in
`reasoning_content`. `GET /v1/models` includes a `name` and `description` for each model.

Which underlying DeepSeek model answers is chosen by DeepSeek's backend; the proxy only sends the thinking and search
flags. I have not verified which model that is.

## Example

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-chat","messages":[{"role":"user","content":"Say hello."}]}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")
r = client.chat.completions.create(model="deepseek-chat", messages=[{"role": "user", "content": "Hi"}])
print(r.choices[0].message.content)
```

## Tool calling

DeepSeek's web chat has no tool API. The proxy puts your `tools` into the prompt, asks the model to answer in
DeepSeek's native markup, and converts the model's calls back into standard `tool_calls`. Earlier tool calls and
results in `messages` are replayed the same way. This works with agents such as OpenCode, but it depends on the model
following the format, so occasional malformed calls are possible. Both the DSML markup and a plain
`<tool_call>{json}</tool_call>` form are accepted.

## OpenCode

`~/.config/opencode/opencode.jsonc`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "deepseek-web": {
      "name": "DeepSeek Web (local proxy)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://localhost:8080/v1", "apiKey": "unused" },
      "compatibility": { "reasoningField": "reasoning_content", "streamUsage": false },
      "models": {
        "deepseek-chat": {
          "name": "DeepSeek Chat",
          "capabilities": { "tools": true },
          "variants": [{ "id": "thinking", "body": { "reasoning_effort": "high" } }]
        },
        "deepseek-chat-search": { "name": "DeepSeek Chat + Search", "capabilities": { "tools": true } }
      }
    }
  }
}
```

Then `opencode run -m deepseek-web/deepseek-chat "..."`. The `#thinking` variant
(`deepseek-web/deepseek-chat#thinking`) worked in my test.

## Known limitations

- **Rate limiting.** DeepSeek throttles bursts ("Messages too frequent"). The proxy returns HTTP **429** with that
  message instead of an empty reply. Agents send many requests quickly and can hit this; I added no queue or delay
  because I don't know the actual limit.
- **Tokens expire.** My `userToken`s were signed out by DeepSeek within minutes several times. I suspect rate-limit
  retries trigger it, but I have not proven the cause. Password login recovers automatically; a pasted token cannot.
- **Citation markers.** Search answers contain raw `[citation:N]` / `[reference:N]` markers, left as DeepSeek sent them.
- **No token usage.** `usage` is always zeros.
- **No images/files**, no `n > 1`, and sampling parameters (`temperature`, etc.) are ignored.
- **Streaming cut-off.** If DeepSeek's stream ends early without an error, the proxy reports a normal finish.
- **Prompt injection.** Tool results are placed in the prompt as text; a file whose contents mimic the markup could
  confuse the model.
- `opencode run --format json` exited immediately in my setup without calling the proxy; the default output works.
  I did not find the cause.

## Tests

```bash
cargo test
```

The unit tests cover the proof-of-work solver (checked against DeepSeek's own WASM), the SSE parser (including real
captured event sequences), tool-call parsing, request handling and the model list. They do not call DeepSeek.

## How it works

1. Logs in (or uses your token) and keeps it in memory.
2. Per request: creates a chat, fetches a proof-of-work challenge, solves it natively (DeepSeekHashV1, which is
   SHA3-256 with 23 Keccak rounds), then streams `/api/v0/chat/completion`.
3. Converts DeepSeek's JSON-patch SSE events into OpenAI chunks, and deletes the chat when done.
