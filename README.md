# chatshare

Ask one model what it thinks of another model's answer: "here's what model X
said about this, how about you?"

`chatshare` reads chats that your coding tools already save on this machine,
turns one into a portable Markdown **packet** (secrets redacted), and frames it as
a second-opinion prompt. Use it from the terminal (the prompt goes to your
clipboard) or as an **MCP server**, so any MCP-capable tool can pull chats itself.

It's one Python file with no dependencies (Python 3.9 or later).

| Source       | Reads from                              |
|--------------|-----------------------------------------|
| `codex`      | `~/.codex/sessions/**/rollout-*.jsonl`  |
| `claude-code`| `~/.claude/projects/*/*.jsonl`          |
| `antigravity`| `~/.gemini/antigravity/conversations/*.db` (best effort, see Notes) |

## Install

```bash
mkdir -p ~/bin && cp chatshare.py ~/bin/chatshare && chmod +x ~/bin/chatshare
```

(`~/bin` must be on your `PATH`.)

## CLI

```bash
chatshare list                      # recent chats from all tools; -s codex, -q "cache bug"
chatshare share                     # pick a chat, save a packet, copy the prompt
chatshare share --last -s codex     # the chat you just finished in Codex
chatshare share codex:01a25031      # by ref (any unique prefix)
chatshare show codex:01a25031       # read the cleaned transcript
chatshare packets                   # saved packets
chatshare get <packet-id>           # copy a saved packet's prompt again
```

**Modes** (`-m`):

- `anon` (default): "another AI model said this". Model names can bias how one model judges another.
- `named`: includes the model name, e.g. `gpt-6.2-astra`.
- `blind`: sends only your question, so the second model isn't anchored by the first answer.
  After it answers, run `chatshare reveal <packet-id>` and paste the original answer in to compare.

**Other options**

- `-t last` or `-t 3`: share a single turn instead of the whole chat.
- `--tools`: keep one-line summaries of tool calls (by default they're replaced with a count).
- `-p`: print the prompt instead of copying it.

## MCP server

Register `chatshare mcp` as a stdio server in each tool.

- **Claude Code:** `claude mcp add --scope user chatshare -- ~/bin/chatshare mcp`
- **Codex** (`~/.codex/config.toml`):
  ```toml
  [mcp_servers.chatshare]
  command = "/Users/YOU/bin/chatshare"
  args = ["mcp"]
  ```
- **Antigravity** (`~/.gemini/config/mcp_config.json`):
  ```json
  {"mcpServers": {"chatshare": {"command": "/Users/YOU/bin/chatshare", "args": ["mcp"]}}}
  ```

Then just ask: *"Grab my last Codex chat about the cache bug. What do you think?"*

The server offers these tools:

| Tool | What it does |
|---|---|
| `list_recent_chats` | Lists recent chats; filter by `source` or `query` |
| `get_chat` | Fetches a chat as a prompt (`ref`, `mode`, `turn`, `include_tools`) and saves it as a packet |
| `reveal_answer` | After a blind `get_chat`, shows the original answer |
| `list_packets` / `get_packet` | Browse and reuse saved packets |

## Packets

Packets are saved to `~/.chatshare/packets/<id>.md` (set `CHATSHARE_HOME` to move
them). Each is Markdown with frontmatter recording the source, session, model,
device, mode and how many secrets were redacted, which builds up a log of how
different models answered the same questions.

Storage sits behind a small `put`/`get`/`list` class (`FolderStore`). Syncing
across machines can be added later without touching anything else.

## Notes

- Antigravity support is best effort. Its chats are SQLite databases of
  undocumented protobuf records, and the field layout was worked out from one chat
  (December 2026), so an Antigravity update could break it. chatshare opens
  those databases with writes disabled.
- Text the tool injects into the chat is stripped, so only your actual question
  remains. That covers system reminders, environment info, AGENTS.md text and
  slash-command wrappers.
- Redaction catches common key formats and `SECRET=`/`TOKEN=`/`PASSWORD=`-style
  assignments, not everything. Skim a packet before you paste it anywhere sensitive.
- Very long chats are trimmed: the earliest turns are dropped first (`--max-chars`).
