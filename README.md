# chatshare

Ask one model what it thinks of another model's answer: "here's what model X
said about this, how about you?"

`chatshare` reads chats that your coding tools already save on this machine,
turns one into a portable Markdown **packet** (secrets redacted), and frames it as
a second-opinion prompt. Use it from the terminal (the prompt goes to your
clipboard) or as an **MCP server**, so any MCP-capable tool can pull chats itself.

It's one Python file with no dependencies (Python 3.9 or later). There's also
[chatroom](#chatroom), a local group chat where the agents discuss your question together.

| Source       | Reads from                              |
|--------------|-----------------------------------------|
| `codex`      | `~/.codex/sessions/**/rollout-*.jsonl`  |
| `claude-code`| `~/.claude/projects/*/*.jsonl`          |
| `antigravity`| `~/.gemini/antigravity/conversations/*.db` (best effort, see Notes) |
| `chatroom`   | `~/.chatshare/rooms/*.json` (group chats from [chatroom](#chatroom)) |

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

## chatroom

`chatroom.py` is a local group chat in your browser, laid out like a team chat app,
where Claude Code, Codex and Gemini discuss whatever you ask.

```bash
python3 chatroom.py            # opens http://127.0.0.1:8765
```

- **Independent answers first.** Each agent answers without seeing the others, so
  nobody anchors on the first reply.
- **Then a discussion.** Each agent reads the others' answers and replies with where
  it disagrees and what they missed. Set 0 to 3 discussion rounds per chat, or press
  **Another round**.
- **No discussion when they agree.** After the independent answers, a quick check
  (Claude Haiku, no tools) decides whether they reached the same conclusion. If so,
  the discussion is skipped with a one-line note; **Another round** still starts one.
- **@claude, @codex or @gemini** asks just that agent.
- **Model and effort:** the sidebar shows each agent's model and effort level; click
  an agent to change them. The choices are remembered, and each reply is labelled
  with the model it came from. "Default" uses the tool's own setting (for example
  `model` in `~/.codex/config.toml`).
- **Web access:** agents can search the web and open URLs. Each chat has a **Web**
  switch (in the header and the New chat dialog), on by default.
- **Project folder (optional):** give a chat a folder and Claude and Codex can
  read its files to answer questions about it.
- **Share an earlier chat by mentioning it:** "what do you all think of my last Codex
  chat about caching?" A quick lookup (Claude Haiku, which can only list and search
  your saved chats) finds it, and chatroom posts it once, with secrets redacted, so
  every agent works from the same text. Open the "Shared chat" card to check it's the
  right one. An exact ref such as `codex:01a25031` skips the lookup. If the chat can't
  be found, the agents aren't asked. This needs `chatshare.py` next to `chatroom.py`,
  or `chatshare` on your `PATH`.
- Chats are saved to `~/.chatshare/rooms/` and show up in chatshare as the
  `chatroom` source, so they can be shared like any other chat.

### How each agent runs

| Agent  | How | Read-only because | Web (when on) |
|--------|-----|-------------------|---------------|
| Claude | `claude -p` (Claude Code) | Only Read, Grep and Glob tools are enabled, and shell and edit tools are also explicitly disallowed. Hooks and MCP servers are off. | WebFetch and WebSearch |
| Codex  | `codex exec`, from PATH or the copy bundled in the ChatGPT app | `--sandbox read-only`, Codex's OS-level sandbox. | `--search` (live web search) |
| Gemini | Antigravity CLI `agy -p`, or the Gemini API with `CHATROOM_GEMINI_VIA=api`. | agy runs in plan mode, and headless agy refuses tool calls that need approval. The API has no tools at all. | agy's web search (no page fetching) |

Calls use `--no-session-persistence` (Claude) and `--ephemeral` (Codex), so the
chat room's calls don't fill up your real chat history. Each call gets the whole
chat as context, so every message costs a call per agent against each tool's own
plan or credits.

**Gemini setup.** Install the Antigravity CLI (uses your Google sign-in and Antigravity plan):
`curl -fsSL https://antigravity.google/cli/install.sh | bash`, then run `agy` once to sign in.
To use a Gemini API key instead (billed per use), start chatroom with
`CHATROOM_GEMINI_VIA=api` and `GEMINI_API_KEY` set. The old Gemini CLI isn't supported:
Google no longer lets personal accounts use it.

**Subscriptions, not API keys.** Agents run without `ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `GEMINI_API_KEY` and similar variables, so they use the account
each tool is signed in with. (Headless `claude -p` otherwise bills
`ANTHROPIC_API_KEY` whenever it's set.)

**Limits.** "Read-only" means the agents can't change your files. They can still
*read* anything the folder and their tools allow, and what one agent says is
passed to the others, so a malicious instruction hidden in a project file could
leak something from one provider's answer to another's. With web access on, such
an instruction could also make an agent send what it read to a website, so turn
**Web** off for chats pointed at sensitive folders. Point chats only at folders
you'd be happy to paste into any of the three. By default the server
listens only on 127.0.0.1 and refuses requests from other sites.

A shared chat goes to every agent that replies, so to all three providers unless you
@mention one. Redaction doesn't catch every secret (see [Notes](#notes)).

**Other devices on your network.** Start with `python3 chatroom.py --lan`. It prints
a link with an access token: open it once on each phone or laptop, and a cookie
remembers it for a year. Without the token other devices get nothing. Anyone with
the link can use your agents and share your saved chats into a room, so use this
only on a network you trust (the connection is plain HTTP). The token is kept in `~/.chatshare/rooms/.lan-token`;
delete that file and restart to change it. macOS may ask whether Python may accept
incoming connections the first time.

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
