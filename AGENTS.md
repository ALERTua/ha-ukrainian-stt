# AGENTS.md

Guidance for AI coding agents in this repository. Make small changes, make sure that each claim agrees with the code, and obey the boundaries at the end.

## Project memory

The traps and the decisions with their reasons are in the project memory. Before you start a task, read this file: [.claude/memory/MEMORY.md](.claude/memory/MEMORY.md).

## Project overview

ha-ukrainian-stt is a speech-to-text server for Home Assistant. It runs the [w2v-bert-v6](https://huggingface.co/speech-uk/w2v-bert-v6) model of Yehor Smoliakov (speech-uk) in one container. The model knows Ukrainian, Russian and English. The server gives two interfaces:

- a Wyoming server (port 10200) for the Wyoming integration of Home Assistant;
- an OpenAI-compatible transcription API (port 8000) for the integrations that send a sound file.

A recording goes through three steps: a voice detector finds the speech, the acoustic model gives scores for word pieces, and a beam search with a language model makes the words. See `README.md` for the user view: the configuration, the API and the measured memory and speed.

## Repository layout

| Path | What it holds |
|---|---|
| `src/ukrainian_stt/__main__.py` | starts the HTTP API and the Wyoming server in one process |
| `src/ukrainian_stt/config.py` | `Settings`, read from environment variables |
| `src/ukrainian_stt/transcriber.py` | the main-process side of the worker: lock, warm-up, idle unload, cancel safety |
| `src/ukrainian_stt/worker.py`, `worker_entry.py` | the worker process that holds the three models |
| `src/ukrainian_stt/features.py` | the NumPy features of both neural models |
| `src/ukrainian_stt/detector.py` | the voice detector and the cut of long speech |
| `src/ukrainian_stt/acoustic.py`, `sessions.py` | w2v-bert-v6: int8 in ONNX Runtime on the CPU, the full model in PyTorch on a GPU |
| `src/ukrainian_stt/decoder.py` | the beam search with the language model |
| `src/ukrainian_stt/audio.py` | reads a sound or video file with PyAV |
| `src/ukrainian_stt/transcript.py` | words with times, text and subtitles |
| `src/ukrainian_stt/openai_api.py`, `wyoming_server.py`, `web_ui.py` | the two interfaces and the web page |
| `src/ukrainian_stt/memory.py` | glibc heap settings for the model loads |
| `src/ukrainian_stt/log.py` | the log setup of both processes |
| `tests/` | pytest suite; `fake_worker.py` holds the fake worker processes |
| `Dockerfile` | targets `cpu` (default) and `cuda` |
| `justfile` | the task runner |

## Commands

The project uses [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just). Run each command from the repository root. Run Python only through `uv run`.

- `just install`: after a clone, and after a change of the dependencies.
- `just lint`: after each code change. It formats, fixes the lint findings and runs ty.
- `just test`: after each change.
- `just cov`: when you add or change tests. CI fails when the total coverage is below 85 %.
- `just pre`: before you finish a change. It runs all pre-commit hooks.
- `just build`, `just run`, `just stop`, `just logs`, `just health`, `just transcribe <file>`: to see the server work in a local container. `just run` reads `.env`. `just help` lists all recipes.

## Code style

- Python 3.14 (`requires-python = "==3.14.*"`). The Dockerfile uses the same version.
- Ruff with its default rules and line length 120. Prefer a narrow `# noqa: RULE - reason` over a new global ignore.
- ty checks `src` only. Fix a type error instead of an ignore comment.
- A docstring has one to three lines, and a comment has one line that states a constraint. Write only English in the code, the comments and the commit messages.
- A comment, a docstring or a name never refers to a plan, an issue number or a review round. It states the rule itself.
- The main process never imports ONNX Runtime, PyTorch, flashctc or kenlm. Only the worker modules do.

## Testing

- The tests run on Windows and on Linux. They use fake worker processes and stand-ins, not the real models.
- Do not change production code to make a test pass. Put the difference into the test code.
- A spawned fake worker must live in `tests/fake_worker.py`. A target in a test module makes the child process import the whole test module.

## Agent boundaries

- Ask the user before you change an invariant of the project memory, a model, a model revision or a default value.
- Never run a git command that changes the repository (`add`, `commit`, `push`, `reset`, `checkout`, `stash`, `restore`) unless the user asks for it.
- Do not change a production Home Assistant.
