# Project memory index: ha-ukrainian-stt

Read this index from the top. A line with no link is the full rule.

- Run Python only through `uv run`, from the repository root.
- The project follows the structure of [ha-holos-tts](https://github.com/ALERTua/ha-holos-tts). When a part exists in both projects (the settings, the worker, the Dockerfile, the CI), keep the same names and the same behavior.
- The server runs on Linux in a container, and the tests also run on Windows. Give each `/proc` or `/sys` path a module constant that a test can point to a temporary file, for example `config.CGROUP_CPU_MAX`.
- Do not change production code to make a test pass. Put the difference into the test code.
- Fix a type error instead of a `# ty: ignore` comment. An ignore that stays must give its reason on the same line.
- [Models and accuracy](models.md) — before you change or add a model, give the user a choice of models, or change a model revision, the features, the voice detector, the cut of long speech or the beam search, read this file.
- [Worker process](worker.md) — before you change the worker process, the lock, the warm-up, the idle unload or a cancel path, read this file.
- [Memory and speed](memory-and-speed.md) — before you measure or change the memory or the speed of the server, read this file.
- [Containers](containers.md) — before you build or run an image, or change the Dockerfile, `.dockerignore`, the data folder or the container recipes of the justfile, read this file.
- [Tooling](tooling.md) — before you change the dependencies, pre-commit, CI, ty, coverage or the pytest configuration, read this file.
- [Home Assistant](home-assistant.md) — before you change an endpoint, or test the server with Home Assistant, read this file.
- [Releases](releases.md) — before you make a release, change the image tags, or tell a user which image tag to run, read this file.
