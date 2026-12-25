---
name: containers
description: Read this file before you build or run an image, or change the Dockerfile, .dockerignore, the data folder or the container recipes of the justfile.
metadata:
  type: project
---

- The Dockerfile has two final targets: `cpu`, the last stage and the default, and `cuda`.
- `.dockerignore` is a list of the allowed files. Each file that the Dockerfile copies must be on that list.
- The final stage copies the venv of `deps-cpu` or `deps-cuda`, which has the dependencies without the project. Then `uv pip install` puts the project wheel into its own small layer. A change of `src` thus does not change the big layer of the dependencies. Do not copy the venv of a stage that also has the project.
- A new run of `uv sync` in these stages must give the same files, so BuildKit can take the pushed layer from its cache. For that, uv writes no installer metadata, and one `compileall -f --invalidation-mode unchecked-hash` process writes all bytecode. Do not turn on `UV_COMPILE_BYTECODE` there.
- `HF_HOME` is `/data/.cache/huggingface`, the folder of the older stt_ukrainian_docker image, so a user keeps the downloaded models. The old container ran as root, so the new container user cannot write there until a `chown` of the data folder. Without it, the log shows `Permission denied: '/data/.cache/huggingface/hub/.locks/...'`.
- Inside the container, the servers keep the ports 8000 and 10200. `docker-compose.yml` and the justfile map `HTTP_PORT` and `WYOMING_PORT` to the host.
- The justfile runs the containers with wslc, the container command of WSL. Its data folder is `stt_data` next to the repository, or `STT_DATA_DIR`.
- Windows cannot read the model files that the Linux container wrote, because they are symlinks.
- In Git Bash, set `MSYS_NO_PATHCONV=1` for each wslc command with a container path, or Git Bash changes `/data` into a Windows path.
