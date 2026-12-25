---
name: tooling
description: Read this file before you change the dependencies, pre-commit, CI, ty, coverage or the pytest configuration.
metadata:
  type: project
---

- Python is 3.14, because `onnxruntime` and `camel-kenlm` had no wheel for 3.15 in December 2026.
- `camel-kenlm` has no wheel for Windows. Its marker in `dependencies` and in `override-dependencies` keeps it out of a Windows environment, so the tests run there with a stand-in. The import of `kenlm` stays inside `WordDecoder.load`.
- `WordScorer` replaces the private `_unigram_set` and `_char_trie` of the `LanguageModel` of flashctc, because the trie of flashctc takes 4 s to load. After an update of flashctc, make sure that both names still exist. `tests/test_decoder.py` fails when they do not.
- The extra `cuda` adds only PyTorch and transformers. ONNX Runtime stays the CPU build in both images.
- ty is in the `dev` group, so `uv.lock` holds its version. `[tool.ty.environment]` sets `python-platform = "linux"`, because the server runs on Linux. On Windows, ty types `multiprocessing.Pipe` as `PipeConnection` and reports errors that do not exist on Linux.
- Do not set `exclude-newer` in `[tool.uv]`, because it also refuses a young security fix. `cooldown` in `.github/dependabot.yml` delays the version updates and lets the security updates through at once.
- The droast hook builds droast with cargo on its first run.
- The coverage gate is 85 %. Coverage does not see the code that runs in the spawned worker process.
- Pin each GitHub action by its commit SHA, with the version in a comment. Dependabot updates the SHA. The one exception is `ALERTua/ci-workflows`, which the owner trusts. Refer to its workflows by the version tag.
- `docker-image.yml` builds the images through `docker-build.yml` of `ALERTua/ci-workflows`: on buildkit of alert-server when it answers through the tailnet, otherwise on GitHub.
- `paths-ignore` of the `pull_request` trigger looks at the whole diff of the pull request, so it does not stop a later push of only `.md` files. The job `changes` compares the push with the head before it.
