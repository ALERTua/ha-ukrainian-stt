---
name: home-assistant
description: Read this file before you change an endpoint, or test the server with Home Assistant.
metadata:
  type: project
---

- Four integrations can use the server. The Wyoming Protocol integration uses port 10200. LiteLLM, openai_whisper_cloud (fabio-garavini) and local_openai_stt (NickM-27) use the HTTP API.
- The setup of LiteLLM fails when `GET /v1/models` lists no model.
- openai_whisper_cloud sends the WAV while the person speaks, so both length fields of the header hold 0xFFFFFFFF. `tests/test_servers.py` has this case.
- The Wyoming integration opens a new connection for each voice command. The server starts the warm-up on `transcribe`, before the sound comes.
- LiteLLM has speech-to-text from Home Assistant 2026.11. An older test Home Assistant cannot take only its folder, because the code imports newer parts of the core.
- Test only on a test Home Assistant. Do not change a production Home Assistant. A temporary container of the newest Home Assistant release, in one container network with the server, can run all four integrations.
