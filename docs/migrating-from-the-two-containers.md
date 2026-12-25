# Moving from the two STT containers to ha-ukrainian-stt

## From what to what

| You run now | You move to |
|---|---|
| [stt-ukrainian-api](https://github.com/ALERTua/stt-ukrainian-api): the API container that Home Assistant talks to. | [ha-ukrainian-stt](https://github.com/ALERTua/ha-ukrainian-stt): one container that does the work of both. |
| [stt_ukrainian_docker](https://github.com/ALERTua/stt_ukrainian_docker): the Gradio container that recognizes the speech for the API container. | |

## What you do not need to change

- The address in Home Assistant. The new server answers on the same port 8000 and at the same path `/v1/audio/transcriptions`.
- The model name, the prompt, the temperature and the API key in Home Assistant. The new server accepts any values, as the old one did.
- The data folder. The new server finds the downloaded models in the old folder. See step 3.

## What is different

- Home Assistant can also use the built-in Wyoming integration, on port 10200. Then you do not need a custom integration.
- The Gradio web page on port 7860 is gone. To get a web page where you record your voice and read the text, set `WEB_UI=1`, and open `http://<host>:8000/web/`.
- The answer to a recording without speech is an empty text. The old server answered with `-`.
- The address `/` does not lead to the web page anymore.
- The container runs as the user `PUID` (1000 by default), not as root.
- The image has all packages in it. The first start installs nothing.

## Steps

1. Stop the old containers. In the folder of the old `docker-compose.yml`, run `docker compose down`.
2. Make a new folder. Copy [docker-compose.yml](../docker-compose.yml) and [.env.example](../.env.example) of ha-ukrainian-stt into it. Rename `.env.example` to `.env`.
3. Move the old data folder (`stt_ukrainian_data` in the old example) into the new folder, and give it the name `data`. In it, delete the folders `venv` and `uv_cache`, because they hold the packages of the old container. Then give the folder to the user of the new container: `sudo chown -R 1000:1000 data`. To download the models again instead, make an empty folder: `mkdir data`.
4. Copy your settings from the old `.env` into the new `.env`. The table below tells what to do with each old setting.
5. Run `docker compose up -d`. When the models are ready, the log shows "Models are loaded in advance".
6. Make sure that the server hears you: `curl http://127.0.0.1:8000/v1/audio/transcriptions -F file=@speech.wav`.
7. When all works, delete the old folder. Then delete the old images: `docker image rm ghcr.io/alertua/stt-ukrainian-api ghcr.io/alertua/stt_ukrainian_docker`.

If you have an NVIDIA GPU, use the image tag `latest-cuda`, and remove the `#` signs of the `deploy` block in `docker-compose.yml`.

## Old settings

| Old setting | What to do |
|---|---|
| `PUID`, `PGID` | Keep them. The user must be able to write into the `data` folder. |
| `HF_TOKEN` | Keep it. |
| `UVICORN_PORT` | Rename it to `HTTP_PORT`. |
| `UVICORN_HOST` | Rename it to `HTTP_HOST`, or remove it. The default is right for Docker. |
| `UV_OVERRIDE`, `UV_EXTRA_INDEX_URL` | Keep the names, but write a new override file. Start from [user_requirements.txt.example](../user_requirements.txt.example) of ha-ukrainian-stt. |
| `CONTAINER_PREFIX`, `GRADIO_URL`, `GRADIO_PORT`, `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT`, `UV_CACHE_DIR` | Remove them. The new server does not use them. |

The [README](../README.md#configuration) lists all settings of the new server.
