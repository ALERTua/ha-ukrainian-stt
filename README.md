[![Stand With Ukraine](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/banner-direct-single.svg)](https://stand-with-ukraine.pp.ua)
[![Made in Ukraine](https://img.shields.io/badge/made_in-Ukraine-ffd700.svg?labelColor=0057b7)](https://stand-with-ukraine.pp.ua)
[![Stand With Ukraine](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/badges/StandWithUkraine.svg)](https://stand-with-ukraine.pp.ua)
[![Russian Warship Go Fuck Yourself](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/badges/RussianWarship.svg)](https://stand-with-ukraine.pp.ua)

# ha-ukrainian-stt

A speech-to-text server for Home Assistant that understands Ukrainian. It runs the [w2v-bert-v6](https://huggingface.co/speech-uk/w2v-bert-v6) model of [Yehor Smoliakov](https://huggingface.co/Yehor) (speech-uk) in one container.

The server gives two interfaces:

- The Wyoming protocol. The Wyoming integration of Home Assistant uses it, so no custom integration is necessary.
- An OpenAI-compatible transcription API, for integrations that send a sound file.

If you run the older containers stt-ukrainian-api and stt_ukrainian_docker, read [Moving from the two STT containers](docs/migrating-from-the-two-containers.md).

###### [Цей документ українською](https://github-com.translate.goog/ALERTua/ha-ukrainian-stt/blob/main/README.md?_x_tr_sl=en&_x_tr_tl=uk&_x_tr_hl=en&_x_tr_pto=wapp)

## Quick start

1. Copy [docker-compose.yml](docker-compose.yml) and [.env.example](.env.example) into a new folder.
2. Rename `.env.example` to `.env` and change the values that you need.
3. Create the data folder: `mkdir data`. If Docker creates it, the folder belongs to root, and the container user cannot write the models into it.
4. Run `docker compose up -d`.

The first start downloads the models into `./data`: about 1.2 GB for the CPU image and about 1.8 GB for the CUDA image. The log shows "Models are loaded in advance" when the models are in memory.

For an NVIDIA GPU, use the image tag `latest-cuda` and uncomment the `deploy` block in `docker-compose.yml`.

| Tag | What it is |
|---|---|
| `latest`, `latest-cuda` | The newest release. |
| `1`, `1.2`, `1.2.3`, and the same with `-cuda` | A release line or one exact release. |
| `edge`, `edge-cuda` | The newest commit of `main`. It can break at any time. |

## Home Assistant

### Wyoming integration

1. In Home Assistant, go to Settings > Devices & services > Add integration > Wyoming Protocol.
2. Enter the host of the server and the port `10200`.
3. In Settings > Voice assistants, open your assistant, and choose `ukrainian-stt` for "Speech-to-text".

The language that you choose there does not change the result, because the model hears the language itself.

### Integrations for the OpenAI API

- [OpenAI Whisper Cloud](https://github.com/fabio-garavini/ha-openai-whisper-stt-api): choose the custom provider, and enter `http://<host>:8000/v1/audio/transcriptions`.
- [Local OpenAI STT](https://github.com/NickM-27/hass_local_openai_stt): enter `http://<host>:8000/v1`.
- LiteLLM, which is built into Home Assistant: enter `http://<host>:8000`. Then add speech-to-text to the new entry, and choose the model `w2v-bert-v6`. This needs Home Assistant 2026.11 or newer.

The server needs no API key and accepts any model name.

## API

### `POST /v1/audio/transcriptions`

| Field | Description |
|---|---|
| `file` | A sound or video file in any format that FFmpeg reads. The length has no limit. |
| `response_format` | `json` (default), `text` or `srt`. |

The server accepts the other fields of the OpenAI API, for example `model`, `language` and `prompt`, and ignores them.

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions -F file=@speech.wav -F response_format=text
```

A recording without speech gives an empty text.

### Other addresses

| Address | What it does |
|---|---|
| `GET /v1/models` | Lists the model. |
| `POST /v1/warmup` | Starts to load the models in the background and returns at once. |
| `GET /health` | Tells the state of the server, the loaded models and the memory of the model process. |
| `/web/` | The web page, when `WEB_UI=1`. A browser gives the microphone only to a page on `localhost` or with HTTPS. |

## Configuration

Set a variable in the file `.env`. When the server cannot use a value, it stops at start, and the log tells the reason. The file [.env.example](.env.example) explains each setting in plain words.

| Variable | Default | What it does |
|---|---|---|
| `HTTP_PORT` | `8000` | Port of the OpenAI-compatible API on the host. `0` turns the API off when you run the image without docker-compose.yml. |
| `WYOMING_PORT` | `10200` | Port of the Wyoming server on the host. `0` turns the server off when you run the image without docker-compose.yml. |
| `HTTP_HOST`, `WYOMING_HOST` | `0.0.0.0` | Network address that each server listens on. Keep it in a container. |
| `WEB_UI` | `0` | `1` adds the web page. The page has no password. |
| `DEVICE` | `cpu` | `cpu` or `cuda`. Each image sets it. Choose the image instead. |
| `PRELOAD` | `1` | `0` loads the models at the first request. |
| `UNLOAD_AFTER_SECONDS` | `0` | Seconds without requests, after which the server frees the memory of the models. `0` never frees it. |
| `THREADS` | `0` | CPU threads. `0` uses the CPU limit or the pinned cores of the container, else all cores. |
| `LOG_LEVEL` | `INFO` | `INFO` writes the text of each recording into the log. `WARNING` keeps the texts out. |
| `PUID`, `PGID` | `1000` | User and group of the container. Only docker-compose.yml reads them. |
| `HF_TOKEN` | empty | Hugging Face token. The models are public, so set it only when Hugging Face limits the download. |
| `UV_OVERRIDE`, `UV_EXTRA_INDEX_URL` | empty | Other package versions. See "Overriding packages". |

Inside the container, the servers keep the ports 8000 and 10200.

### Hugging Face token

Docker shows the value of `HF_TOKEN` to anyone who can run `docker inspect`. To keep the token out of the variables, put it into the file `hf_token.txt`, and uncomment the two `secrets` blocks and the line `HF_TOKEN_PATH` in docker-compose.yml.

### Overriding packages

Some GPUs need another build of PyTorch, for example a GTX 10xx card. Copy [user_requirements.txt.example](user_requirements.txt.example) to `./data/user_requirements.txt`, uncomment the section for your GPU, and set `UV_OVERRIDE=/data/user_requirements.txt`. The next start installs the packages into `/data/venv`, which takes several minutes. Later starts install nothing.

## Memory and speed

This table gives the memory of the whole server without the web page, on an Intel Core i9-13900HX and a GeForce RTX 4090 Laptop GPU:

| State of the server | RAM, CPU image | RAM, CUDA image | GPU memory, CUDA image |
|---|---|---|---|
| The models are loaded, no request | 1.4 GB | 2.2 GB | 1.5 GB |
| Highest use with a recording of 25 s | 1.9 GB | 2.3 GB | 1.6 GB |
| Highest use with a recording of 11.5 minutes | 2.3 GB | 2.5 GB | 2.2 GB |
| After `UNLOAD_AFTER_SECONDS` without requests | 0.3 GB | 1.8 GB | 0.3 GB |

A GPU without bfloat16, for example a GTX 10xx card, runs the model in float32 and needs more GPU memory.

This table gives the time from the request to the text, as the median of five requests:

| Length of the recording | Intel Core i9-13900HX, all cores | Intel N100, 3 of 4 cores |
|---|---|---|
| 3 s | 0.5 s | 5 s |
| 10 s | 1 s | 12 s |
| 25 s | 2.3 s | 25 s |

The computer with the N100 also ran other services during the measurement. On a GeForce RTX 4090 Laptop GPU, a recording of 15 s takes about 0.4 s.

## How it works

1. A voice detector finds the speech. The server does not recognize silence, music and noise. It cuts speech of 30 seconds or longer at the quietest place.
2. The acoustic model gives scores for word pieces. The CPU image runs the int8 model in ONNX Runtime, and the CUDA image runs the full model in PyTorch.
3. A beam search chooses the words with the help of a language model from Wikipedia.

## Better models

New speech models come out often. When the author of this repository finds a better speech-to-text model for Ukrainian, this server will move to it.

If you know a model that can be better, [start a discussion](https://github.com/ALERTua/ha-ukrainian-stt/discussions/new?category=ideas).

## Development

Run `just help` to see the recipes. `just install` installs the packages, `just test` runs the tests, and `just build` and `just run` start a local container in [wslc](https://github.com/MicrosoftDocs/WSL/blob/main/WSL/wsl-container.md).

## Credits

This server only connects the work of other people to Home Assistant. Most of all, thank you to **Yehor Smoliakov** ([egorsmkv](https://github.com/egorsmkv)) and speech-uk for the models.

| Part | Project | License |
|---|---|---|
| Acoustic model, decoder | [w2v-bert-v6](https://huggingface.co/speech-uk/w2v-bert-v6) | Apache-2.0 |
| Language model | `lm-wiki` of the same repository, from Wikipedia text | CC BY-SA 4.0 |
| Voice detector | [frame-vad-marblenet-v2.0-ft-uk-ru-en](https://huggingface.co/speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en), from the model of NVIDIA | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| Beam search | [flashctc](https://github.com/BitingSnakes/flashctc), [KenLM](https://github.com/kpu/kenlm) | see the projects |
| Home Assistant protocol | [Wyoming](https://github.com/OHF-Voice/wyoming) | MIT |

This project uses the GPL-3.0 license. `src/ukrainian_stt/decoder.py` holds code under the [Apache-2.0](LICENSES/Apache-2.0.txt) license.
