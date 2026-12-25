# https://github.com/casey/just
set dotenv-load

[windows]
set shell := ["powershell.exe", "-NoLogo", "-Command"]

[unix]
set shell := ["pwsh", "-NoLogo", "-Command"]

image := "ukrainian-stt"
container := "ukrainian-stt"
# The models stay here between containers. It is the data folder of the older STT projects, next to this repository
data := env("STT_DATA_DIR", replace(parent_directory(justfile_directory()), "\\", "/") + "/stt_data")
# the same variables as in .env; the file .env passes the other variables into the container
http_port := env("HTTP_PORT", "8000")
wyoming_port := env("WYOMING_PORT", "10200")
puid := env("PUID", "1000")
pgid := env("PGID", "1000")
url := "http://127.0.0.1:" + http_port

# Install the dependencies and all dependency groups into .venv
install:
    uv sync --all-groups

# Update the dependencies in uv.lock to the newest versions and install them
upgrade:
    uv sync --all-groups --upgrade

# Format the code, fix the lint findings that ruff can fix, and check the types with ty
lint:
    uv run ruff format .
    uv run ruff check --fix
    uv run ty check

# Run all pre-commit hooks on all files
pre:
    uv run pre-commit run --all-files

# Update the hook versions in .pre-commit-config.yaml
pre-update:
    uv run pre-commit autoupdate

# Run all tests
test:
    uv run pytest

# Run all tests with the coverage report. CI fails below 85 %
cov:
    uv run pytest --cov=ukrainian_stt --cov-report=term-missing --cov-fail-under=85

# Build the CPU image with wslc
build:
    wslc build --pull -t {{image}}:cpu .

# Build the NVIDIA GPU image with wslc
build-cuda:
    wslc build --pull -t {{image}}:cuda --target cuda .

# Start the CPU image in the background. The file .env sets the server variables when it exists
run: _data (_run "cpu" "")

# Start the GPU image in the background
run-cuda: _data (_run "cuda" "--gpus all")

# The container user cannot create the folder on the host, so it must exist before the start
_data:
    New-Item -ItemType Directory -Force '{{data}}' | Out-Null

# The ports inside the container stay 8000 and 10200, as in docker-compose.yml
_run tag gpus:
    $envFile = if (Test-Path .env) { @('--env-file', '.env') } else { @() }; \
    wslc run -d --name {{container}} {{gpus}} @envFile -u {{puid}}:{{pgid}} \
        -e HTTP_PORT=8000 -e WYOMING_PORT=10200 \
        -p {{http_port}}:8000 -p {{wyoming_port}}:10200 \
        -v '{{data}}:/data' \
        {{image}}:{{tag}}

# Stop and remove the container. The data folder with the models stays
stop:
    wslc rm -f {{container}}

# Build the CPU image and start it again
restart: build stop run

# Build the GPU image and start it again
restart-cuda: build-cuda stop run-cuda

# Follow the log of the running container
logs:
    wslc logs -f {{container}}

# A shell inside the running container
shell:
    wslc exec -it {{container}} bash

# Memory of each process in the container (the page cache is not counted)
rss:
    wslc exec {{container}} sh -c "grep -H VmRSS /proc/[0-9]*/status"

# Show which models are in memory and the memory of the model process
health:
    Invoke-RestMethod {{url}}/health | ConvertTo-Json

# Start to load the models in the background
warmup:
    Invoke-RestMethod -Method Post {{url}}/v1/warmup | ConvertTo-Json

# Print the text of the sound file FILE. FORMAT is text, json or srt. Example: just transcribe speech.mp3
transcribe $FILE $FORMAT="text":
    [Console]::OutputEncoding = [Text.Encoding]::UTF8; \
    curl.exe -sS --fail-with-body -F "file=@$env:FILE" -F "response_format=$env:FORMAT" {{url}}/v1/audio/transcriptions

# Show available commands
help:
    @just --list
