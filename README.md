# SimpleSubGen

Offline, GPU-accelerated subtitle generation and translation for movie and TV libraries.

SimpleSubGen recursively scans your media folders, selects the most suitable audio track,
transcribes it with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), and writes SRT
subtitles next to the source video. When the requested subtitle language differs from the audio
language, it translates the transcript with Meta's NLLB model.

## Features

- Local transcription and language detection with Whisper
- Subtitle translation with NLLB
- Automatic audio-track ranking that favors preferred and original-language tracks
- Recursive scanning of movie and TV libraries
- Periodic rescans for newly added media
- Persistent SQLite job state and recovery after restarts
- Model reuse across queued files, with automatic release when the queue drains
- NVIDIA GPU acceleration
- Docker and local Python workflows

## Requirements

### Docker

- Docker with the Compose plugin
- An NVIDIA GPU with a compatible driver
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

### Local Python

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- FFmpeg and FFprobe available on `PATH`
- An NVIDIA GPU and a working CUDA environment

SimpleSubGen currently loads both transcription and translation models in half precision, so an
NVIDIA GPU is the supported runtime. The first processed file can take longer while the models are
downloaded.

Models are loaded lazily and their weights remain in RAM while jobs are queued.
When a file needs translation, Whisper moves to CPU memory while NLLB uses the GPU;
the next transcription restores Whisper without reading its checkpoint again.
Both models are released when the queue drains or the worker exits. Processing stays
sequential, with one active model on the GPU at a time.

## Quick start with Docker

### Use the published image

Create a directory containing the following `compose.yaml`:

```yaml
services:
  simplesubgen:
    image: kalinkadev/simplesubgen:latest
    container_name: simplesubgen
    restart: unless-stopped
    environment:
      HF_HOME: /models
      MEDIA_PATHS: /movies,/tvshows
    env_file:
      - .env
    volumes:
      - ./data:/data
      - ./models:/models
      - ${MOVIES_PATH}:/movies
      - ${TVSHOWS_PATH}:/tvshows
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

Create a `.env` file alongside it and set the host paths to your media libraries:

```dotenv
MOVIES_PATH=/path/to/movies
TVSHOWS_PATH=/path/to/tvshows

TARGET_LANGUAGES=en
PREFERRED_AUDIO_LANGUAGE=en
HF_TOKEN=
```

The media mounts must be writable because subtitles are saved beside each video. On Windows,
Docker Compose also accepts paths such as `D:/Media/Movies`.

Start the service and follow its logs:

```bash
docker compose up -d
docker compose logs -f simplesubgen
```

### Build from this repository

The included [`docker-compose.yml`](docker-compose.yml) builds the application from the current
checkout:

```bash
git clone https://github.com/Kalinka98/SimpleSubGen.git
cd SimpleSubGen
cp .env.example .env
# Edit .env before starting the service.
docker compose up -d --build
```

To stop the service without deleting its database or model cache:

```bash
docker compose down
```

## Run from source

Clone the repository and install its locked dependencies:

```bash
git clone https://github.com/Kalinka98/SimpleSubGen.git
cd SimpleSubGen
uv sync --frozen
cp .env.example .env
```

Edit `.env` before starting. For a local installation, use paths that are valid on the host and
store the database somewhere writable, for example:

```dotenv
MEDIA_PATHS=D:/Media/Movies,D:/Media/TV
DATABASE_PATH=./data/simplesubgen.db
WHISPER_DEVICE=cuda
```

Run SimpleSubGen:

```bash
uv run python main.py
```

## Configuration

SimpleSubGen reads settings from environment variables and automatically loads a local `.env`
file. Individual paths cannot contain commas because comma-separated values are split literally.

| Variable | Default | Description |
| --- | --- | --- |
| `MEDIA_PATHS` | `/movies,/tvshows` | Comma-separated media directories scanned recursively. |
| `SCANNER_INTERVAL` | `60` | Minutes between scans. A scheduled scan waits until no jobs are pending or processing. |
| `WHISPER_MODEL` | `large-v3` | faster-whisper model name or compatible local model path. |
| `WHISPER_DEVICE` | `cuda` | Device used by both Whisper and NLLB. |
| `NLLB_MODEL` | `facebook/nllb-200-distilled-600M` | Hugging Face NLLB model name or compatible local path. |
| `TRANSLATION_BATCH_SIZE` | `8` | Subtitle segments translated together. Reduce to `1` for the lowest translation GPU memory use. |
| `TARGET_LANGUAGES` | `en` | Comma-separated subtitle languages. |
| `PREFERRED_AUDIO_LANGUAGE` | `en` | Comma-separated languages favored during audio-track selection. |
| `DATABASE_PATH` | `/data/simplesubgen.db` | SQLite database used to persist job state. |
| `SUBTITLE_SUFFIX` | `ai` | Marker inserted into generated subtitle filenames. |
| `SUBTITLE_FORMAT` | `srt` | Output format. SRT is currently the only implemented format. |
| `HF_TOKEN` | empty | Optional Hugging Face token used when downloading models. |
| `MOVIES_PATH` | — | Host path mounted at `/movies` by the Docker Compose examples; not read by the application itself. |
| `TVSHOWS_PATH` | — | Host path mounted at `/tvshows` by the Docker Compose examples; not read by the application itself. |

`WORKERS` is reserved for future concurrency support; processing is currently sequential.

Language settings accept ISO 639-1, ISO 639-2, NLLB identifiers, or English names. The currently
defined ISO 639-1 codes are:

```text
af ar bg ca cs da de el en es et fi fr he hi hr hu it ja ko nl no pl pt ro ru sk sv tr uk vi zh
```

## Output naming

With the default `SUBTITLE_SUFFIX=ai` and `TARGET_LANGUAGES=en`, this input:

```text
Movie.mkv
```

produces:

```text
Movie.ai.en.srt
```

Multiple target languages produce one file per language, such as `Movie.ai.en.srt` and
`Movie.ai.fr.srt`.

Scans skip a video only when all requested subtitle files exist. Missing languages
are generated without rewriting existing subtitles, including after an interrupted
multilingual job. Removing an output or adding a target language makes a completed
video eligible again. Failed jobs retry on later scans, up to three attempts.

Subtitle files are published atomically after a complete write. Existing databases
receive lookup indexes automatically on startup; existing jobs are preserved.

## Development checks

```bash
uv lock
uv run ruff check .
uv run pytest
```

The tests use temporary databases and media, with model inference mocked so no GPU
or model downloads are required. The FFmpeg integration test skips if FFmpeg is unavailable.

## Credits

- [Subgen](https://github.com/McCloudS/subgen), the original project that inspired SimpleSubGen
- [stable-ts](https://github.com/jianfch/stable-ts)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [FFmpeg](https://ffmpeg.org/) and Google

## License

MIT
