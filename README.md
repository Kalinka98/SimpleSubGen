# SimpleSubGen

AI-powered subtitle generation using Whisper.

SimpleSubGen automatically generates subtitles for movies and TV shows using local AI models. It supports GPU acceleration, persistent processing state, and Docker deployment.

## Features

- Whisper-based transcription
- Automatic language detection
- Translation support
- Movie and TV library support
- Docker image available
- NVIDIA GPU acceleration
- Persistent database state
- Resume processing after restart
- SRT subtitle generation

## Installation

There are two ways to run SimpleSubGen.

## Option 1: Docker (Recommended)

Pull the latest image:

```bash
docker pull kalinkadev/simplesubgen:latest
```

Create a `.env` file (see `.env.example`)

Start the container:

```bash
docker compose up -d
```

Example `docker-compose.yml`:

```yaml
services:
  simplesubgen:
    image: kalinkadev/simplesubgen:latest

    container_name: simplesubgen

    restart: unless-stopped

    logging:
      driver: "json-file"
      options:
        max-size: "20m"
        max-file: "3"

    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities:
                - gpu

    environment:
      HF_HOME: /models
      NVIDIA_VISIBLE_DEVICES: all
      HF_TOKEN: ${HF_TOKEN}
      MEDIA_PATHS: /movies,/tvshows

    volumes:

      # Application state
      - ./simplesubgen/data:/data

      # Whisper models
      - ./simplesubgen/models:/models

      # Media
      - ${MOVIES_PATH}:/movies
      - ${TVSHOWS_PATH}:/tvshows
    env_file:
      - .env
```

## Option 2: Run from source

Install dependencies:

```bash
uv sync
```

Configure your environment:

```bash
cp .env.example .env
```

Run:

```bash
uv run python main.py
```

## Processing pipeline

```
Media file
    ↓
Audio track selection
    ↓
Audio extraction
    ↓
Language detection
    ↓
Whisper transcription
    ↓
Translation
    ↓
Subtitle optimization
    ↓
SRT output
```

## Requirements

### Docker

- Docker
- NVIDIA Container Toolkit
- NVIDIA GPU

### Python

- Python 3.12+
- FFmpeg
- CUDA-enabled PyTorch environment (for GPU)

## Output example

Input:

```
Movie.mkv
```

Output:

```
Movie.mkv
Movie.ai.en.srt
```

## License

MIT

## Credits
* [Subgen](https://github.com/McCloudS/subgen) - the original, more customizable and better in every way
* Google & FFmpeg
* [stable-ts](https://github.com/jianfch/stable-ts) & [faster-whisper](https://github.com/guillaumekln/faster-whisper)