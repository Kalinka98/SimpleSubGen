# SimpleSubGen

Offline AI subtitle generator for local media libraries.

SimpleSubGen scans video folders, transcribes audio using Whisper, optionally translates subtitles, and generates `.srt` subtitle files.

## Features

- Fully offline
- NVIDIA GPU acceleration
- Docker-first
- Automatic library scanning
- Resume after interruption
- SQLite job tracking
- `.srt` output only

## Requirements

- Docker with NVIDIA Container Toolkit

or:

- Python 3.12+
- uv

## Development

Install dependencies:

```bash
uv sync