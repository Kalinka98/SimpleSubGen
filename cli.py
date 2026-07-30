import time

import typer
from rich.console import Console

from config.loader import load_config
from core.logger import logger
from database.connection import create_database
from job_queue.manager import QueueManager
from scanner.scanner import MediaScanner
from workers.runner import Runner

app = typer.Typer(
    name="simplesubgen",
    help="Offline AI subtitle generator.",
)

console = Console()


@app.callback(invoke_without_command=True)
def main():

    logger.success("[bold green]SimpleSubGen starting[/bold green]")

    logger.config("Loading configuration...")

    config = load_config()

    logger.success("Configuration Loaded successfully")

    logger.config(f"Movies: {config.media.movies_path}")
    logger.config(f"TV Shows: {config.media.tvshows_path}")
    logger.config(f"Whisper model: {config.whisper.model}")
    logger.config(f"Device: {config.whisper.device}")
    logger.config(
        f"Subtitle Languages: {[target.english_name for target in config.languages.targets]}"
    )
    logger.config(
        f"Preferred Audio Languages: {[lang.english_name for lang in config.languages.preferred_audio_languages]}"
    )
    logger.config(f"Workers: {config.workers}")
    logger.config(f"Database Path: {config.database}")
    logger.config(f"Subtitle Format: {config.output.subtitle_format}")
    logger.config(f"Subtitle Suffix: {config.output.subtitle_suffix}")

    logger.database("Initializing database...")

    engine, Session = create_database(config)

    logger.success("Database ready")

    queue = QueueManager(Session)
    queue.recover_stale_jobs()

    scanner = MediaScanner(queue, config.languages.targets, config.output.subtitle_suffix)

    with console.status(
        f"[bold green]Scanning {config.media.movies_path}",
        spinner="dots",
    ):
        scanner.scan_folder(config.media.movies_path)
    with console.status(
        f"[bold green]Scanning {config.media.tvshows_path}",
        spinner="dots",
    ):
        scanner.scan_folder(config.media.tvshows_path)

    runner = Runner(
        queue,
    )

    runner.start()

    while True:
        time.sleep(60)
