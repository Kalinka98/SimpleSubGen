import time
from queue.manager import QueueManager

import typer
from rich.console import Console

from config.loader import load_config
from database.connection import create_database
from scanner.scanner import MediaScanner

app = typer.Typer(
    name="simplesubgen",
    help="Offline AI subtitle generator.",
)

console = Console()


@app.callback(invoke_without_command=True)
def main():

    console.print("[bold green]SimpleSubGen starting[/bold green]")

    console.print("Loading configuration...")

    config = load_config()

    console.print("Initializing database...")

    engine, Session = create_database(config)

    console.print("Database ready")

    console.print("[green]✓ Configuration loaded[/green]")
    console.print(f"Movies: {config.media.movies_path}")
    console.print(f"TV Shows: {config.media.tvshows_path}")
    console.print(f"Whisper model: {config.whisper.model}")
    console.print(f"Device: {config.whisper.device}")
    console.print(f"Languages: {config.languages.targets}")

    console.print("\nReady.")

    queue = QueueManager(Session)

    scanner = MediaScanner(queue, config.languages.targets, config.output.subtitle_suffix)

    with console.status(
        "[bold green]Scanning media folders...",
        spinner="dots",
    ):
        scanner.scan_folder(config.media.movies_path)

        scanner.scan_folder(config.media.tvshows_path)

    console.print("✓ Scan complete")

    while True:
        time.sleep(60)


@app.command()
def run():
    console.print("Worker starting...")
