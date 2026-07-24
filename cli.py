import time

import typer
from rich.console import Console

app = typer.Typer(
    name="simplesubgen",
    help="Offline AI subtitle generator.",
)

console = Console()


@app.callback(invoke_without_command=True)
def main():
    console.print("[bold green]SimpleSubGen starting[/bold green]")

    console.print("Loading configuration...")
    console.print("Initializing database...")
    console.print("Scanning media folders...")
    console.print("Waiting for jobs...")

    while True:
        time.sleep(60)


@app.command()
def run():
    console.print("Running worker...")
