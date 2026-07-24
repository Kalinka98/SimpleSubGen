import typer
from rich.console import Console

app = typer.Typer(
    name="simplesubgen",
    help="Offline AI subtitle generator.",
)

console = Console()


@app.command()
def run():
    console.print("SimpleSubGen starting...")
    console.print("Configuration loading...")
    console.print("Database initializing...")
    console.print("Waiting for files...")
