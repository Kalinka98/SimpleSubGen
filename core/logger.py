from datetime import datetime

from rich.console import Console


class Logger:
    def __init__(self):
        self.console = Console()

    def _time(self):

        return datetime.now().astimezone()

    def _log(
        self,
        stage: str,
        message: str,
        style: str | None = None,
    ):

        prefix = f"[{self._time()}] [{stage}]"

        if style:
            self.console.print(f"{prefix} [{style}]{message}[/{style}]")
        else:
            self.console.print(f"{prefix} {message}")

    def scan(self, message):
        self._log("SCAN", message)

    def queue(self, message):
        self._log("QUEUE", message)

    def worker(self, message):
        self._log("WORKER", message)

    def transcribe(self, message):
        self._log("TRANSCRIBE", message)

    def translate(self, message):
        self._log("TRANSLATE", message)

    def subtitle(self, message):
        self._log("SUBTITLE", message)

    def database(self, message):
        self._log("DATABASE", message)

    def media(self, message):
        self._log("MEDIA", message)

    def config(self, message):
        self._log("CONFIG", message)

    def success(self, message):
        self._log("SUCCESS", message, "green")

    def warning(self, message):
        self._log("WARNING", message, "yellow")

    def error(self, message):
        self._log("ERROR", message, "red")


logger = Logger()
