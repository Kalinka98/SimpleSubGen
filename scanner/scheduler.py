import threading
import time

from core.logger import logger
from database.constants import PENDING, PROCESSING
from database.models import SubtitleJob
from scanner.scanner import MediaScanner


class ScannerScheduler:
    def __init__(self, scanner, folders, interval_minutes, queue):
        self.scanner: MediaScanner = scanner
        self.folders = folders
        self.interval = interval_minutes * 60
        self.queue = queue
        self.scan_lock = threading.Lock()

        self.running = False

    def start(self):

        self.running = True

        thread = threading.Thread(
            target=self._run,
            daemon=True,
        )

        thread.start()

        logger.scan(f"Scanner scheduler started (every {self.interval / 60:.0f} minutes)")

    def _run(self):

        while self.running:
            time.sleep(self.interval)
            with self.queue.session_factory() as session:
                active_jobs = (
                    session.query(SubtitleJob)
                    .filter(SubtitleJob.status.in_([PENDING, PROCESSING]))
                    .count()
                )
            if active_jobs:
                logger.scan(f"Skipping scheduled scan ({active_jobs} active jobs)")
                continue

            with self.scan_lock:
                logger.scan("Starting scheduled scan")
                for folder in self.folders:
                    discovered, queued, skipped = self.scanner.scan_folder(folder)
                    logger.scan(
                        f"Scan for '{folder}' complete: {discovered} files found | {queued} queued | {skipped} skipped"
                    )
