import time

import pytest

from core.logger import Logger
from database.models import local_now


def test_log_timestamps_include_local_timezone():
    assert Logger()._time().utcoffset() is not None


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="Runtime timezone changes unavailable")
@pytest.mark.parametrize("zone", ["UTC", "Europe/Sofia"])
def test_database_timestamps_preserve_existing_local_time_format(monkeypatch, zone):
    try:
        with monkeypatch.context() as scoped:
            scoped.setenv("TZ", zone)
            time.tzset()
            before = time.time()
            stamp = local_now()
            after = time.time()
            assert stamp.tzinfo is None
            assert before <= stamp.timestamp() <= after
    finally:
        time.tzset()
