from datetime import datetime

from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from database.constants import PENDING


def local_now() -> datetime:
    """Keep the naive local timestamps used by existing SQLite records."""
    return datetime.now().astimezone().replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class SubtitleJob(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(primary_key=True)

    filepath: Mapped[str] = mapped_column(index=True)

    status: Mapped[str] = mapped_column(default=PENDING, index=True)

    attempts: Mapped[int] = mapped_column(default=0)

    created_at: Mapped[datetime] = mapped_column(default=local_now)

    started_at: Mapped[datetime | None]

    completed_at: Mapped[datetime | None]

    updated_at: Mapped[datetime] = mapped_column(
        default=local_now,
        onupdate=local_now,
    )

    error: Mapped[str | None]

    skip_reason: Mapped[str | None]
