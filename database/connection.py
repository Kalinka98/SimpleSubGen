from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.logger import logger
from database.models import Base, SubtitleJob


def create_database(config):

    db_path = Path(config.database.path)

    logger.database(f"Database path: {db_path.absolute()}")

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    engine = create_engine(f"sqlite:///{db_path}")

    Base.metadata.create_all(engine)

    # create_all does not add indexes to tables from earlier versions.
    for index in SubtitleJob.__table__.indexes:
        index.create(engine, checkfirst=True)

    Session = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )

    return Session
