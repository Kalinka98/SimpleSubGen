from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.logger import logger
from database.models import Base


def create_database(config):

    db_path = Path(config.database.path)

    logger.database(f"Database path: {db_path.absolute()}")

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    engine = create_engine(f"sqlite:///{db_path}")

    Base.metadata.create_all(engine)

    Session = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )

    return engine, Session
