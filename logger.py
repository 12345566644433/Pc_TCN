import logging
from pathlib import Path

logger = logging.getLogger("Pc_TCN")
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    _fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    _console = logging.StreamHandler()
    _console.setLevel(logging.INFO)
    _console.setFormatter(_fmt)
    logger.addHandler(_console)


def setup_file_handler(timestamp: str, log_dir=Path('logs')):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
    _file = logging.FileHandler(log_dir / f"Pc_TCN_{timestamp}.log", encoding="utf-8")
    _file.setLevel(logging.DEBUG)
    _fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    _file.setFormatter(_fmt)
    logger.addHandler(_file)
    return timestamp
