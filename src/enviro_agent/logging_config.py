"""Centralized logging setup."""

import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger with a console handler.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    root = logging.getLogger("enviro_agent")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.addHandler(handler)
