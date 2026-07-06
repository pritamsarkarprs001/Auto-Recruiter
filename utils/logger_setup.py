"""
utils/logger_setup.py
=======================
Beginner note:
Instead of using Python's plain `print()` everywhere (which disappears
once your terminal closes), we use a logging library called "loguru".

Benefits for a beginner:
- Every error/info message is automatically saved to a file in /logs
  with a timestamp, so you can debug what went wrong later.
- Messages are color-coded and easy to read in the terminal.

Usage in any other file:
    from loguru import logger
    logger.info("Something happened")
    logger.error("Something broke")

You only need to call setup_logger() ONCE, typically at the top of
app.py (the main entry point).
"""

import sys
from loguru import logger
import config


def setup_logger():
    """
    Configures loguru to:
    1. Print nicely formatted, colored logs to the terminal.
    2. Also save all logs to a rotating file in /logs for later review.

    Call this once when the app starts (e.g. top of app.py).
    """
    # Remove the default handler so we don't get duplicate log lines.
    logger.remove()

    # Handler 1: Pretty console output (what you see while the app runs)
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )

    # Handler 2: Persistent log file (for debugging later, keeps last 7 days)
    logger.add(
        config.LOG_DIR / "autorecruiter_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="1 day",     # Start a new file every day
        retention="7 days",   # Auto-delete logs older than 7 days
        encoding="utf-8",
    )

    logger.info("Logger initialized. Logs are being saved to the /logs folder.")
    return logger
