"""Logging: milestones on screen, full detail in the log file."""
import logging
import sys

from . import layout

NAME = "xocall"


class Format(logging.Formatter):
    """Warnings and errors marked, and the files of a run named with their folder."""

    def formatMessage(self, record):
        record.message = layout.point(record.message)
        if record.levelno >= logging.WARNING:
            record.message = f"{record.levelname}: {record.message}"
        return super().formatMessage(record)


def get_logger(verbose: bool = False, logfile: str | None = None) -> logging.Logger:
    """The 'xocall' logger. Screen: start, milestones, warnings and errors; -v adds per-step detail.
    The log file, if given, always gets the full detail."""
    log = logging.getLogger(NAME)
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    log.setLevel(logging.DEBUG)
    log.propagate = False
    screen = logging.StreamHandler(sys.stderr)
    screen.setLevel(logging.DEBUG if verbose else logging.INFO)
    screen.setFormatter(Format("[xocall %(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    log.addHandler(screen)
    if logfile:
        fh = logging.FileHandler(logfile, mode="a")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(Format("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        log.addHandler(fh)
    return log
