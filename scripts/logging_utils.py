# -*- coding: utf-8 -*-
"""Utilitaires de journalisation centralisée (module standard Python `logging`)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def get_logger(
    name: str = "tp2_teledetection",
    level: str = "WARNING",
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """Retourne un logger configuré de façon idempotente (sans duplication de handlers).

    Parameters
    ----------
    name : str
        Nom hiérarchique du logger (généralement `__name__`).
    level : str
        Niveau minimal de journalisation (`DEBUG`, `INFO`, `WARNING`, `ERROR`).
    log_file : Path | None
        Chemin optionnel vers un fichier de log persistant.

    Returns
    -------
    logging.Logger
        Instance de logger prête à l'emploi.
    """
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, str(level).upper(), logging.WARNING)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger
