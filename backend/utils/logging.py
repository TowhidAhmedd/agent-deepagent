"""
AgentForge AI — Structured Logging
Configures structlog + stdlib logging for production-grade observability.
"""

import logging
import logging.config
import sys
from typing import Optional

import structlog


def configure_logging(level: str = "INFO", json_output: bool = False) -> None:
    """
    Set up structured logging for the entire application.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR)
        json_output: If True, emit JSON lines (for log aggregators like Datadog/Loki)
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    # stdlib config
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "plain": {
                "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": sys.stdout,
                "formatter": "plain",
                "level": log_level,
            },
        },
        "root": {
            "handlers": ["console"],
            "level": log_level,
        },
        # Quiet noisy third-party loggers
        "loggers": {
            "httpx": {"level": "WARNING"},
            "httpcore": {"level": "WARNING"},
            "pinecone": {"level": "WARNING"},
            "sentence_transformers": {"level": "WARNING"},
            "transformers": {"level": "WARNING"},
            "uvicorn.access": {"level": "WARNING"},
        },
    })

    # structlog config
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if json_output:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=shared_processors + [
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: Optional[str] = None):
    """Get a structlog logger instance."""
    return structlog.get_logger(name)
