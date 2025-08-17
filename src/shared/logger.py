# src/utils/logging_config.py
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
from typing import Optional
import time
import threading

DEBUG = 10
INFO = 20
WARNING = 30
ERROR = 40
CRITICAL = 50


class LogConfig:
    def __init__(self):
        self.LOG_DIR = Path("logs")
        self.LOG_DIR.mkdir(exist_ok=True, parents=True)
        self.MAX_LOG_SIZE = 10 * 1024 * 1024  # 10MB
        self.BACKUP_COUNT = 5
        self.ENCODING = "utf-8"
        # Enhanced format to better identify different modules/components
        self.LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-25s | %(funcName)-15s | %(message)s"
        self.DATEFMT = "%Y-%m-%d %H:%M:%S"
        # Single consolidated log file name
        self.CONSOLIDATED_LOG_FILE = "application.log"


# Thread-safe singleton for file handler
_file_handler = None
_handler_lock = threading.Lock()


def get_consolidated_file_handler() -> RotatingFileHandler:
    """Get or create the shared file handler for all loggers."""
    global _file_handler

    if _file_handler is None:
        with _handler_lock:
            if _file_handler is None:  # Double-check pattern
                config = LogConfig()
                log_file = config.LOG_DIR / config.CONSOLIDATED_LOG_FILE
                _file_handler = RotatingFileHandler(
                    log_file,
                    maxBytes=config.MAX_LOG_SIZE,
                    backupCount=config.BACKUP_COUNT,
                    encoding=config.ENCODING,
                    delay=True,
                )
                formatter = logging.Formatter(config.LOG_FORMAT, datefmt=config.DATEFMT)
                _file_handler.setFormatter(formatter)

    return _file_handler


def configure_logging(name: str, log_level: int = logging.INFO) -> logging.Logger:
    """Enhanced production-ready logger with consolidated file output:
    - Single rotating file handler shared across all loggers
    - Colored console output (when colorama available)
    - Thread-safe initialization
    - Enhanced formatting with function names for better traceability

    Args:
        name: Logger name (usually __name__)
        log_level: Minimum logging level (default: INFO)
    """
    config = LogConfig()
    logger = logging.getLogger(name)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    logger.setLevel(log_level)
    formatter = logging.Formatter(config.LOG_FORMAT, datefmt=config.DATEFMT)

    # Shared File Handler (Consolidated)
    file_handler = get_consolidated_file_handler()

    # Console Handler (Color if available)
    console_handler = logging.StreamHandler(sys.stdout)
    try:
        from colorama import init, Fore, Style

        init()
        COLOR_MAP = {
            logging.DEBUG: Fore.CYAN,
            logging.INFO: Fore.GREEN,
            logging.WARNING: Fore.YELLOW,
            logging.ERROR: Fore.RED,
            logging.CRITICAL: Fore.RED + Style.BRIGHT,
        }

        class ColorFormatter(logging.Formatter):
            def format(self, record):
                color = COLOR_MAP.get(record.levelno, "")
                message = super().format(record)
                if color:
                    message = f"{color}{message}{Style.RESET_ALL}"
                return message

        console_handler.setFormatter(
            ColorFormatter(config.LOG_FORMAT, datefmt=config.DATEFMT)
        )
    except ImportError:
        console_handler.setFormatter(formatter)
        logger.debug("colorama not installed - using plain console output")

    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Prevent propagation to root logger to avoid duplicate console output
    logger.propagate = False

    # Initialization log
    logger.debug(
        f"Logger initialized for '{name}' at level {logging.getLevelName(log_level)}"
    )

    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get or create a configured logger with default settings.

    Args:
        name: Optional logger name (defaults to 'app')
    """
    return configure_logging(name or "app")


# Utility functions for common logging patterns
def log_function_entry(logger: logging.Logger, func_name: str, **kwargs):
    """Log function entry with parameters."""
    params = ", ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.debug(f"Entering {func_name}({params})")


def log_function_exit(logger: logging.Logger, func_name: str, result=None):
    """Log function exit with optional result."""
    if result is not None:
        logger.debug(f"Exiting {func_name} -> {result}")
    else:
        logger.debug(f"Exiting {func_name}")


def log_performance(logger: logging.Logger, operation: str, duration: float):
    """Log performance metrics."""
    logger.info(f"Performance: {operation} completed in {duration:.3f}s")


# Context manager for timed operations
class LoggedOperation:
    def __init__(self, logger: logging.Logger, operation_name: str):
        self.logger = logger
        self.operation_name = operation_name
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        self.logger.debug(f"Starting operation: {self.operation_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        if exc_type is None:
            self.logger.info(
                f"Operation '{self.operation_name}' completed successfully in {duration:.3f}s"
            )
        else:
            self.logger.error(
                f"Operation '{self.operation_name}' failed after {duration:.3f}s: {exc_val}"
            )
        return False  # Don't suppress exceptions
