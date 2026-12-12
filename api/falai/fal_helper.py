"""
Shared helper module for fal.ai client operations.
Provides common utilities for video/image generation apps using fal.ai API.

Symlink this file from each app folder (e.g. `ln -sr fal_helper.py my-app/fal_helper.py`).
`infsh app deploy` resolves symlinks when packaging, so the shared helper deploys correctly
and stays in a single place. Do not copy this file into individual app directories.
"""

import os
import time
import logging
import tempfile
from typing import Optional, Callable

import fal_client
import requests

# Suppress httpx polling logs
logging.getLogger("httpx").setLevel(logging.WARNING)


def setup_fal_client(api_key: Optional[str] = None) -> str:
    """
    Check and return the fal.ai API key. Clients come from make_fal_client.
    
    Args:
        api_key: Optional API key. If not provided, reads from FAL_KEY env var.
        
    Returns:
        The API key.
        
    Raises:
        RuntimeError: If no API key is available.
    """
    key = api_key or os.environ.get("FAL_KEY")
    if not key:
        raise RuntimeError(
            "FAL_KEY environment variable is required for fal.ai API access."
        )
    return key


def make_fal_client(api_key: Optional[str] = None) -> fal_client.SyncClient:
    """A fal client for this call only, keyed by FAL_KEY as it is now.

    Don't use fal-client's module-level functions (subscribe, upload_file,
    ...): their client keeps the first key it sees, and the CDN token bought
    with it, for the life of the process.
    """
    return fal_client.SyncClient(key=setup_fal_client(api_key))


def create_progress_callback(logger: logging.Logger) -> Callable:
    """
    Create a progress callback function for fal.ai subscribe.
    
    Args:
        logger: Logger instance for output.
        
    Returns:
        Callback function for on_queue_update.
    """
    def on_queue_update(update):
        if isinstance(update, fal_client.InProgress) and update.logs:
            for log in update.logs:
                logger.info(f"fal.ai: {log['message']}")
    return on_queue_update


def run_fal_model(
    model_id: str,
    arguments: dict,
    logger: logging.Logger,
    with_logs: bool = True,
) -> dict:
    """
    Run a fal.ai model with progress logging.
    
    Args:
        model_id: The fal.ai model endpoint ID.
        arguments: Request arguments for the model.
        logger: Logger instance for progress output.
        with_logs: Whether to enable log streaming.
        
    Returns:
        The model result dictionary.
    """
    logger.info(f"Sending request to fal.ai model: {model_id}")
    
    result = make_fal_client().subscribe(
        model_id,
        arguments=arguments,
        with_logs=with_logs,
        on_queue_update=create_progress_callback(logger),
    )
    
    logger.info("Model inference completed successfully")
    return result


def download_file(
    url: str,
    suffix: str = ".mp4",
    logger: Optional[logging.Logger] = None,
    max_retries: int = 3,
) -> str:
    """
    Download a file from URL to a temporary location.
    Retries on connection errors (e.g. IncompleteRead from CDN).

    Args:
        url: URL to download from.
        suffix: File extension for the temp file.
        logger: Optional logger for progress output.
        max_retries: Maximum number of download attempts.

    Returns:
        Path to the downloaded temporary file.
    """
    if logger:
        logger.info(f"Downloading file from: {url}")

    # Create temporary file
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
        file_path = tmp_file.name

    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, stream=True, timeout=120)
            response.raise_for_status()

            with open(file_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            if logger:
                logger.info(f"File downloaded successfully to: {file_path}")
            return file_path

        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError) as e:
            last_error = e
            if attempt < max_retries:
                wait = 2 ** attempt
                if logger:
                    logger.warning(
                        f"Download failed (attempt {attempt}/{max_retries}): {e}. "
                        f"Retrying in {wait}s..."
                    )
                time.sleep(wait)
            else:
                if logger:
                    logger.error(f"Download failed after {max_retries} attempts: {e}")

    # Clean up partial file on failure
    try:
        os.unlink(file_path)
    except OSError:
        pass

    raise RuntimeError(f"File download failed after {max_retries} attempts: {last_error}")


def download_video(url: str, logger: Optional[logging.Logger] = None) -> str:
    """Download a video file from URL."""
    return download_file(url, suffix=".mp4", logger=logger)


def download_image(url: str, logger: Optional[logging.Logger] = None) -> str:
    """Download an image file from URL."""
    return download_file(url, suffix=".png", logger=logger)
