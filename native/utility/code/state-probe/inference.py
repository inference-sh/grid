"""State probe: where this run's app state is, and what earlier runs left in it.

Each run lists the markers earlier runs left, then leaves its own, in:

- DATA_PATH (the app's data),
- XDG_CACHE_HOME (the cache home),
- HF_TOKEN_PATH (the file the Hugging Face hub keeps its login in; the
  probe writes marker lines, never a token),
- HF_HOME (the Hugging Face cache).

Run it as two users on one worker and compare which markers each sees.
"""

import os
import re
from typing import List

from inferencesh import BaseApp, BaseAppInput, BaseAppOutput
from pydantic import Field

MARKER = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
LIMIT = 200
DIR_NAME = ".state-probe"


class AppInput(BaseAppInput):
    marker: str = Field(description="A label for this run, such as the caller's name and a number. Letters, digits, dot, dash, underscore.")


class AppOutput(BaseAppOutput):
    data_path: str = Field(description="DATA_PATH")
    data_markers: List[str] = Field(description="Markers earlier runs left in DATA_PATH")
    cache_home: str = Field(description="XDG_CACHE_HOME")
    cache_markers: List[str] = Field(description="Markers earlier runs left in XDG_CACHE_HOME")
    hf_token_path: str = Field(description="HF_TOKEN_PATH")
    hf_token_markers: List[str] = Field(description="Marker lines earlier runs left in HF_TOKEN_PATH")
    hf_home: str = Field(description="HF_HOME")
    hf_home_markers: List[str] = Field(description="Markers earlier runs left in HF_HOME")
    errors: List[str] = Field(description="Paths that could not be read or written")


def _leave_in_dir(directory: str, marker: str, errors: List[str]) -> List[str]:
    """Lists the markers in directory/.state-probe, then adds marker."""
    if not directory:
        return []
    path = os.path.join(directory, DIR_NAME)
    try:
        seen = sorted(os.listdir(path))
    except FileNotFoundError:
        seen = []
    except OSError as e:
        errors.append(f"{path}: {e}")
        seen = []
    try:
        os.makedirs(path, exist_ok=True)
        open(os.path.join(path, marker), "w").close()
    except OSError as e:
        errors.append(f"{path}: {e}")
    return seen[:LIMIT]


def _leave_in_file(path: str, marker: str, errors: List[str]) -> List[str]:
    """Lists the marker lines in path, then appends marker."""
    if not path:
        return []
    try:
        with open(path) as f:
            seen = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        seen = []
    except OSError as e:
        errors.append(f"{path}: {e}")
        seen = []
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(f"probe-marker-{marker}\n")
    except OSError as e:
        errors.append(f"{path}: {e}")
    return [s.removeprefix("probe-marker-") for s in seen][:LIMIT]


class App(BaseApp):
    async def setup(self):
        pass

    async def run(self, input_data: AppInput) -> AppOutput:
        marker = input_data.marker
        if not MARKER.match(marker):
            raise ValueError("marker: use 1-64 letters, digits, dot, dash or underscore")
        errors: List[str] = []
        env = os.environ.get
        return AppOutput(
            data_path=env("DATA_PATH", ""),
            data_markers=_leave_in_dir(env("DATA_PATH", ""), marker, errors),
            cache_home=env("XDG_CACHE_HOME", ""),
            cache_markers=_leave_in_dir(env("XDG_CACHE_HOME", ""), marker, errors),
            hf_token_path=env("HF_TOKEN_PATH", ""),
            hf_token_markers=_leave_in_file(env("HF_TOKEN_PATH", ""), marker, errors),
            hf_home=env("HF_HOME", ""),
            hf_home_markers=_leave_in_dir(env("HF_HOME", ""), marker, errors),
            errors=errors,
        )
