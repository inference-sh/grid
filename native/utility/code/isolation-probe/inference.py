"""Isolation probe: which process served this run, and what it can see
from earlier runs.

Two users must never share a warm process of one app version (the
affinity key's owner, engine #783), and a process's input files live in
that process's own cache (FILE_CACHE_DIR, engine #786). Run this app as
two owners, ideally on one worker, and compare:

- process_id differs between owners and stays the same for one owner;
- earlier_markers and home_markers only ever hold your own markers;
- file_cache_entries never holds another owner's input;
- secret_fingerprint differs between processes (a new process, new
  placeholders).

app_dir_markers and tmp_markers show writes outside HOME and the input
cache. Sharing those across owners is the known gap INF-1483 tracks,
so they are reported, not judged.
"""

import hashlib
import os
import re
import secrets
import site
import socket
import time
from typing import List, Optional

from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File
from pydantic import Field

MARKER = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
LIMIT = 200


class AppInput(BaseAppInput):
    marker: str = Field(
        description="A label for this run, such as the caller's name and a number. Letters, digits, dot, dash, underscore."
    )
    file: Optional[File] = Field(
        default=None,
        description="Optional input file: the run reports where it was cached.",
    )


class AppOutput(BaseAppOutput):
    process_id: str = Field(description="Random id this process drew at setup")
    process_started_at: float = Field(description="Unix time this process ran setup")
    process_runs: int = Field(description="Runs this process has served, this one included")
    earlier_markers: List[str] = Field(description="Markers of earlier runs this process holds in memory")
    hostname: str = Field(description="Container hostname")
    pid: int = Field(description="This process's pid")
    home: str = Field(description="HOME")
    home_markers: List[str] = Field(description="Markers earlier runs wrote under HOME")
    file_cache_dir: str = Field(description="FILE_CACHE_DIR, the per-process input cache")
    file_cache_entries: List[str] = Field(description="Files in FILE_CACHE_DIR, relative paths")
    input_file_path: str = Field(description="Where the input file was cached, empty without one")
    input_file_in_cache: bool = Field(description="Whether the input file is under FILE_CACHE_DIR")
    secret_fingerprint: str = Field(description="sha256 prefix of the PROBE_SECRET value this process sees, empty when unset")
    app_dir_markers: List[str] = Field(description="Markers earlier runs wrote to the app directory (known gap, INF-1483)")
    tmp_markers: List[str] = Field(description="Markers earlier runs wrote to /tmp (known gap, INF-1483)")
    venv_writable: bool = Field(description="Whether this process may write the app's site-packages (must be false when isolated)")
    src_writable: bool = Field(description="Whether this process may write the app's code dir (must be false when isolated)")


def _leave(directory: str, marker: str) -> List[str]:
    """Lists the markers already in directory, then adds marker. A
    directory that cannot be written reports what it holds."""
    if not directory:
        return []
    path = os.path.join(directory, ".isolation-probe")
    try:
        seen = sorted(os.listdir(path))
    except OSError:
        seen = []
    try:
        os.makedirs(path, exist_ok=True)
        open(os.path.join(path, marker), "w").close()
    except OSError:
        pass
    return seen[:LIMIT]


def _writable(directory: str) -> bool:
    """Whether a file can be made in directory. Creates and removes one
    empty file; access() alone misses a read-only mount."""
    probe = os.path.join(directory, ".isolation-probe-w")
    try:
        open(probe, "w").close()
    except OSError:
        return False
    try:
        os.unlink(probe)
    except OSError:
        pass
    return True


def _files(root: str) -> List[str]:
    out: List[str] = []
    if not root or not os.path.isdir(root):
        return out
    for dirpath, _, names in os.walk(root):
        for name in names:
            out.append(os.path.relpath(os.path.join(dirpath, name), root))
            if len(out) >= LIMIT:
                return sorted(out)
    return sorted(out)


class App(BaseApp):
    async def setup(self):
        self.process_id = secrets.token_hex(8)
        self.started_at = time.time()
        self.markers: List[str] = []

    async def run(self, input_data: AppInput) -> AppOutput:
        marker = input_data.marker
        if not MARKER.match(marker):
            raise ValueError("marker: use 1-64 letters, digits, dot, dash or underscore")

        earlier = list(self.markers)
        self.markers.append(marker)

        cache = os.environ.get("FILE_CACHE_DIR", "")
        input_path = ""
        in_cache = False
        if input_data.file is not None and input_data.file.path:
            input_path = input_data.file.path
            if cache:
                real = os.path.realpath(input_path)
                root = os.path.realpath(cache)
                in_cache = real == root or real.startswith(root + os.sep)

        secret = os.environ.get("PROBE_SECRET", "")
        fingerprint = hashlib.sha256(secret.encode()).hexdigest()[:16] if secret else ""

        return AppOutput(
            process_id=self.process_id,
            process_started_at=self.started_at,
            process_runs=len(self.markers),
            earlier_markers=earlier[-LIMIT:],
            hostname=socket.gethostname(),
            pid=os.getpid(),
            home=os.environ.get("HOME", ""),
            home_markers=_leave(os.environ.get("HOME", ""), marker),
            file_cache_dir=cache,
            file_cache_entries=_files(cache),
            input_file_path=input_path,
            input_file_in_cache=in_cache,
            secret_fingerprint=fingerprint,
            app_dir_markers=_leave(os.path.dirname(os.path.abspath(__file__)), marker),
            tmp_markers=_leave("/tmp", marker),
            venv_writable=_writable(site.getsitepackages()[0]),
            src_writable=_writable(os.path.dirname(os.path.abspath(__file__))),
        )

    async def unload(self):
        pass
