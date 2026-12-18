"""One run: output folder, log, checkpoints and external commands."""
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

from . import __version__
from .log import get_logger

_CHUNK = 1 << 20      # bytes read from each end of an input file for its checkpoint key
_TAIL = 20            # stderr lines shown when a command fails
_VERSION_WAIT = 30    # seconds allowed for `tool --version` (it should return at once)


def find_exe(name: str) -> str:
    """Path of an external program: next to the running Python first (its environment), then PATH."""
    if os.sep in name:
        return name
    here = os.path.join(os.path.dirname(sys.executable), name)
    if os.path.isfile(here) and os.access(here, os.X_OK):
        return here
    found = shutil.which(name)
    if found is None:
        raise SystemExit(f"xocall: '{name}' not found. Install it into the xocall environment "
                         f"(see environment.yml) or put it on PATH.")
    return found


def _file_key(path: str, h) -> None:
    """Feed a file's size, mtime and its first and last 1 MiB to the hash h."""
    st = os.stat(path)
    h.update(f"{st.st_size}:{st.st_mtime_ns}\n".encode())
    if os.path.isfile(path):
        with open(path, "rb") as fh:
            h.update(fh.read(_CHUNK))
            if st.st_size > _CHUNK:
                fh.seek(max(_CHUNK, st.st_size - _CHUNK))
                h.update(fh.read(_CHUNK))


class Run:
    """Output folder <outdir> with xocall.log and work/ (checkpoints and intermediate files)."""

    def __init__(self, outdir: str, design: str, verbose: bool):
        self.outdir = os.path.abspath(outdir)
        self.work = os.path.join(self.outdir, "work")
        os.makedirs(self.work, exist_ok=True)
        self.design = design
        self.verbose = verbose
        self.log = get_logger(verbose, os.path.join(self.outdir, "xocall.log"))
        self.tools: dict[str, str] = {}
        self._keys: dict[str, str] = {}
        self.log.info(f"xocall {__version__} {design}: output in {self.outdir}")

    def _done_path(self, name: str) -> str:
        return os.path.join(self.work, name.replace(os.sep, "_") + ".done")

    def stage(self, name: str, inputs: list[str], params: dict) -> bool:
        """True if step `name` already finished with the same inputs and parameters (then skip it).
        The key is a sha1 over each input's size, mtime, first and last 1 MiB, and the sorted params."""
        h = hashlib.sha1()
        for p in inputs:
            if not os.path.exists(p):
                raise SystemExit(f"xocall: input of step '{name}' not found: {p}")
            _file_key(p, h)
        h.update(json.dumps(params, sort_keys=True, default=str).encode())
        key = h.hexdigest()
        self._keys[name] = key
        done = self._done_path(name)
        if os.path.exists(done):
            with open(done) as fh:
                old = fh.read().strip()
            if old == key:
                self.log.info(f"reusing finished step '{name}'")
                return True
            os.remove(done)
            self.log.info(f"step '{name}': inputs or parameters changed, redoing it")
        return False

    def done(self, name: str) -> None:
        """Mark step `name` finished with the key from its last stage() call."""
        if name not in self._keys:
            raise ValueError(f"done('{name}') called before stage('{name}')")
        tmp = self._done_path(name) + ".tmp"
        with open(tmp, "w") as fh:
            fh.write(self._keys[name] + "\n")
        os.replace(tmp, self._done_path(name))

    def sh(self, cmd: list[str], stdout: str | None = None) -> None:
        """Run a command (a list, no shell). stdout goes to the file `stdout` (written whole or not at
        all) or is discarded. On failure, exits with the command and the end of its stderr."""
        cmd = [str(c) for c in cmd]
        cmd[0] = find_exe(cmd[0])
        line = shlex.join(cmd)
        self.log.debug(f"run: {line}" + (f" > {shlex.quote(stdout)}" if stdout else ""))
        t0 = time.time()
        tmp = stdout + ".tmp" if stdout else None
        out = open(tmp, "wb") if tmp else subprocess.DEVNULL
        try:
            res = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE)
        finally:
            if tmp:
                out.close()
        err = res.stderr.decode(errors="replace").rstrip().splitlines()
        if res.returncode != 0:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
            tail = "\n".join(err[-_TAIL:]) or "(no error output)"
            self.log.debug(f"failed (exit {res.returncode}): {line}\n{tail}")
            raise SystemExit(f"xocall: command failed (exit {res.returncode}): {line}\n{tail}")
        if tmp:
            os.replace(tmp, stdout)
        self.log.debug(f"finished in {time.time() - t0:.1f} s" + ("\n" + "\n".join(err[-_TAIL:]) if err else ""))

    def tool_version(self, exe: str) -> str:
        """First line printed by `exe --version` (cached in self.tools); 'unknown' if it prints none or
        does not answer within 30 s."""
        if exe not in self.tools:
            path = find_exe(exe)
            try:
                res = subprocess.run([path, "--version"], capture_output=True, text=True,
                                     stdin=subprocess.DEVNULL, timeout=_VERSION_WAIT)
                lines = [x.strip() for x in (res.stdout + "\n" + res.stderr).splitlines() if x.strip()]
            except subprocess.TimeoutExpired:
                self.log.warning(f"{exe} --version did not answer within {_VERSION_WAIT} s")
                lines = []
            self.tools[exe] = lines[0] if lines else "unknown"
        return self.tools[exe]
