"""Opt-in, flushed progress messages with a heartbeat for long-running steps."""
from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


class Progress:
    def __init__(self, enabled: bool = False, heartbeat_seconds: float = 10):
        self.enabled = enabled
        self.heartbeat_seconds = heartbeat_seconds
        self.started = time.perf_counter()
        self.path: Path | None = None
        self.pending: list[str] = []
        self.lock = threading.Lock()

    def attach(self, path: Path) -> None:
        if not self.enabled:
            return
        with self.lock:
            self.path = path
            path.write_text("".join(self.pending), encoding="utf-8")
            self.pending.clear()

    def log(self, message: str) -> None:
        if not self.enabled:
            return
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"[{stamp} +{time.perf_counter()-self.started:.1f}s] {message}\n"
        with self.lock:
            sys.stderr.write(line)
            sys.stderr.flush()
            if self.path is None:
                self.pending.append(line)
            else:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(line)

    @contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        self.log(f"START {name}")
        done = threading.Event()

        def heartbeat():
            while not done.wait(self.heartbeat_seconds):
                self.log(f"WAIT  {name} ({time.perf_counter()-started:.1f}s elapsed; no completion reported yet)")

        worker = threading.Thread(target=heartbeat, daemon=True, name="raglab-progress")
        worker.start()
        try:
            yield
        except BaseException as error:
            # Exception text may contain private inputs. Log only the exception type.
            self.log(f"STOP  {name} ({type(error).__name__}, {time.perf_counter()-started:.1f}s)")
            raise
        else:
            self.log(f"DONE  {name} ({time.perf_counter()-started:.1f}s)")
        finally:
            done.set()
            worker.join()
