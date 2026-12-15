"""
Process isolation for document parsing  (finding 8 — parsers ran in the API process)
===================================================================================
`run_isolated("pkg.module:function", kwargs, timeout)` runs the function in a
fresh child process and returns its result. A parser that crashes, leaks memory
or hangs on a hostile file takes down only the child, which is killed when the
timeout expires. In Docker the child also inherits the container limits
(memory, pids, read-only filesystem, no capabilities — see docker-compose.yml).

Only ValueError messages (our own validation errors) are passed back verbatim;
anything else becomes a generic RuntimeError so internals are not exposed.
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class IsolatedTimeout(RuntimeError):
    pass


def _child(target: str, kwargs: dict, conn) -> None:
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
        module_name, func_name = target.split(":")
        fn = getattr(importlib.import_module(module_name), func_name)
        conn.send(("ok", fn(**kwargs)))
    except ValueError as e:
        conn.send(("value_error", str(e)))
    except BaseException as e:  # noqa: BLE001 — report every failure to the parent
        traceback.print_exc()
        conn.send(("error", type(e).__name__))
    finally:
        conn.close()


def run_isolated(target: str, kwargs: dict, timeout: float):
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(target, kwargs, child_conn), daemon=True)
    proc.start()
    child_conn.close()
    try:
        if not parent_conn.poll(timeout):
            raise IsolatedTimeout(f"Processing did not finish within {int(timeout)} s and was stopped.")
        try:
            status, payload = parent_conn.recv()
        except EOFError:
            raise RuntimeError(f"Processing crashed (exit code {proc.exitcode}).")
    finally:
        if proc.is_alive():
            proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        parent_conn.close()

    if status == "ok":
        return payload
    if status == "value_error":
        raise ValueError(payload)
    raise RuntimeError(f"Processing failed in the isolated worker ({payload}).")
