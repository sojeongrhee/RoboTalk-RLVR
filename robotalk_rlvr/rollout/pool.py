"""Simulator processes and the collection of rollout groups (standard library only).

A group is `size` episodes from one start condition. It counts only when every episode ended without an infrastructure failure and
all start states are equal; otherwise the whole group is collected once more."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Any

from .. import paths


class Worker:
    def __init__(self, name: str, log_dir: Path, env: dict[str, str | None] | None = None):
        self.name, self.log_dir, self.changes = name, Path(log_dir).resolve(), env or {}
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.start()

    def start(self) -> None:
        env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", PYTHONUNBUFFERED="1",
                   PYTHONPATH=f"{paths.REPO}:{paths.ROBOTALK_ROOT}")
        env.pop("DISPLAY", None)  # a forwarded display that never answers blocks the renderer
        for k, v in self.changes.items():  # None removes a variable
            env.pop(k, None) if v is None else env.__setitem__(k, v)
        self.log = open(self.log_dir / f"{self.name}.log", "a")
        self.messages: queue.Queue = queue.Queue()
        self.proc = subprocess.Popen([str(paths.SIM_PYTHON), "-m", "robotalk_rlvr.rollout.worker", self.name], cwd=str(paths.ROBOTALK_ROOT),
                                     env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        threading.Thread(target=self._read, args=(self.proc, self.messages), daemon=True).start()
        if self.messages.get(timeout=600) != "READY":
            raise RuntimeError(f"simulator process {self.name} did not start, see {self.log.name}")

    @staticmethod
    def _read(proc, messages) -> None:
        for line in proc.stdout:
            messages.put(line.strip())
        messages.put("EXIT")

    def restart(self) -> None:
        self.proc.kill()
        self.proc.wait(timeout=60)
        self.log.close()
        self.start()

    def run(self, job: dict[str, Any], timeout: float) -> dict[str, Any]:
        failed = lambda kind, text: dict(status="infra_error", kind=kind, error=text, ids=job["ids"])  # noqa: E731
        try:
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
            message = self.messages.get(timeout=timeout)
        except queue.Empty:
            self.restart()
            return failed("timeout", f"no end after {timeout} s")
        except OSError as exc:
            self.restart()
            return failed("worker", str(exc))
        if message != "DONE":
            self.restart()
            return failed("worker", "the simulator process ended during the episode")
        return json.loads((Path(job["folder"]) / "episode.json").read_text())

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()
        self.log.close()


class Pool:
    def __init__(self, n: int, log_dir: Path, env: dict[str, str | None] | None = None):
        self.workers: list[Worker] = []
        try:
            for i in range(n):
                self.workers.append(Worker(f"sim{i}", log_dir, env))
        except BaseException:
            self.close()
            raise

    def run(self, jobs: list[dict[str, Any]], timeout: float, on_result=None) -> list[dict[str, Any]]:
        todo: queue.Queue = queue.Queue()
        for item in enumerate(jobs):
            todo.put(item)
        results: list[Any] = [None] * len(jobs)
        errors: list[BaseException] = []

        def loop(worker: Worker) -> None:
            while not errors:
                try:
                    i, job = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    results[i] = worker.run(job, timeout)
                    if on_result is not None:
                        on_result(i, results[i])
                except BaseException as exc:
                    errors.append(exc)

        threads = [threading.Thread(target=loop, args=(w,)) for w in self.workers]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results

    def close(self) -> None:
        for w in self.workers:
            w.close()


def _problem(results: list[dict[str, Any]]) -> str | None:
    bad = [r for r in results if r.get("status") != "ok"]
    if bad:
        return f"{len(bad)} failed episodes: " + "; ".join(sorted({f"{r.get('kind')}: {str(r.get('error'))[:200]}" for r in bad}))
    starts = {r["init_signature"].get("combined") for r in results}
    return None if len(starts) == 1 and None not in starts else f"different start states {sorted(map(str, starts))}"


def collect_groups(pool: Pool, conditions: list[dict[str, Any]], *, size: int, folder: Path, batch_id: str, ids: dict[str, str],
                   template: dict[str, Any], timeout: float, attempts: int = 2, log=print) -> list[dict[str, Any]]:
    """One group per condition ({"id", "task_name", "episode", ...more job fields}). Returns
    [{"group_id", "spec_id", "attempts", "error", "results", "episodes": [{"episode_id", "dir"}]}]; `error` None = valid."""
    folder = Path(folder).resolve()
    groups: dict[int, dict[str, Any]] = {}
    pending, attempt = list(range(len(conditions))), 0
    while pending:
        jobs = []
        for g in pending:
            c, group_id = conditions[g], f"{batch_id}-g{g:03d}"
            for e in range(size):
                name = f"{group_id}-a{attempt}-e{e}"
                jobs.append({**template, **{k: v for k, v in c.items() if k != "id"},
                             "folder": str(folder / f"g{g:03d}_a{attempt}" / f"e{e}"),
                             "ids": dict(ids, batch_id=batch_id, group_id=group_id, episode_id=name, condition=c["id"])})
        started = time.time()
        results = pool.run(jobs, timeout)
        log(f"{len(jobs)} episodes in {time.time() - started:.0f} s")
        again = []
        for n, g in enumerate(pending):
            part = slice(n * size, (n + 1) * size)
            error = _problem(results[part])
            groups[g] = dict(group_id=f"{batch_id}-g{g:03d}", spec_id=conditions[g]["id"], attempts=attempt + 1, error=error,
                             results=results[part],
                             episodes=[dict(episode_id=j["ids"]["episode_id"], dir=j["folder"]) for j in jobs[part]])
            if error:
                log(f"{groups[g]['group_id']} attempt {attempt + 1} not valid: {error}")
                again += [g] if attempt + 1 < attempts else []
        pending, attempt = again, attempt + 1
    out = [groups[g] for g in sorted(groups)]
    (folder / "groups.json").write_text(json.dumps([{k: v for k, v in g.items() if k != "results"} for g in out], indent=1))
    return out
