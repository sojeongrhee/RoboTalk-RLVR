"""A second GPU for the gradients: a separate process with its own copy of the model.

For every batch it receives the current adapter and its part of the decisions and returns the gradients. It never takes an
optimizer step, so it cannot drift. It is a process and not a thread because two threads that run checkpointed backward passes at
the same time disturb each other's recomputation."""
from __future__ import annotations

import multiprocessing as mp
import traceback


def _serve(conn, cfg, device):
    import torch

    from .policy import NonFiniteError, Policy
    try:
        torch.cuda.set_device(device)
        policy = Policy(cfg, f"cuda:{device}")
        conn.send(("ready",))
    except Exception:
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        msg = conn.recv()
        if msg is None:
            return
        tensors, rows = msg
        try:
            with torch.no_grad():
                for src, (_, dst) in zip(tensors, policy.params, strict=True):
                    dst.copy_(src.to(dst.device))
            policy.optimizer.zero_grad(set_to_none=True)
            loss, report = policy.accumulate(rows)
            grads = [None if p.grad is None else p.grad.detach().float().cpu() for _, p in policy.params]
            conn.send(("ok", loss, report, grads))
        except NonFiniteError as exc:
            conn.send(("nonfinite", str(exc)))
        except Exception:
            conn.send(("error", traceback.format_exc()))
        policy.optimizer.zero_grad(set_to_none=True)


class Replica:
    def __init__(self, cfg, device: int):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, cfg, int(device)), daemon=True, name="gradient-replica")
        self.proc.start()
        child.close()
        self.pending = False
        kind, *rest = self.conn.recv()
        if kind != "ready":
            raise RuntimeError(f"the gradient replica did not start:\n{rest[0]}")

    def submit(self, tensors, rows):
        self.conn.send((tensors, rows))
        self.pending = True

    def collect(self):
        from .policy import NonFiniteError
        kind, *rest = self.conn.recv()
        self.pending = False
        if kind == "ok":
            return rest
        raise (NonFiniteError if kind == "nonfinite" else RuntimeError)(f"gradient replica: {rest[0]}")

    def drain(self):
        if self.pending:
            try:
                self.collect()
            except Exception:
                pass

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass
        self.proc.join(timeout=60)
        if self.proc.is_alive():
            self.proc.kill()
