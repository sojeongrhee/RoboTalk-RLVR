"""The policy: a frozen Qwen3-VL base with one trainable LoRA adapter, the RL loss and one optimizer step per batch.

  l_s = -A_d log pi(y_s) + KL (exp(r_s) - r_s - 1),   r_s = log pi_ref(y_s) - log pi(y_s)         for every response token s
  L   = sum_d w_d (1 / TOKEN_NORM) sum_s l_s                                                      (A_d, w_d: reward/advantage.py)

pi_ref is a frozen copy of the start adapter (the sft15 policy). All gradients of the batch are added, their global norm is clipped
once, then the optimizer takes one step."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from . import shared_prefix

POLICY, REFERENCE = "shared", "ref"
TOKEN_NORM = 32


class NonFiniteError(RuntimeError):
    pass


@dataclass
class Row:
    """One decision to train on."""
    decision: dict[str, Any]   # the stored request: token ids, sampling log-probs, images
    group_id: str
    agent_id: str
    coordinator: str           # the coordinator slot of the start condition
    advantage: float
    weight: float

    @property
    def id(self):
        return self.decision["decision_id"]

    @property
    def n_tokens(self):
        return len(self.decision["prompt_token_ids"]) + len(self.decision["response_token_ids"])


def token_losses(lp, ref, advantage, kl_coef):
    """(l_s, KL term) per token."""
    r = ref.detach() - lp
    kl = r.exp() - r - 1.0
    return -float(advantage) * lp + kl_coef * kl, kl


def _pin_resolution(processor, pixels):
    """Every image is resized to exactly this area, as in RoboTalk's SFT dataset."""
    ip = processor.image_processor
    for attr in ("min_pixels", "max_pixels"):
        if getattr(ip, attr, None) is not None:
            setattr(ip, attr, pixels)
    size = getattr(ip, "size", None)
    for edge in ("shortest_edge", "longest_edge") if size is not None else ():
        if isinstance(size, dict):
            if edge in size:
                size[edge] = pixels
        elif getattr(size, edge, None) is not None:
            setattr(size, edge, pixels)


class Policy:
    def __init__(self, cfg: dict[str, Any], device: str, log=print):
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        m, o = cfg["model"], cfg["optim"]
        self.cfg, self.log, self.device = cfg, log, torch.device(device)
        self.kl_coef = float(cfg["loss"]["kl_coef"])
        self.processor = AutoProcessor.from_pretrained(m["base"], revision=m["base_revision"])
        _pin_resolution(self.processor, int(m["image_pixels"]))
        base = AutoModelForImageTextToText.from_pretrained(m["base"], revision=m["base_revision"], dtype=torch.bfloat16,
                                                           attn_implementation=m["attn_implementation"]).to(self.device)
        base.config.use_cache = False
        self._hf, self._gc_on = base, False
        self.gc_always = bool(m["gradient_checkpointing"])
        self.gc_min_tokens = int(m["gradient_checkpointing_min_tokens"])
        base.enable_input_require_grads()
        if self.gc_always:
            self._set_gc(True)
        self.prefix_max_rows = int(m["shared_prefix_max_rows"])
        self.prefix_min_tokens = int(m["shared_prefix_min_tokens"])
        self.prefix_max_tokens = int(m["shared_prefix_max_tokens"])

        self.model = PeftModel.from_pretrained(base, m["init_adapter"], adapter_name=POLICY, is_trainable=True)
        self.model.load_adapter(m["init_adapter"], adapter_name=REFERENCE, is_trainable=False)
        self.model.train()
        for mod in self.model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        self.model.set_adapter(POLICY)
        self.params = [(n, p) for n, p in self.model.named_parameters() if "lora_" in n and f".{POLICY}." in n]
        self.ref_params = [(n, p) for n, p in self.model.named_parameters() if "lora_" in n and f".{REFERENCE}." in n]
        self._ownership()
        mine = {n.replace(f".{POLICY}.", "."): p for n, p in self.params}
        ref = {n.replace(f".{REFERENCE}.", "."): p for n, p in self.ref_params}
        if not mine or set(mine) != set(ref) or any(not torch.equal(mine[k], ref[k]) for k in mine):
            raise RuntimeError("the reference adapter differs from the start policy")

        warm = int(o["warmup_steps"])
        self.optimizer = torch.optim.AdamW([p for _, p in self.params], lr=float(o["lr"]), betas=tuple(o["betas"]), eps=float(o["eps"]),
                                           weight_decay=float(o["weight_decay"]))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda s: min(1.0, (s + 1) / warm) if warm > 0 else 1.0)
        self.max_grad_norm = float(o["max_grad_norm"])
        self.updates = 0
        self.image_token_id = self.model.config.image_token_id
        self.merge = int(getattr(self.processor.image_processor, "merge_size", 2))

    def _ownership(self):
        """peft's set_adapter changes requires_grad: the policy adapter is trainable, the reference never."""
        for _, p in self.params:
            p.requires_grad_(True)
        for _, p in self.ref_params:
            p.requires_grad_(False)

    @contextlib.contextmanager
    def reference(self):
        """Inside the block the model is pi_ref."""
        self.model.set_adapter(REFERENCE)
        try:
            yield
        finally:
            self.model.set_adapter(POLICY)
            self._ownership()

    def _set_gc(self, on):
        if on != self._gc_on:
            if on:
                self._hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                self._hf.gradient_checkpointing_disable()
            self._gc_on = on

    # ---------------------------------------------------------------- one decision

    def sample(self, d):
        """Model inputs from the exact token ids and images of the stored request."""
        from PIL import Image
        images = []
        for im in d["images"]:
            if hashlib.sha256(Path(im["path"]).read_bytes()).hexdigest() != im["sha256"]:
                raise RuntimeError(f"{d['decision_id']}: image {im['path']} has changed")
            with Image.open(im["path"]) as img:
                images.append(img.convert("RGB"))
        prompt, resp = list(d["prompt_token_ids"]), list(d["response_token_ids"])
        n_image_tokens = prompt.count(self.image_token_id)
        out = {}
        if images:
            px = self.processor.image_processor(images=images, return_tensors="pt")
            grid = px["image_grid_thw"]
            if int((grid.prod(-1) // self.merge ** 2).sum()) != n_image_tokens:
                raise RuntimeError(f"{d['decision_id']}: the image tokens of the prompt do not match the images")
            out["pixel_values"] = px["pixel_values"].to(self.device, dtype=torch.bfloat16)
            out["image_grid_thw"] = grid.to(self.device)
        elif n_image_tokens:
            raise RuntimeError(f"{d['decision_id']}: image tokens without images")
        ids = torch.tensor([prompt + resp], dtype=torch.long, device=self.device)
        out.update(input_ids=ids, attention_mask=torch.ones_like(ids), n_resp=len(resp),
                   resp_ids=torch.tensor(resp, dtype=torch.long, device=self.device))
        return out

    def forward(self, **kw):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(**kw)

    @staticmethod
    def logprobs(logits, resp_ids):
        """log pi of every response token from the logits of the last n_resp + 1 positions."""
        return torch.log_softmax(logits[0, :-1].float(), dim=-1).gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)

    def _row_logprobs(self, s):
        kw = {k: s[k] for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw") if k in s}
        return self.logprobs(self.forward(**kw, logits_to_keep=s["n_resp"] + 1, use_cache=False).logits, s["resp_ids"])

    def _single_row(self, row, total, report):
        s = self.sample(row.decision)
        with torch.no_grad(), self.reference():
            ref = self._row_logprobs(s)
        if not self.gc_always:
            self._set_gc(row.n_tokens >= self.gc_min_tokens)
        self.backward(row, self._row_logprobs(s), ref, total, report)

    def backward(self, row, lp, ref, total, report):
        tok, kl = token_losses(lp, ref.to(lp.device, lp.dtype), row.advantage, self.kl_coef)
        loss = row.weight * tok.sum() / TOKEN_NORM
        if not torch.isfinite(loss):
            raise NonFiniteError(f"nonfinite loss at {row.id}")
        loss.backward()
        total[0] += float(loss.item())
        diff = (lp.detach() - torch.tensor(row.decision["sampling_logprobs"], device=lp.device)).abs()
        report.append(dict(decision_id=row.id, n_tokens=int(lp.numel()), kl=float(kl.detach().mean()), mean_abs=float(diff.mean()),
                           max_abs=float(diff.max())))

    # ---------------------------------------------------------------- gradients of many decisions

    def prefix_sets(self, rows):
        """Rows of the same (start condition, agent) share a long prompt prefix; at most prefix_max_rows per set."""
        by = {}
        for r in rows:
            by.setdefault((r.group_id, r.agent_id), []).append(r)
        out = []
        for rs in by.values():
            n = -(-len(rs) // self.prefix_max_rows)
            k = -(-len(rs) // n)
            out += [rs[i:i + k] for i in range(0, len(rs), k)]
        return out

    def accumulate(self, rows):
        """Add the gradients of `rows` to .grad. Returns (loss, per-decision report)."""
        total, report = [0.0], []
        with torch.cuda.device(self.device):
            for rs in self.prefix_sets(rows):
                for r in [r for r in rs if r.n_tokens >= self.prefix_max_tokens]:  # too long to keep two graphs in memory
                    self._single_row(r, total, report)
                rs = [r for r in rs if r.n_tokens < self.prefix_max_tokens]
                plan = None if len(rs) < 2 else shared_prefix.plan([r.decision for r in rs], self.image_token_id, self.prefix_min_tokens)
                if plan is None:
                    for r in rs:
                        self._single_row(r, total, report)
                else:
                    shared_prefix.accumulate(self, rs, plan, total, report)
        return total[0], report

    def _two_devices(self, rows, replica, replica_cost):
        """Split the sets by token count between this GPU and the replica and add both gradients."""
        halves, load, cost = ([], []), [0.0, 0.0], (1.0, float(replica_cost))
        size = lambda rs: shared_prefix.n_tokens([r.decision for r in rs])  # noqa: E731
        for rs in sorted(self.prefix_sets(rows), key=lambda rs: -size(rs)):
            n = size(rs)
            i = 0 if load[0] + n * cost[0] <= load[1] + n * cost[1] else 1
            halves[i].extend(rs)
            load[i] += n * cost[i]
        order = lambda r: (r.group_id, r.agent_id, r.id)  # noqa: E731
        replica.submit([p.detach().cpu() for _, p in self.params], sorted(halves[1], key=order))
        try:
            loss, report = self.accumulate(sorted(halves[0], key=order))
        except BaseException:
            replica.drain()
            raise
        loss2, report2, grads = replica.collect()
        with torch.no_grad():
            for (_, p), g in zip(self.params, grads, strict=True):
                if g is not None:
                    g = g.to(device=p.device, dtype=p.dtype)
                    p.grad = g if p.grad is None else p.grad.add_(g)
        return loss + loss2, report + report2

    def gradients(self, rows, replica=None, replica_cost=1.0):
        """Gradient of L over all rows, in .grad. The conditions of each coordinator slot are summed separately first, so the
        result does not depend on how the two halves are interleaved."""
        self.optimizer.zero_grad(set_to_none=True)
        rows = sorted(rows, key=lambda r: r.id)
        loss, report, parts = 0.0, [], []
        for slot in ("agent_0", "agent_1"):
            some = [r for r in rows if r.coordinator == slot]
            if not some:
                continue
            x, rep = self.accumulate(some) if replica is None else self._two_devices(some, replica, replica_cost)
            loss += x
            report += rep
            parts.append([p.grad for _, p in self.params])
            self.optimizer.zero_grad(set_to_none=True)
        for i, (_, p) in enumerate(self.params):
            gs = [g[i] for g in parts if g[i] is not None]
            p.grad = gs[0] + gs[1] if len(gs) == 2 else gs[0] if gs else None
        return loss, sorted(report, key=lambda x: x["decision_id"])

    def step(self, zero_ok=False):
        """Clip the global norm once and take one optimizer step. Returns the norm before clipping and the size of the step.
        A zero gradient is an error unless zero_ok: the adapter would not be connected to the loss."""
        grads = [p.grad for _, p in self.params if p.grad is not None]
        norm = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads))) if grads else 0.0
        if not math.isfinite(norm):
            raise NonFiniteError("nonfinite gradient norm")
        if norm == 0.0 and not zero_ok:
            raise RuntimeError("the batch has no gradient")
        before = [p.detach().clone() for _, p in self.params]
        torch.nn.utils.clip_grad_norm_([p for _, p in self.params], self.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.updates += 1
        delta = math.sqrt(sum(float(((p.detach() - b).float() ** 2).sum()) for (_, p), b in zip(self.params, before)))
        return norm, delta

    # ---------------------------------------------------------------- files

    def save(self, folder) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(folder), selected_adapters=[POLICY])
        sub = folder / POLICY
        return sub if (sub / "adapter_config.json").exists() else folder

    def state(self):
        return dict(optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(), updates=self.updates,
                    rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))

    def restore(self, state, adapter):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        res = set_peft_model_state_dict(self.model, load_file(str(Path(adapter) / "adapter_model.safetensors")), adapter_name=POLICY)
        if getattr(res, "unexpected_keys", None):
            raise RuntimeError(f"unexpected keys in {adapter}")
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.updates = int(state["updates"])
        r = state["rng"]
        random.setstate(r["python"])
        np.random.set_state(r["numpy"])
        torch.set_rng_state(r["torch"])
        torch.cuda.set_rng_state_all(r["cuda"])
