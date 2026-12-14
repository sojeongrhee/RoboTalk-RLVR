"""Run the common prompt prefix of several decisions forward once.

The decisions of one agent in the rollouts of one start condition share a long prompt prefix (system prompt, tools, task, first
images). Instead of running it once per decision:
  1. the prefix (tokens [0, P)) runs forward once with gradients; its keys and values are kept for every layer,
  2. every decision runs only its suffix on top of float32 leaf copies of them and runs backward; the gradients that reach the
     prefix are collected in the leaves,
  3. one backward pass through the prefix with the collected gradients.
By the chain rule this is the gradient of the separate runs; only the order of floating-point operations differs.

P ends before the first token that differs, before the first image that differs, never inside an image, and before the last prompt
token (the first response token is predicted inside the suffix).

Qwen3-VL takes four rows of position ids. The first row is the plain token index here: with its default, the flash-attention code
treats a suffix on top of a cache as packed sequences. The three M-RoPE rows are computed over the whole sequence and cut."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Plan:
    length: int     # P
    n_images: int   # images inside [0, P)


def _image_spans(ids, image_token_id):
    m = np.concatenate([[False], np.asarray(ids) == image_token_id, [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def _common_tokens(prompts):
    P = min(len(p) for p in prompts) - 1
    first = np.asarray(prompts[0][:P])
    for p in prompts[1:]:
        differs = np.nonzero(first[:P] != np.asarray(p[:P]))[0]
        if len(differs):
            P = int(differs[0])
    return P


def plan(decisions, image_token_id, min_tokens):
    """The shared prefix, or None when it is shorter than min_tokens."""
    P = _common_tokens([d["prompt_token_ids"] for d in decisions])
    reference = decisions[0].get("images") or []
    for d in decisions:
        spans, images = _image_spans(d["prompt_token_ids"], image_token_id), d.get("images") or []
        if len(spans) != len(images):
            return None
        for j, (start, end) in enumerate(spans):
            if start >= P:
                break
            if end > P or j >= len(reference) or images[j]["sha256"] != reference[j]["sha256"]:
                P = start
                break
    if P < min_tokens:
        return None
    return Plan(P, sum(end <= P for _, end in _image_spans(decisions[0]["prompt_token_ids"], image_token_id)))


def n_tokens(decisions):
    """Tokens that are run for a set: the prefix once and every suffix (used to balance the two GPUs)."""
    lens = [len(d["prompt_token_ids"]) + len(d["response_token_ids"]) for d in decisions]
    if len(decisions) < 2:
        return sum(lens)
    P = _common_tokens([d["prompt_token_ids"] for d in decisions])
    return P + sum(n - P for n in lens)


def _positions(policy, s):
    pos, _ = policy._hf.model.get_rope_index(s["input_ids"], s.get("image_grid_thw"), None, attention_mask=s["attention_mask"])
    n = s["input_ids"].shape[1]
    return torch.cat([torch.arange(n, device=pos.device, dtype=pos.dtype).view(1, 1, n), pos], 0)


def _images(s, plan, merge, *, prefix):
    if "pixel_values" not in s:
        return {}
    grid, cut = s["image_grid_thw"], plan.n_images
    split = int(sum(grid.prod(-1).tolist()[:cut]))
    px, g = (s["pixel_values"][:split], grid[:cut]) if prefix else (s["pixel_values"][split:], grid[cut:])
    return {"pixel_values": px, "image_grid_thw": g} if len(g) else {}


def _cache(keys_values, dtype):
    from transformers.cache_utils import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(keys_values):
        c.update(k.to(dtype), v.to(dtype), i)
    return c


def _run_prefix(policy, s, pos, plan):
    P = plan.length
    out = policy.forward(input_ids=s["input_ids"][:, :P], position_ids=pos[:, :, :P], use_cache=True, logits_to_keep=1,
                         **_images(s, plan, policy.merge, prefix=True))
    return [(layer.keys, layer.values) for layer in out.past_key_values.layers]


def _run_suffix(policy, s, pos, plan, keys_values, dtype):
    P, n = plan.length, s["input_ids"].shape[1]
    out = policy.forward(input_ids=s["input_ids"][:, P:], position_ids=pos[:, :, P:], past_key_values=_cache(keys_values, dtype),
                         use_cache=True, cache_position=torch.arange(P, n, device=s["input_ids"].device),
                         logits_to_keep=s["n_resp"] + 1, **_images(s, plan, policy.merge, prefix=False))
    return policy.logprobs(out.logits, s["resp_ids"])


def accumulate(policy, rows, plan, total, report):
    P = plan.length
    policy._set_gc(False)  # a checkpointed suffix would append to its cache again when it is recomputed
    try:
        with torch.no_grad(), policy.reference():  # log pi_ref first, before any graph exists
            s = policy.sample(rows[0].decision)
            kv = _run_prefix(policy, s, _positions(policy, s), plan)
            refs = []
            for r in rows:
                s = policy.sample(r.decision)
                refs.append(_run_suffix(policy, s, _positions(policy, s), plan, kv, kv[0][0].dtype).detach())
            del kv, s
        s0 = policy.sample(rows[0].decision)
        pos0, ids0 = _positions(policy, s0), s0["input_ids"]
        roots = _run_prefix(policy, s0, pos0, plan)
        dtype = roots[0][0].dtype
        leaves = [(k.detach().float().requires_grad_(True), v.detach().float().requires_grad_(True)) for k, v in roots]
        for r, ref in zip(rows, refs, strict=True):
            s = policy.sample(r.decision)
            pos = _positions(policy, s)
            if not torch.equal(s["input_ids"][:, :P], ids0[:, :P]) or not torch.equal(pos[:, :, :P], pos0[:, :, :P]):
                raise RuntimeError(f"{r.id}: its prefix differs from the shared one")
            policy.backward(r, _run_suffix(policy, s, pos, plan, leaves, dtype), ref, total, report)
        pairs = [(root, leaf.grad.to(root.dtype)) for rs, ls in zip(roots, leaves) for root, leaf in zip(rs, ls) if leaf.grad is not None]
        if pairs:
            torch.autograd.backward([a for a, _ in pairs], [b for _, b in pairs])
    finally:
        if policy.gc_always:
            policy._set_gc(True)
