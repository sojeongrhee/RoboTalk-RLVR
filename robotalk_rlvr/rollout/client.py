"""The policy of a training rollout: requests to the vLLM server, with everything the trainer needs written down.

RoboTalk's prompt (system, private user turn, images, tool schemas) is sent unchanged and the answer is read as raw text. Every
decision is stored with its prompt and answer token ids, sampling log-probs, seed and images. A request that fails for a reason
outside the policy ends the episode (compat.harness.InferenceInfraError); a refused request (other 4xx, for example a prompt that is
too long) is a failed call of the agent, as in RoboTalk. Standard library only."""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from pathlib import Path
import shutil
import threading
import time
from typing import Any
from urllib import error, request

from ..compat.harness import InferenceInfraError


def sampling_seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


class Answer(str):
    """The text RoboTalk parses, with the note RoboTalk copies into its step record."""

    def __new__(cls, text: str, parser_recovery: str = ""):
        obj = super().__new__(cls, text)
        obj.reasoning_text, obj.parser_recovery = "", parser_recovery
        return obj


def recover_open_tag(text: str) -> tuple[str, str]:
    """RoboTalk's own repair of an answer without <tool_call> (VllmPolicy). Only the returned text changes, not the tokens."""
    candidate, closing = text.strip(), "</tool_call>"
    if candidate.endswith(closing) and "<tool_call>" not in candidate:
        try:
            call = json.loads(candidate[:-len(closing)].strip())
        except json.JSONDecodeError:
            return text, ""
        if (isinstance(call, dict) and set(call) == {"name", "arguments"} and isinstance(call.get("name"), str) and call["name"].strip()
                and isinstance(call.get("arguments"), dict)):
            return "<tool_call>\n" + json.dumps(call, separators=(",", ":")) + "\n</tool_call>", "recovered_missing_open_tool_tag"
    return text, ""


class RolloutPolicy:
    """policy.generate(feature) for one episode. ids: run_id, batch_id, group_id, episode_id, condition."""

    def __init__(self, *, base_url: str, model: str, ids: dict[str, str], folder: Path, sampling: dict[str, Any], timeout: float):
        self.endpoint, self.model, self.ids = base_url.rstrip("/") + "/chat/completions", model, dict(ids)
        self.folder, self.sampling, self.timeout = Path(folder), dict(sampling), float(timeout)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.served: dict[str, list[str | None]] = {}  # per agent: the id of each answered request, None when it was refused

    def _record(self, rec: dict[str, Any]) -> None:
        with self.lock, (self.folder / "decisions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @staticmethod
    def _messages(feature: dict[str, Any], images: list[Path]) -> list[dict[str, Any]]:
        """The messages without the assistant placeholder, image slots filled in order."""
        left, out = list(images), []
        for message in feature["messages"][:-1]:
            content = message.get("content", "")
            if not isinstance(content, list):
                out.append(dict(message))
                continue
            items = []
            for item in content:
                if item.get("type") != "image":
                    items.append(dict(item))
                    continue
                path = left.pop(0)
                mime = mimetypes.guess_type(path.name)[0] or "image/png"
                url = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
                items.append({"type": "image_url", "image_url": {"url": url}})
            out.append({**message, "content": items})
        if left:
            raise ValueError("more images than image slots")
        return out

    def generate(self, feature: dict[str, Any]) -> Answer:
        agent = feature["agent_id"]
        with self.lock:
            mine = self.served.setdefault(agent, [])
            k = len(mine)
            mine.append(None)
        decision_id = f"{self.ids['episode_id']}/{agent}/d{k:03d}"
        folder = self.folder / agent / f"d{k:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        images = []
        for i, src in enumerate(feature.get("image_paths") or []):  # the harness overwrites its view files
            dst = folder / f"img{i}{Path(src).suffix or '.jpg'}"
            shutil.copyfile(src, dst)
            images.append(dict(index=i, path=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
        s = self.sampling
        seed = sampling_seed(self.ids["run_id"], self.ids["group_id"], self.ids["episode_id"], agent, k, 0)
        payload = dict(model=self.model, messages=self._messages(feature, [Path(x["path"]) for x in images]), tools=feature["tool_schemas"],
                       tool_choice="none",  # raw text; the chat template still shows the schemas
                       temperature=float(s["temperature"]), top_p=float(s["top_p"]), top_k=int(s["top_k"]),
                       max_tokens=int(s["max_new_tokens"]), seed=seed, stream=False, logprobs=True, top_logprobs=0,
                       return_token_ids=True, return_tokens_as_token_ids=True, skip_special_tokens=False,
                       chat_template_kwargs={"enable_thinking": False})
        rec = dict(decision_id=decision_id, **self.ids, agent_id=agent, agent_decision_index=k, served_model=self.model,
                   messages=feature["messages"][:-1], tool_schemas=feature["tool_schemas"], images=images,
                   sampling={x: payload[x] for x in ("temperature", "top_p", "top_k", "max_tokens", "seed")}, started=time.time())
        try:
            rec.update(self._read(self._ask(payload)))
        except InferenceInfraError as exc:
            self._record(dict(rec, status="infra_error", error=str(exc)[:2000]))
            raise InferenceInfraError(f"{decision_id}: {exc}") from exc
        except RuntimeError as exc:
            self._record(dict(rec, status="request_error", error=str(exc)[:2000]))
            raise
        text, recovery = recover_open_tag(rec["raw_text"])
        self._record(dict(rec, status="ok", returned_text=text, parser_recovery=recovery or None, finished=time.time()))
        mine[k] = decision_id
        return Answer(text, recovery)

    def _ask(self, payload: dict[str, Any], attempts: int = 2) -> dict[str, Any]:
        """One answer; a failure outside the policy is tried once more with the same request."""
        for attempt in range(attempts):
            try:
                return self._post(payload)
            except InferenceInfraError:
                if attempt + 1 == attempts:
                    raise
                time.sleep(2.0 * (attempt + 1))

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = request.Request(self.endpoint, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except error.HTTPError as exc:
            text = f"vLLM HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:2000]}"
            if exc.code >= 500 or exc.code in (404, 408, 429):  # 404: the adapter is not loaded
                raise InferenceInfraError(text) from exc
            raise RuntimeError(text) from exc
        except OSError as exc:  # no connection, timeout
            raise InferenceInfraError(f"vLLM request failed: {exc}") from exc

    @staticmethod
    def _read(resp: dict[str, Any]) -> dict[str, Any]:
        try:
            choice = resp["choices"][0]
            tokens = (choice.get("logprobs") or {}).get("content") or []
            out = dict(raw_text=choice["message"].get("content") or "", finish_reason=choice.get("finish_reason"),
                       prompt_token_ids=[int(t) for t in resp["prompt_token_ids"]],
                       response_token_ids=[int(t) for t in choice["token_ids"]],
                       sampling_logprobs=[float(c["logprob"]) for c in tokens])
            named = [int(str(c["token"]).split(":", 1)[1]) for c in tokens]  # "token_id:123"
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise InferenceInfraError(f"malformed vLLM answer: {exc}") from exc
        if named != out["response_token_ids"]:
            raise InferenceInfraError("log-probs and tokens of the vLLM answer do not match")
        return out
