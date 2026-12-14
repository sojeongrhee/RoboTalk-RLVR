"""A vLLM server as a child process (standard library only)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib import error, request


def visible_device(index: int | None) -> str | None:
    """The physical GPU behind an index into this process's visible GPUs."""
    if index is None:
        return None
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    return visible[int(index)] if visible else str(int(index))


class Server:
    def __init__(self, python: Path, args: list[str], *, port: int, device: int | None, log_dir: Path, cache: Path, env=None):
        self.bin, self.port, self.log_dir = Path(python).parent, int(port), Path(log_dir)
        self.url, self.base_url = f"http://127.0.0.1:{self.port}", f"http://127.0.0.1:{self.port}/v1"
        self.argv = [str(self.bin / "vllm"), "serve", *args, "--host", "127.0.0.1", "--port", str(self.port)]
        self.env = dict(os.environ, PATH=f"{self.bin}:{os.environ.get('PATH', '')}", VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_NO_USAGE_STATS="1",
                        DO_NOT_TRACK="1", VLLM_CACHE_ROOT=str(Path(cache) / "vllm"), TRITON_CACHE_DIR=str(Path(cache) / "triton"), **(env or {}))
        self.env.pop("PYTHONPATH", None)
        if device is not None:
            self.env["CUDA_VISIBLE_DEVICES"] = visible_device(device)
        self.proc = None

    def _http(self, path: str, body=None, timeout: float = 600):
        data = None if body is None else json.dumps(body).encode()
        req = request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode()
        except error.HTTPError as exc:
            return exc.code, exc.read().decode(errors="replace")

    def healthy(self) -> bool:
        try:
            return self._http("/health", timeout=5)[0] == 200
        except OSError:
            return False

    def start(self, timeout: float = 1800) -> "Server":
        if self.healthy():
            raise RuntimeError(f"a server already answers on port {self.port}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = self.log_dir / "vllm_server.log"
        with open(log, "a") as f:
            self.proc = subprocess.Popen(self.argv, env=self.env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM ended with code {self.proc.returncode}, see {log}")
            if self.healthy():
                return self
            time.sleep(3)
        self.stop()
        raise RuntimeError(f"vLLM did not start within {timeout} s, see {log}")

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()

    def load_adapter(self, name: str, path: Path) -> None:
        code, body = self._http("/v1/load_lora_adapter", dict(lora_name=name, lora_path=str(Path(path).resolve())))
        if code != 200:
            raise RuntimeError(f"adapter {name} was not loaded: HTTP {code} {body[:500]}")

    def unload_adapter(self, name: str) -> None:
        code, body = self._http("/v1/unload_lora_adapter", dict(lora_name=name))
        if code != 200:
            raise RuntimeError(f"adapter {name} was not unloaded: HTTP {code} {body[:500]}")


def training_server(cfg: dict, python: Path, log_dir: Path, cache: Path) -> Server:
    """The server of the RL rollouts: adapters are exchanged after every update."""
    m, v = cfg["model"], cfg["vllm"]
    px = int(m["image_pixels"])
    args = [m["base"], "--revision", m["base_revision"], "--tokenizer-revision", m["base_revision"], "--served-model-name", "base",
            "--dtype", "bfloat16", "--max-model-len", v["max_model_len"], "--gpu-memory-utilization", v["gpu_memory_utilization"],
            "--max-num-seqs", v["max_num_seqs"], "--enable-prefix-caching",
            "--limit-mm-per-prompt", json.dumps({"image": int(v["max_images_per_prompt"])}),
            "--mm-processor-kwargs", json.dumps({"min_pixels": px, "max_pixels": px}),
            "--enable-lora", "--max-loras", v["max_loras"], "--max-lora-rank", v["max_lora_rank"], "--max-cpu-loras", 4,
            "--generation-config", "vllm", "--seed", v["seed"], "--enforce-eager", "--attention-backend", "TRITON_ATTN"]
    return Server(python, [str(a) for a in args], port=v["port"], device=v["cuda_device"], log_dir=log_dir, cache=cache,
                  env=dict(VLLM_ALLOW_RUNTIME_LORA_UPDATING="True", HF_HUB_OFFLINE="1"))
