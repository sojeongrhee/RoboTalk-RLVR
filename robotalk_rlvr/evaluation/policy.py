"""The policy of an evaluation episode: RoboTalk's own vLLM client, with three additions: the robot cards (when asked for), a check
that no input image is black, and failed requests that are not the policy's end the episode instead of counting as a rejected call."""
from __future__ import annotations

from collections import Counter
import copy
import ctypes
from http.client import HTTPException
import os
from threading import Lock
from urllib.error import HTTPError

from ..compat.harness import InferenceInfraError
from ..l1.robots import add_card

MESA = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
# Software rendering for the simulator processes: the evaluation images then do not depend on the GPU or its driver.
SOFTWARE_RENDERING = dict(__EGL_VENDOR_LIBRARY_FILENAMES=MESA, LIBGL_ALWAYS_SOFTWARE="1", EGL_PLATFORM="surfaceless", LP_NUM_THREADS="1",
                          MUJOCO_EGL_DEVICE_ID=None, CUDA_VISIBLE_DEVICES=None)


def _outside_the_policy(exc: Exception, generate_code) -> bool:
    """Whether a failed VllmPolicy.generate is an infrastructure failure. The client wraps urllib's errors in RuntimeError."""
    cause = exc.__cause__ if exc.__cause__ is not None else exc
    if isinstance(cause, HTTPError):
        return cause.code >= 500 or cause.code in (401, 403, 404, 408, 429)  # a 400 is the policy's: prompt too long, too many images
    if isinstance(cause, (OSError, HTTPException)):
        return True
    # Broken JSON can be the server's or the model's. The client has a `message` only after a complete answer of the server.
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is generate_code:
            return not isinstance(tb.tb_frame.f_locals.get("message"), dict)
        tb = tb.tb_next
    return False


class EvaluationPolicy:
    def __init__(self, lse, args, *, model: str, base_url: str, cards: dict[str, str] | None):
        args = copy.copy(args)
        args.vllm_model, args.vllm_base_url = model, base_url
        self.client, self.cards = lse.VllmPolicy(args), cards
        self.lock, self.calls, self.errors = Lock(), Counter(), Counter()

    def generate(self, feature):
        from PIL import Image
        agent = feature["agent_id"]
        for path in feature["image_paths"]:
            with Image.open(path) as image:
                if image.convert("RGB").getbbox() is None:
                    raise InferenceInfraError(f"{agent}: black input image {path}")
        if self.cards is not None:
            feature = add_card(feature, self.cards[agent])
        with self.lock:
            self.calls[agent] += 1
        try:
            return self.client.generate(feature)
        except Exception as exc:
            if _outside_the_policy(exc, self.client.generate.__code__):
                raise InferenceInfraError(f"{agent}: {type(exc).__name__}: {exc}") from exc
            with self.lock:
                self.errors[agent] += 1
            raise

    def counts(self):
        return dict(calls=dict(self.calls), policy_errors=dict(self.errors))


def _address(pointer):
    return ctypes.cast(pointer, ctypes.c_void_p).value


def watch_camera(executor):
    """Make the simulator's own EGL context current before every picture, and stop the episode on a black one."""
    from OpenGL import EGL
    native, counts = executor._render_camera, dict(frames=0, context_changed=0)

    def render(camera_name):
        try:
            context = executor.runner._ensure_offscreen_render_context()
            gl = context.gl_ctx
            expected = _address(gl._context)
            counts["context_changed"] += _address(EGL.eglGetCurrentContext()) != expected
            gl.make_current()
            if expected is None or _address(EGL.eglGetCurrentContext()) != expected:
                raise RuntimeError("the simulator's context is not current")
            if "renderer" not in counts:
                lib = ctypes.CDLL("libGL.so.1")
                lib.glGetString.argtypes, lib.glGetString.restype = [ctypes.c_uint], ctypes.c_char_p
                counts["renderer"] = (lib.glGetString(0x1F01) or b"").decode()
                if os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1" and "llvmpipe" not in counts["renderer"].lower():
                    raise RuntimeError(f"expected Mesa llvmpipe, got {counts['renderer']!r}")
        except Exception as exc:
            raise InferenceInfraError(f"{camera_name}: {exc}") from exc
        frame = native(camera_name)
        counts["frames"] += 1
        if not frame.any():
            raise InferenceInfraError(f"{camera_name}: black picture")
        return frame

    executor._render_camera = render
    return counts
