#!/usr/bin/env python3
"""Montage engine: open-source AI video generation + MoviePy/FFmpeg assembly.

End-to-end pipeline (see ``run_pipeline.yml``)::

    scene1.png ──► [AI image-to-video] ──► scene clips ──┐
                                                         ├─► templates / transitions
    output.mp3 ──────────────────────────────────────────┘   / effects (MoviePy)
                                                             │
                                        final.mp4  ◄── 1920x1080, H.264, high bitrate (FFmpeg)

AI generation backends (``--backend``)
-------------------------------------
``diffusers``
    *True local open-source generation.* Loads an open image-to-video model
    with Diffusers (default:
    ``stabilityai/stable-video-diffusion-img2vid-xt``, Apache-2.0 Diffusers
    code / openly available weights) and runs it on a GPU (CUDA/MPS). Other
    open I2V families are supported via ``--model-id`` (CogVideoX-I2V,
    Wan2.1-I2V, LTX-Video). Requires the GPU stack in ``requirements-ai.txt``.
    Selecting this backend explicitly is strict: if it cannot run, the engine
    fails instead of silently pretending something else is AI.
``hf-inference``
    POSTs the still image to the Hugging Face Inference API
    (``router.huggingface.co/hf-inference/models/<model-id>``) using
    ``HF_TOKEN`` and validates that the response really is an MP4 (``ftyp``
    signature + ffprobe), exactly like the old shell step did.
``auto`` (default)
    Tries ``diffusers`` (only when a GPU is really available), then
    ``hf-inference`` (only when a token is present), then falls back to
    camera-motion synthesis (Ken Burns zoom/pan over the still). Every
    fallback is logged loudly and recorded in the JSON report -- the Ken Burns
    fallback is *not* AI and is never reported as such. ``--strict-ai``
    turns "no AI clip could be produced" into a hard failure (exit 3).
``kenburns``
    Never calls a model; synthesises motion from the still(s). Useful for
    fast local previews and for CPU-only machines.

Montage
-------
* Visual templates (``--template cinematic|dynamic|minimal``) control the
  colour grade, letterbox bars, zoom range, fade lengths, allowed camera
  effects and transition style.
* Transitions: ``crossfade`` (overlapping frame-domain blend -- mask alpha
  is dropped by MoviePy 2.x's writer, so blending is done per frame),
  ``fade-black`` or ``cut`` (``--transition``, template supplies defaults).
* Effects rotate per segment: zoom-in, zoom-out, pan-left, pan-right
  (eased), plus the template grade and letterbox.
* Audio sync: the timeline length is driven by ``output.mp3`` -- segment
  durations are distributed over the narration length, the audio is trimmed
  to the picture and faded in/out. Without audio, each still gets
  ``--segment-duration`` seconds and each clip keeps its natural length.
* Export: 1920x1080 (``--width/--height``), 30 fps, H.264, 12000k video /
  192k AAC audio (``--video-bitrate/--audio-bitrate``), ``yuv420p``,
  ``+faststart``. The result is re-probed with ffprobe and the step fails if
  it is not really 1080p H.264.

Examples
--------
    # Full automatic production (what CI runs):
    python3 montage_engine.py --image scene1.png --audio output.mp3 \
        --output final.mp4 --template cinematic --backend auto

    # True local open-source AI on a GPU workstation:
    pip install -r requirements-ai.txt
    python3 montage_engine.py --image scene1.png --audio output.mp3 \
        --backend diffusers --strict-ai

    # Montage existing clips, no generation:
    python3 montage_engine.py --video scene1.mp4 --audio output.mp3

    # Plan only (no render):
    python3 montage_engine.py --image scene1.png --dry-run

Exit codes: 0 ok, 2 bad input/usage, 3 strict-AI failure, 4 render/export
failure, 1 generic failure.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

VERSION = "1.0.0"

EXIT_OK = 0
EXIT_GENERIC = 1
EXIT_USAGE = 2
EXIT_AI = 3
EXIT_RENDER = 4

log = logging.getLogger("montage_engine")

# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    name: str
    description: str
    letterbox_fraction: float  # fraction of height for *each* bar (0 = off)
    contrast: float
    saturation: float
    brightness: float
    effects: tuple
    max_zoom: float
    transition: str
    transition_duration: float  # seconds
    fade_in: float
    fade_out: float


TEMPLATES = {
    "cinematic": Template(
        name="cinematic",
        description="Letterbox bars, gentle grade, slow zooms, long crossfades",
        letterbox_fraction=0.06,
        contrast=1.08,
        saturation=0.92,
        brightness=0.98,
        effects=("zoom-in", "zoom-out", "pan-right", "pan-left"),
        max_zoom=1.15,
        transition="crossfade",
        transition_duration=0.8,
        fade_in=1.0,
        fade_out=1.2,
    ),
    "dynamic": Template(
        name="dynamic",
        description="Punchy grade, deep zooms/pans, short crossfades, no bars",
        letterbox_fraction=0.0,
        contrast=1.15,
        saturation=1.25,
        brightness=1.03,
        effects=("zoom-in", "zoom-out", "pan-right", "pan-left"),
        max_zoom=1.30,
        transition="crossfade",
        transition_duration=0.5,
        fade_in=0.6,
        fade_out=0.8,
    ),
    "minimal": Template(
        name="minimal",
        description="Clean frame, neutral grade, gentle zoom, fade-through-black",
        letterbox_fraction=0.0,
        contrast=1.02,
        saturation=1.0,
        brightness=1.0,
        effects=("zoom-in",),
        max_zoom=1.06,
        transition="fade-black",
        transition_duration=0.6,
        fade_in=0.8,
        fade_out=1.0,
    ),
}

TRANSITIONS = ("crossfade", "fade-black", "cut")
BACKENDS = ("auto", "diffusers", "hf-inference", "kenburns")

DEFAULT_MODEL_ID = "stabilityai/stable-video-diffusion-img2vid-xt"
# Per-model generation defaults. Only parameters a pipeline actually accepts
# (checked via inspect.signature) are forwarded, so this table is safe for
# pipelines that do not take e.g. motion_bucket_id.
MODEL_DEFAULTS = {
    "stable-video-diffusion": {"num_frames": 25, "fps": 7, "steps": 25, "motion_bucket_id": 127},
    "cogvideox": {"num_frames": 49, "fps": 8, "steps": 50},
    "wan": {"num_frames": 81, "fps": 16, "steps": 50},
    "ltx-video": {"num_frames": 97, "fps": 24, "steps": 40},
}
DEFAULT_PROMPT = "cinematic natural motion, stable camera, high quality"


class AIError(RuntimeError):
    """An explicitly requested / strict AI backend could not produce a clip."""


class RenderError(RuntimeError):
    """Montage assembly or export failed."""


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


@dataclass
class Config:
    images: list = field(default_factory=list)          # list[Path]
    videos: list = field(default_factory=list)          # list[Path]
    audio: object = None                                 # Path | None
    output: Path = Path("final.mp4")
    workdir: Path = Path("montage_work")
    template_name: str = "cinematic"
    transition: object = None                            # str | None -> template default
    transition_duration: object = None                   # float | None -> template default
    backend: str = "auto"
    model_id: str = DEFAULT_MODEL_ID
    prompt: str = ""
    negative_prompt: str = ""
    seed: int = 42
    ai_num_frames: object = None
    ai_fps: object = None
    ai_steps: object = None
    ai_timeout: int = 300
    allow_cpu_ai: bool = False
    strict_ai: bool = False
    width: int = 1920
    height: int = 1080
    fps: int = 30
    video_bitrate: str = "12000k"
    audio_bitrate: str = "192k"
    preset: str = "medium"
    segment_duration: float = 5.0
    title: str = ""
    subtitle: str = ""
    audio_volume: float = 1.0
    audio_fade_in: float = 0.3
    audio_fade_out: float = 0.5
    dry_run: bool = False
    ai_backend_used: str = ""  # set by generate_ai_clip: "diffusers" | "hf-inference"
    warnings: list = field(default_factory=list)

    @property
    def template(self) -> Template:
        return TEMPLATES[self.template_name]

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        log.warning(message)


def _split_paths(values):
    """Accept repeated flags and comma-separated values."""
    out = []
    for value in values or []:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                out.append(Path(part))
    return out


# --------------------------------------------------------------------------
# Small media helpers (ffprobe / MP4 validation, ported from the old CI step)
# --------------------------------------------------------------------------


def probe_media(path) -> dict:
    """Return ffprobe JSON for *path* ({} when ffprobe is unavailable)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {}
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_format", "-show_streams",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        return json.loads(proc.stdout or "{}")
    except Exception:  # noqa: BLE001 - probing is best-effort diagnostics
        return {}


def media_duration(path) -> float:
    info = probe_media(path)
    try:
        return float(info.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        return 0.0


def is_valid_mp4(path) -> bool:
    """Non-empty file with an ``ftyp`` box and (when probeable) a video stream."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(8)
    except OSError:
        return False
    if len(head) < 8 or head[4:8] != b"ftyp":
        return False
    if shutil.which("ffprobe"):
        info = probe_media(path)
        fmt = str(info.get("format", {}).get("format_name", ""))
        if fmt and not any(t in fmt for t in ("mp4", "mov", "m4a", "3gp", "mj2")):
            return False
        streams = info.get("streams", [])
        return any(s.get("codec_type") == "video" for s in streams)
    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
            capture_output=True, timeout=120,
        )
        return proc.returncode == 0
    return True


# --------------------------------------------------------------------------
# MoviePy compatibility layer (v2 preferred, v1 tolerated)
# --------------------------------------------------------------------------

_MP = None  # cached namespace dict, see load_moviepy()


def load_moviepy():
    global _MP
    if _MP is not None:
        return _MP
    try:
        import moviepy  # v2: `from moviepy import VideoFileClip, ...`
        from moviepy import (AudioFileClip, CompositeVideoClip, ImageClip,
                               VideoClip, VideoFileClip, concatenate_videoclips)
    except Exception:  # noqa: BLE001
        try:
            from moviepy.editor import (AudioFileClip, CompositeVideoClip,
                                          ImageClip, VideoClip, VideoFileClip,
                                          concatenate_videoclips)
        except Exception as exc:  # noqa: BLE001
            raise RenderError(
                "MoviePy is not importable. Install the runtime dependencies "
                "with: pip install -r requirements.txt"
            ) from exc
    _MP = {
        "AudioFileClip": AudioFileClip,
        "CompositeVideoClip": CompositeVideoClip,
        "ImageClip": ImageClip,
        "VideoClip": VideoClip,
        "VideoFileClip": VideoFileClip,
        "concatenate_videoclips": concatenate_videoclips,
    }
    return _MP


def check_runtime_deps() -> None:
    missing = [n for n in ("numpy", "PIL") if importlib.util.find_spec(n) is None]
    if importlib.util.find_spec("moviepy") is None:
        missing.append("moviepy")
    if missing:
        raise RenderError(
            f"Missing runtime dependencies: {', '.join(missing)}. "
            "Install them with: pip install -r requirements.txt"
        )


def _call(clip, v2_name, v1_name, *args, **kwargs):
    fn = getattr(clip, v2_name, None)
    if fn is None:
        fn = getattr(clip, v1_name, None)
    if fn is None:
        raise RenderError(f"clip has neither {v2_name}() nor {v1_name}() (MoviePy API mismatch)")
    return fn(*args, **kwargs)


def clip_duration(clip, seconds):
    return _call(clip, "with_duration", "set_duration", float(seconds))


def clip_start(clip, seconds):
    return _call(clip, "with_start", "set_start", float(seconds))


def clip_position(clip, pos):
    return _call(clip, "with_position", "set_position", pos)


def clip_audio(clip, audio):
    return _call(clip, "with_audio", "set_audio", audio)


def clip_subclip(clip, start, end=None):
    if end is None:
        return _call(clip, "subclipped", "subclip", start)
    return _call(clip, "subclipped", "subclip", start, end)


def strip_audio(clip):
    try:
        return clip.without_audio()
    except Exception:  # noqa: BLE001 - v1 fallback below
        try:
            return clip.set_audio(None)
        except Exception:  # noqa: BLE001
            return clip


# NOTE: there is deliberately no mask-opacity helper. MoviePy 2.x's file
# writer iterates RGB frames only (``Clip.iter_frames`` returns HxWx3), so
# mask-based crossfades (its own CrossFadeIn included) do not appear in
# written files. Crossfades and title alpha are therefore blended in the
# frame domain by build_master_clip() below -- verified against ffprobe /
# extracted frames, not just get_frame().


def time_transform(clip, func):
    """Return clip whose frames are ``func(t, frame)``.

    MoviePy v2: ``clip.transform(lambda get_frame, t: ...)``.
    MoviePy v1: ``clip.fl_time(lambda c, t: ...)``.
    """
    transform = getattr(clip, "transform", None)
    if transform is not None:
        return transform(lambda get_frame, t: func(float(t), get_frame(t)))
    fl_time = getattr(clip, "fl_time", None)
    if fl_time is not None:
        return fl_time(lambda c, t: func(float(t), c.get_frame(t)))
    raise RenderError("Installed MoviePy has neither transform() nor fl_time()")


def loop_or_trim(clip, duration, mp):
    """Trim *clip* to duration, looping copies if it is shorter."""
    src = float(getattr(clip, "duration", 0) or 0)
    if src <= 0:
        raise RenderError("source clip reports no duration")
    if src >= duration:
        return clip_subclip(clip, 0, duration)
    copies = int(math.ceil(duration / src))
    looped = mp["concatenate_videoclips"]([clip] * copies, method="compose")
    return clip_subclip(looped, 0, duration)


def fade_audio_maybe(clip, fade_in, fade_out, cfg: Config):
    """Fade audio in/out using whichever MoviePy fx API is available."""
    try:
        from moviepy.audio.fx import AudioFadeIn, AudioFadeOut  # v2
        effects = []
        if fade_in > 0:
            effects.append(AudioFadeIn(fade_in))
        if fade_out > 0:
            effects.append(AudioFadeOut(fade_out))
        return clip.with_effects(effects) if effects else clip
    except Exception:  # noqa: BLE001
        pass
    try:
        from moviepy.audio import fx as afx  # v1
        if fade_in > 0:
            clip = afx.audio_fadein(clip, fade_in)
        if fade_out > 0:
            clip = afx.audio_fadeout(clip, fade_out)
        return clip
    except Exception:  # noqa: BLE001
        cfg.warn("audio fades unavailable in this MoviePy version; continuing without them")
        return clip


def scale_volume_maybe(clip, volume, cfg: Config):
    if abs(volume - 1.0) < 1e-9:
        return clip
    try:
        from moviepy.audio.fx import MultiplyVolume  # v2
        return clip.with_effects([MultiplyVolume(volume)])
    except Exception:  # noqa: BLE001
        pass
    try:
        return clip.volumex(volume)  # v1
    except Exception:  # noqa: BLE001
        cfg.warn(f"could not apply audio volume {volume}; leaving level unchanged")
        return clip


# --------------------------------------------------------------------------
# AI generation: local Diffusers (open-source) and Hugging Face Inference
# --------------------------------------------------------------------------


def torch_status():
    """(spec_present, device) without importing torch unless it exists."""
    if importlib.util.find_spec("torch") is None:
        return False, None
    import torch  # local import: heavy, and only reached when installed

    if torch.cuda.is_available():
        return True, "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return True, "mps"
    return True, "cpu"


def _model_defaults(model_id: str) -> dict:
    mid = model_id.lower()
    for key, values in MODEL_DEFAULTS.items():
        if key in mid:
            return dict(values)
    return {"num_frames": 25, "fps": 7, "steps": 25}


def _pipeline_class_name(model_id: str) -> str:
    mid = model_id.lower()
    if "stable-video-diffusion" in mid or "svd" in mid:
        return "StableVideoDiffusionPipeline"
    if "cogvideox" in mid:
        return "CogVideoXI2VPipeline" if "i2v" in mid else "CogVideoXPipeline"
    if "wan" in mid:
        return "WanImageToVideoPipeline" if "i2v" in mid else "WanPipeline"
    if "ltx" in mid:
        return "LTXImageToVideoPipeline" if "i2v" in mid else "LTXVideoPipeline"
    raise AIError(
        f"no known Diffusers image-to-video pipeline for model {model_id!r}; "
        "supported families: stable-video-diffusion (SVD), CogVideoX-I2V, Wan-I2V, LTX-Video"
    )


def generate_with_diffusers(image: Path, out_mp4: Path, cfg: Config) -> Path:
    """Run a local open-source I2V model on *image*; return the MP4 path.

    Raises AIError on any failure -- callers decide whether that is fatal
    (explicit/strict) or a logged fallback step (auto).
    """
    present, device = torch_status()
    if not present:
        raise AIError(
            "torch is not installed, so local Diffusers generation cannot run. "
            "Install the GPU stack: pip install -r requirements-ai.txt"
        )
    if device == "cpu" and not cfg.allow_cpu_ai:
        raise AIError(
            "no GPU (CUDA/MPS) detected; refusing to run a multi-GB video model "
            "on CPU (pass --allow-cpu-ai to override, expect it to be very slow)"
        )
    diffusers_present = importlib.util.find_spec("diffusers") is not None
    if not diffusers_present:
        raise AIError(
            "diffusers is not installed. Install the GPU stack: "
            "pip install -r requirements-ai.txt"
        )
    import inspect

    import torch
    from PIL import Image

    import diffusers
    from diffusers.utils import export_to_video

    class_name = _pipeline_class_name(cfg.model_id)
    pipe_cls = getattr(diffusers, class_name, None)
    if pipe_cls is None:
        raise AIError(f"installed diffusers has no {class_name}; upgrade diffusers>=0.31")

    defaults = _model_defaults(cfg.model_id)
    num_frames = int(cfg.ai_num_frames or defaults["num_frames"])
    fps = int(cfg.ai_fps or defaults["fps"])
    steps = int(cfg.ai_steps or defaults["steps"])
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    log.info("[ai] loading %s (%s) on %s ...", cfg.model_id, class_name, device)
    load_kwargs = {"torch_dtype": dtype}
    if dtype == torch.float16:
        load_kwargs["variant"] = "fp16"
    try:
        pipe = pipe_cls.from_pretrained(cfg.model_id, **load_kwargs)
    except Exception:  # noqa: BLE001 - fp16 variant may not exist for this model
        pipe = pipe_cls.from_pretrained(cfg.model_id, torch_dtype=dtype)
    if device == "cuda":
        try:
            pipe.enable_model_cpu_offload()
        except Exception:  # noqa: BLE001
            pipe.to(device)
    elif device in ("mps", "cpu"):
        pipe.to(device)

    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    still = Image.open(image).convert("RGB")

    candidate_kwargs = {
        "image": still,
        "prompt": cfg.prompt or DEFAULT_PROMPT,
        "negative_prompt": cfg.negative_prompt or None,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "generator": generator,
        "output_type": "pil",
        "decode_chunk_size": 2,
        "motion_bucket_id": 127,
        "fps": fps,
    }
    # SVD additionally accepts explicit frame size; other models keep theirs.
    if "stable-video-diffusion" in cfg.model_id.lower():
        candidate_kwargs["width"] = 1024
        candidate_kwargs["height"] = 576

    try:
        params = inspect.signature(pipe.__call__).parameters
        accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params, accepts_kw = {}, True
    kwargs = {k: v for k, v in candidate_kwargs.items()
              if v is not None and (accepts_kw or k in params)}

    log.info("[ai] generating %d frames @ %dfps from %s ...", num_frames, fps, image.name)
    result = pipe(**kwargs)
    frames = getattr(result, "frames", result)
    if frames and isinstance(frames, (list, tuple)) and frames and isinstance(frames[0], (list, tuple)):
        frames = frames[0]
    if not frames:
        raise AIError(f"{class_name} returned no frames")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(list(frames), str(out_mp4), fps=fps)
    if not is_valid_mp4(out_mp4):
        raise AIError(f"local model output failed MP4 validation: {out_mp4}")
    log.info("[ai] local open-source generation wrote %s (%d bytes)",
             out_mp4, out_mp4.stat().st_size)
    return out_mp4


def generate_with_hf_inference(image: Path, out_mp4: Path, cfg: Config) -> Path:
    """POST the still to HF Inference and validate the returned MP4."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN", "")
    if not token:
        raise AIError("HF_TOKEN/HUGGINGFACE_HUB_TOKEN is not set; skipping HF Inference")
    url = f"https://router.huggingface.co/hf-inference/models/{cfg.model_id}"
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp"}.get(image.suffix.lower(), "image/png")
    request = urllib.request.Request(
        url,
        data=image.read_bytes(),
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": mime},
    )
    log.info("[ai] POST %s -> %s ...", image.name, url)
    try:
        with urllib.request.urlopen(request, timeout=cfg.ai_timeout) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()[:500].decode("utf-8", "ignore") if exc.fp else ""
        raise AIError(
            f"HF Inference returned HTTP {exc.code} for {cfg.model_id} "
            f"(paid, restricted or unavailable?): {body.strip()}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AIError(f"HF Inference request failed: {exc}") from exc

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(payload)
    if not is_valid_mp4(out_mp4):
        snippet = payload[:300].decode("utf-8", "ignore")
        raise AIError(f"HF Inference response is not a valid MP4: {snippet.strip()[:300]}")
    log.info("[ai] HF Inference wrote %s (%d bytes)", out_mp4, len(payload))
    return out_mp4


def generate_ai_clip(image: Path, out_mp4: Path, cfg: Config):
    """Generate one AI clip for *image*, honouring --backend/--strict-ai.

    Returns the clip Path, or None when the caller should fall back to
    synthesised camera motion (Ken Burns). Raises AIError when an explicitly
    requested backend (or strict mode) cannot produce a clip.
    """
    if cfg.backend == "kenburns":
        log.info("[ai] backend=kenburns: synthesising camera motion from %s (no model)", image.name)
        return None

    errors = []
    attempts = []
    if cfg.backend in ("auto", "diffusers"):
        attempts.append(("diffusers (local open-source)", generate_with_diffusers))
    if cfg.backend in ("auto", "hf-inference"):
        attempts.append(("hf-inference", generate_with_hf_inference))

    for label, fn in attempts:
        try:
            result = fn(image, out_mp4, cfg)
            cfg.ai_backend_used = "diffusers" if fn is generate_with_diffusers else "hf-inference"
            return result
        except AIError as exc:
            errors.append(f"{label}: {exc}")
            if cfg.backend == "auto" and not cfg.strict_ai:
                cfg.warn(f"[ai] {label} unavailable ({exc}); trying next backend / Ken Burns fallback")
                continue
            raise
        except Exception as exc:  # noqa: BLE001 - any model failure is an AI failure here
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            if cfg.backend == "auto" and not cfg.strict_ai:
                cfg.warn(f"[ai] {label} failed ({type(exc).__name__}: {exc}); "
                       "trying next backend / Ken Burns fallback")
                continue
            raise AIError(f"{label} failed: {exc}") from exc

    if cfg.strict_ai:
        raise AIError("strict AI mode: no AI backend produced a clip -- " + "; ".join(errors))
    return None


def ai_availability(cfg: Config) -> dict:
    """Report what *would* run, for --dry-run (imports nothing heavy eager)."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_diffusers = importlib.util.find_spec("diffusers") is not None
    device = None
    if has_torch:
        try:
            _, device = torch_status()
        except Exception as exc:  # noqa: BLE001
            device = f"unknown ({exc})"
    return {
        "torch_installed": has_torch,
        "diffusers_installed": has_diffusers,
        "device": device,
        "hf_token_present": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "moviepy_installed": importlib.util.find_spec("moviepy") is not None,
        "backend": cfg.backend,
        "model_id": cfg.model_id,
    }


# --------------------------------------------------------------------------
# Frame effects: cover-crop + eased zoom/pan + template grade + letterbox
# --------------------------------------------------------------------------


def _ease(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return p * p * (3.0 - 2.0 * p)


def effect_motion(effect: str, template: Template):
    """Return (zoom_start, zoom_end, pan_x_start, pan_x_end) for an effect."""
    z = template.max_zoom
    if effect == "zoom-in":
        return 1.0, z, 0.0, 0.0
    if effect == "zoom-out":
        return z, 1.0, 0.0, 0.0
    if effect == "pan-right":
        return z, z, -1.0, 1.0
    if effect == "pan-left":
        return z, z, 1.0, -1.0
    return 1.0, 1.0, 0.0, 0.0


def make_frame_transform(effect, seg_duration, cfg: Config, fade_factor_fn):
    """Build fn(t, frame)->frame: cover-crop, motion, grade, bars, fades."""
    import numpy as np
    from PIL import Image

    template = cfg.template
    width, height = cfg.width, cfg.height
    bar = int(round(height * template.letterbox_fraction))
    visible_h = height - 2 * bar
    z0, z1, px0, px1 = effect_motion(effect, template)
    target_aspect = width / float(visible_h)

    def transform(t, frame):
        src = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
        sw, sh = src.size
        progress = _ease(t / seg_duration) if seg_duration > 0 else 0.0
        zoom = z0 + (z1 - z0) * progress
        pan = px0 + (px1 - px0) * progress

        # Largest centred crop with the visible aspect, shrunk by zoom.
        crop_h = min(float(sh), sw / target_aspect) / zoom
        crop_w = crop_h * target_aspect
        cx = sw / 2.0 + pan * max(0.0, (sw - crop_w) / 2.0)
        cy = sh / 2.0
        left = int(min(max(cx - crop_w / 2.0, 0), max(sw - crop_w, 0)))
        top = int(min(max(cy - crop_h / 2.0, 0), max(sh - crop_h, 0)))
        box = (left, top, int(round(left + crop_w)), int(round(top + crop_h)))
        visible = src.crop(box).resize((width, visible_h), Image.LANCZOS)

        arr = np.asarray(visible, dtype=np.float32)
        if template.brightness != 1.0:
            arr *= template.brightness
        if template.contrast != 1.0:
            mean = arr.mean(axis=(0, 1), keepdims=True)
            arr = (arr - mean) * template.contrast + mean
        if template.saturation != 1.0:
            gray = arr.mean(axis=2, keepdims=True)
            arr = gray + (arr - gray) * template.saturation
        factor = fade_factor_fn(t)
        if factor < 1.0:
            arr *= max(0.0, factor)
        arr = np.clip(arr, 0, 255).astype(np.uint8)

        if bar > 0:
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            canvas[bar:bar + visible_h] = arr
            return canvas
        return arr

    return transform


def edge_fade_factor(t, seg_duration, cfg: Config, is_first, is_last, transition, trans_dur):
    """Black-fade factor for fade-black/cut modes (1.0 = fully visible)."""
    template = cfg.template
    start_fade = 0.0
    end_fade = 0.0
    if transition == "fade-black":
        start_fade = template.fade_in if is_first else trans_dur
        end_fade = template.fade_out if is_last else trans_dur
    elif transition == "cut":
        start_fade = template.fade_in if is_first else 0.0
        end_fade = template.fade_out if is_last else 0.0
    factor = 1.0
    if start_fade > 0 and t < start_fade:
        factor = min(factor, t / start_fade)
    remaining = seg_duration - t
    if end_fade > 0 and remaining < end_fade:
        factor = min(factor, max(0.0, remaining) / end_fade)
    return min(1.0, max(0.0, factor))


# --------------------------------------------------------------------------
# Still pre-processing and title card
# --------------------------------------------------------------------------


def _cover_resize(img, target_w, target_h):
    from PIL import Image

    scale = max(target_w / img.width, target_h / img.height)
    resized = img.resize((math.ceil(img.width * scale), math.ceil(img.height * scale)),
                         Image.LANCZOS)
    left = (resized.width - target_w) // 2
    top = (resized.height - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def prepare_still(image: Path, cfg: Config, index: int, workdir: Path) -> Path:
    """Supersampled cover-crop so zoom/pan crops never upscale a soft edge."""
    from PIL import Image

    factor = cfg.template.max_zoom * 1.06
    tw = int(math.ceil(cfg.width * factor))
    th = int(math.ceil(cfg.height * factor))
    out = workdir / "prepped" / f"still_{index:02d}_{image.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image) as img:
        _cover_resize(img.convert("RGB"), tw, th).save(out)
    return out


def _find_font(size: int):
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/data/data/com.termux/files/usr/share/fonts/DejaVuSans-Bold.ttf",
        "/system/fonts/Roboto-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10 with raqm/freetype
    except TypeError:
        return ImageFont.load_default()


def render_title_card(cfg: Config, workdir: Path):
    """Render title/subtitle as a transparent PNG (no ImageMagick needed)."""
    from PIL import Image, ImageDraw

    scale = max(0.5, cfg.height / 1080.0)
    title_size = int(58 * scale)
    sub_size = int(34 * scale)
    padding = int(36 * scale)
    title_font = _find_font(title_size)
    sub_font = _find_font(sub_size)

    measure = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    def text_w(text, font):
        box = measure.textbbox((0, 0), text, font=font)
        return box[2] - box[0], box[3] - box[1]

    tw, th = text_w(cfg.title, title_font) if cfg.title else (0, 0)
    sw, sh = text_w(cfg.subtitle, sub_font) if cfg.subtitle else (0, 0)
    card_w = int(max(tw, sw) + 2 * padding)
    card_h = int(th + (sh + int(18 * scale) if cfg.subtitle else 0) + 2 * padding)
    card_w = min(card_w, cfg.width - int(80 * scale))
    card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=int(24 * scale),
                           fill=(0, 0, 0, 150))
    y = padding
    if cfg.title:
        x = (card_w - tw) // 2
        draw.text((x + 2, y + 2), cfg.title, font=title_font, fill=(0, 0, 0, 255))
        draw.text((x, y), cfg.title, font=title_font, fill=(255, 255, 255, 255))
        y += th + int(18 * scale)
    if cfg.subtitle:
        x = (card_w - sw) // 2
        draw.text((x, y), cfg.subtitle, font=sub_font, fill=(220, 220, 220, 255))
    out = workdir / "title_card.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    card.save(out)
    return out


def load_title_overlay(cfg: Config, total_duration, workdir: Path):
    """Load the title PNG as an RGBA array + position for frame blending.

    Returns None when no title/subtitle was requested (or rendering failed).
    Alpha is composited manually in build_master_clip() -- see the note
    above apply_opacity's former home: mask alpha is dropped by the writer.
    """
    if not (cfg.title or cfg.subtitle):
        return None
    try:
        import numpy as np
        from PIL import Image

        png = render_title_card(cfg, workdir)
        with Image.open(png) as img:
            rgba = np.asarray(img.convert("RGBA"))
    except Exception as exc:  # noqa: BLE001 - text is decoration, never fatal
        cfg.warn(f"title card rendering failed ({exc}); continuing without text overlay")
        return None
    bar = int(round(cfg.height * cfg.template.letterbox_fraction))
    y = cfg.height - bar - rgba.shape[0] - int(36 * max(0.5, cfg.height / 1080.0))
    x = max(0, (cfg.width - rgba.shape[1]) // 2)
    fade = min(0.8, total_duration / 4.0) if total_duration > 0 else 0.0
    return {"rgba": rgba, "x": x, "y": max(bar, y), "fade": fade,
            "total": total_duration}


# --------------------------------------------------------------------------
# Timeline planning / assembly
# --------------------------------------------------------------------------


@dataclass
class SegmentPlan:
    index: int
    source: Path
    kind: str            # "ai-video" | "video" | "still"
    effect: str
    duration: float      # clip timeline length (incl. crossfade overlap)
    start: float


def plan_timeline(sources, cfg: Config, audio_duration: float, transition: str,
                  trans_dur: float):
    """Distribute the timeline over the segments (audio-driven when present)."""
    n = len(sources)
    if n == 0:
        raise RenderError("no visual sources to assemble")
    if audio_duration > 0:
        total = audio_duration
    else:
        total = 0.0
        for kind, path in sources:
            total += media_duration(path) if kind in ("ai-video", "video") else cfg.segment_duration
        if total <= 0:
            total = cfg.segment_duration * n

    if transition == "crossfade" and n > 1:
        overlap = min(trans_dur, total / (2 * n))
        seg_dur = (total + (n - 1) * overlap) / n
    else:
        overlap = 0.0
        seg_dur = total / n

    effects = cfg.template.effects
    plans = []
    for i, (kind, path) in enumerate(sources):
        start = i * (seg_dur - overlap) if transition == "crossfade" else i * seg_dur
        plans.append(SegmentPlan(
            index=i, source=path, kind=kind,
            effect=effects[i % len(effects)],
            duration=seg_dur, start=start,
        ))
    total_timeline = plans[-1].start + seg_dur
    return plans, total_timeline


def build_segment_clip(plan: SegmentPlan, cfg: Config, transition: str, trans_dur: float,
                       n_segments: int, mp):
    if plan.kind == "still":
        prepped = plan.source  # already a supersampled cover-crop PNG
        base = mp["ImageClip"](str(prepped))
    else:
        base = mp["VideoFileClip"](str(plan.source))
        base = loop_or_trim(base, plan.duration, mp)
        base = strip_audio(base)  # only output.mp3 is layered, later
    base = clip_duration(base, plan.duration)

    if transition == "crossfade":
        fade_fn = lambda t: 1.0  # noqa: E731 - opacity handles crossfades
    else:
        is_first = plan.index == 0
        is_last = plan.index == n_segments - 1
        fade_fn = lambda t, f=is_first, l=is_last: edge_fade_factor(  # noqa: E731
            t, plan.duration, cfg, f, l, transition, trans_dur)

    clip = time_transform(base, make_frame_transform(plan.effect, plan.duration, cfg, fade_fn))
    clip = clip_duration(clip, plan.duration)
    # No start time / opacity here: build_master_clip() places segments on
    # the timeline and blends overlaps (and the global fades) per frame.
    return clip


def build_master_clip(plans, clips, overlay, total_duration, cfg: Config,
                      transition: str, overlap: float, mp):
    """Single master clip: frame-domain crossfade blend + title alpha.

    For each output time t, the active segment frames are sampled at their
    local times; during a crossfade overlap the outgoing/incoming frames
    are linearly blended. Global head/tail fades (crossfade mode) and the
    title card's alpha fade are applied here too. Fade-black/cut fades are
    already baked into the segment transforms.
    """
    import numpy as np

    template = cfg.template

    def seg_frame(index, t):
        plan = plans[index]
        local = min(max(t - plan.start, 0.0), plan.duration - 1e-6)
        return np.asarray(clips[index].get_frame(local), dtype=np.float32)

    def make_frame(t):
        t = float(min(max(t, 0.0), total_duration - 1e-6)) if total_duration > 0 else 0.0
        active = [i for i, p in enumerate(plans) if p.start <= t < p.start + p.duration]
        if len(active) >= 2 and overlap > 0:
            i, j = active[0], active[1]
            alpha = min(1.0, max(0.0, (t - plans[j].start) / overlap))
            frame = (1.0 - alpha) * seg_frame(i, t) + alpha * seg_frame(j, t)
        elif active:
            frame = seg_frame(active[0], t)
        else:  # t at/past the very end (rounding): hold the last frame
            frame = seg_frame(len(plans) - 1, total_duration)
        if transition == "crossfade":
            factor = 1.0
            if template.fade_in > 0 and t < template.fade_in:
                factor = min(factor, t / template.fade_in)
            remaining = total_duration - t
            if template.fade_out > 0 and remaining < template.fade_out:
                factor = min(factor, max(0.0, remaining) / template.fade_out)
            if factor < 1.0:
                frame = frame * max(0.0, factor)
        if overlay is not None:
            fade = overlay["fade"]
            if fade > 0:
                alpha_t = min(1.0, t / fade,
                              max(0.0, (overlay["total"] - t) / fade))
            else:
                alpha_t = 1.0
            if alpha_t > 0:
                rgba = overlay["rgba"].astype(np.float32)
                x, y = overlay["x"], overlay["y"]
                h, w = rgba.shape[0], rgba.shape[1]
                a = (rgba[:, :, 3:4] / 255.0) * alpha_t
                region = frame[y:y + h, x:x + w]
                frame[y:y + h, x:x + w] = rgba[:, :, :3] * a + region * (1.0 - a)
        return np.clip(frame, 0, 255).astype(np.uint8)

    master = mp["VideoClip"](make_frame)
    master = clip_duration(master, total_duration)
    try:
        master.fps = cfg.fps
    except Exception:  # noqa: BLE001
        pass
    return master


def probe_audio_duration(audio: Path, mp) -> float:
    if mp is None:  # dry-run on a bare machine: ffprobe only
        return media_duration(audio)
    try:
        clip = mp["AudioFileClip"](str(audio))
        duration = float(clip.duration or 0)
        try:
            clip.close()
        except Exception:  # noqa: BLE001
            pass
        if duration > 0:
            return duration
    except Exception as exc:  # noqa: BLE001
        log.warning("MoviePy could not read audio duration (%s); trying ffprobe", exc)
    return media_duration(audio)


def build_final_audio(cfg: Config, total_duration: float, mp):
    if cfg.audio is None:
        return None
    audio = mp["AudioFileClip"](str(cfg.audio))
    if float(audio.duration or 0) > total_duration:
        audio = clip_subclip(audio, 0, total_duration)
    audio = scale_volume_maybe(audio, cfg.audio_volume, cfg)
    audio = fade_audio_maybe(audio, cfg.audio_fade_in, cfg.audio_fade_out, cfg)
    return audio


def export_video(final_clip, cfg: Config):
    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_params = ["-movflags", "+faststart", "-pix_fmt", "yuv420p"]
    log.info("[export] writing %s (%dx%d @ %dfps, %s, preset=%s) ...",
             cfg.output, cfg.width, cfg.height, cfg.fps, cfg.video_bitrate, cfg.preset)
    try:
        final_clip.write_videofile(
            str(cfg.output),
            fps=cfg.fps,
            codec="libx264",
            bitrate=cfg.video_bitrate,
            audio_codec="aac",
            audio_bitrate=cfg.audio_bitrate,
            preset=cfg.preset,
            ffmpeg_params=ffmpeg_params,
            logger=None,
        )
    except Exception as exc:  # noqa: BLE001
        raise RenderError(f"MoviePy/FFmpeg export failed: {exc}") from exc


def verify_export(cfg: Config, expected_duration: float) -> dict:
    if not cfg.output.is_file() or cfg.output.stat().st_size == 0:
        raise RenderError(f"export produced no file at {cfg.output}")
    info = probe_media(cfg.output)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        if not shutil.which("ffprobe"):
            # No prober available: container validation is the best check left.
            if not is_valid_mp4(cfg.output):
                raise RenderError(f"export is not a valid MP4: {cfg.output}")
            cfg.warn("ffprobe unavailable; export verified by container check only "
                     "(resolution/codec not probed)")
            return {"probe": info, "duration": expected_duration,
                    "video": {"codec_name": "h264 (unverified)", "width": cfg.width,
                              "height": cfg.height}}
        raise RenderError(f"export has no video stream: {cfg.output}")
    problems = []
    if (video.get("width"), video.get("height")) != (cfg.width, cfg.height):
        problems.append(f"resolution is {video.get('width')}x{video.get('height')}, "
                        f"expected {cfg.width}x{cfg.height}")
    if video.get("codec_name") != "h264":
        problems.append(f"video codec is {video.get('codec_name')}, expected h264")
    if cfg.audio is not None and not any(s.get("codec_type") == "audio" for s in streams):
        problems.append("audio stream missing although --audio was given")
    duration = media_duration(cfg.output)
    if duration <= 0 or abs(duration - expected_duration) > 1.5:
        problems.append(f"duration {duration:.2f}s differs from planned {expected_duration:.2f}s")
    if problems:
        raise RenderError("export verification failed: " + "; ".join(problems))
    return {"probe": info, "duration": duration, "video": video}


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def resolve_audio(cfg: Config) -> None:
    if cfg.audio is None:
        default = Path("output.mp3")
        if default.is_file():
            cfg.audio = default
            log.info("[audio] using default narration track %s", default)
        return
    if not cfg.audio.is_file():
        _usage_error(f"--audio file not found: {cfg.audio}")


def _usage_error(message: str):
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(EXIT_USAGE)


def run(cfg: Config) -> int:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    clips_dir = cfg.workdir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    if cfg.width % 2 or cfg.height % 2:
        _usage_error("--width/--height must be even for yuv420p H.264")
    for image in cfg.images:
        if not image.is_file():
            _usage_error(f"--image file not found: {image}")
    for video in cfg.videos:
        if not video.is_file():
            _usage_error(f"--video file not found: {video}")
    if not cfg.images and not cfg.videos:
        _usage_error("nothing to assemble: pass at least one --image (AI/Ken Burns still) "
                     "or --video (existing clip)")
    resolve_audio(cfg)

    template = cfg.template
    transition = cfg.transition or template.transition
    if transition not in TRANSITIONS:
        _usage_error(f"--transition must be one of {', '.join(TRANSITIONS)}")
    trans_dur = cfg.transition_duration
    if trans_dur is None:
        trans_dur = template.transition_duration
    if transition == "crossfade" and len(cfg.images) + len(cfg.videos) > 1 and trans_dur <= 0:
        _usage_error("--transition-duration must be > 0 for crossfade")

    availability = ai_availability(cfg)
    log.info("[plan] template=%s transition=%s (%.2fs) backend=%s model=%s",
             template.name, transition, trans_dur, cfg.backend, cfg.model_id)
    log.info("[plan] ai availability: torch=%s diffusers=%s device=%s hf_token=%s ffmpeg=%s",
             availability["torch_installed"], availability["diffusers_installed"],
             availability["device"], availability["hf_token_present"], bool(availability["ffmpeg"]))

    # -- Stage 1: visual sources (AI generation from stills, or Ken Burns) --
    # A dry run only *plans*: it must not run a model or touch stills.
    sources = []       # list[(kind, Path)]
    backends_used = []
    if cfg.dry_run:
        sources = [("still", image) for image in cfg.images]
        sources += [("video", video) for video in cfg.videos]
        backends_used = ["dry-run"] * len(sources)
    else:
        for i, image in enumerate(cfg.images):
            ai_clip = clips_dir / f"scene_{i + 1:02d}_ai.mp4"
            generated = generate_ai_clip(image, ai_clip, cfg)  # may raise AIError
            if generated is not None:
                sources.append(("ai-video", generated))
                backends_used.append(cfg.ai_backend_used or "ai")
            else:
                sources.append(("still", prepare_still(image, cfg, i, cfg.workdir)))
                backends_used.append("kenburns")
                if cfg.backend not in ("auto", "kenburns") and not cfg.strict_ai:
                    cfg.warn(f"[ai] falling back to Ken Burns still for {image.name}")
        for video in cfg.videos:
            sources.append(("video", video))
            backends_used.append("existing-video")

    # -- Stage 2: audio-driven timeline ------------------------------------
    mp = None if cfg.dry_run else load_moviepy()
    audio_duration = probe_audio_duration(cfg.audio, mp) if cfg.audio else 0.0
    if cfg.audio:
        log.info("[sync] narration %s is %.2fs; picture will be synced to it",
                 cfg.audio.name, audio_duration)
    plans, total_duration = plan_timeline(sources, cfg, audio_duration, transition, trans_dur)
    for plan in plans:
        log.info("[plan] segment %d: %s (%s, effect=%s) %.2fs @ %.2fs",
                 plan.index + 1, plan.source.name, plan.kind, plan.effect,
                 plan.duration, plan.start)

    if cfg.dry_run:
        print(json.dumps({
            "dry_run": True,
            "template": template.name,
            "transition": transition,
            "transition_duration_s": trans_dur,
            "backend": cfg.backend,
            "model_id": cfg.model_id,
            "availability": availability,
            "audio": str(cfg.audio) if cfg.audio else None,
            "audio_duration_s": audio_duration,
            "total_duration_s": total_duration,
            "output": {"path": str(cfg.output), "width": cfg.width, "height": cfg.height,
                       "fps": cfg.fps, "video_bitrate": cfg.video_bitrate},
            "segments": [{"source": str(p.source), "kind": p.kind, "effect": p.effect,
                          "duration_s": p.duration, "start_s": p.start} for p in plans],
            "backends_used": backends_used,
        }, indent=2))
        return EXIT_OK

    # -- Stage 3: assemble ---------------------------------------------------
    segments = [build_segment_clip(p, cfg, transition, trans_dur, len(plans), mp)
                for p in plans]
    overlay = load_title_overlay(cfg, total_duration, cfg.workdir)
    effective_overlap = 0.0
    if transition == "crossfade" and len(plans) > 1:
        effective_overlap = plans[0].duration - (plans[1].start - plans[0].start)
    final = build_master_clip(plans, segments, overlay, total_duration, cfg,
                              transition, effective_overlap, mp)

    audio_clip = build_final_audio(cfg, total_duration, mp)
    if audio_clip is not None:
        final = clip_audio(final, audio_clip)

    # -- Stage 4: export + verify -------------------------------------------
    export_video(final, cfg)
    try:
        final.close()
    except Exception:  # noqa: BLE001
        pass
    verification = verify_export(cfg, total_duration)
    size_mb = cfg.output.stat().st_size / (1024 * 1024)
    log.info("[done] %s: %dx%d %s, %.2fs, %.1f MiB (planned %.2fs)",
             cfg.output, cfg.width, cfg.height,
             verification["video"].get("codec_name", "?"), verification["duration"],
             size_mb, total_duration)

    report = {
        "tool": "montage_engine.py",
        "version": VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "template": template.name,
        "transition": transition,
        "transition_duration_s": trans_dur,
        "grade": {"brightness": template.brightness, "contrast": template.contrast,
                  "saturation": template.saturation},
        "letterbox_fraction_per_bar": template.letterbox_fraction,
        "backend_requested": cfg.backend,
        "model_id": cfg.model_id,
        "backends_used": backends_used,
        "availability": availability,
        "audio": str(cfg.audio) if cfg.audio else None,
        "audio_duration_s": audio_duration,
        "segments": [{"source": str(p.source), "kind": p.kind, "effect": p.effect,
                      "duration_s": p.duration, "start_s": p.start} for p in plans],
        "output": {
            "path": str(cfg.output),
            "width": cfg.width,
            "height": cfg.height,
            "fps": cfg.fps,
            "video_bitrate": cfg.video_bitrate,
            "audio_bitrate": cfg.audio_bitrate,
            "duration_s": verification["duration"],
            "size_bytes": cfg.output.stat().st_size,
            "video_codec": verification["video"].get("codec_name"),
        },
        "warnings": cfg.warnings,
    }
    report_path = cfg.workdir / "montage_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("[done] report written to %s", report_path)
    if cfg.warnings:
        log.warning("%d warning(s) recorded in %s", len(cfg.warnings), report_path)
    return EXIT_OK


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="montage_engine.py",
        description="Open-source AI video generation from stills + MoviePy/FFmpeg "
                    "montage assembly at 1080p. See module docstring for details.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", action="append", default=[], metavar="PATH",
                        help="still image to animate (repeatable / comma-separated), e.g. scene1.png")
    parser.add_argument("--video", action="append", default=[], metavar="PATH",
                        help="existing clip to montage (repeatable); skips generation for it")
    parser.add_argument("--audio", default=None, metavar="PATH",
                        help="narration/music track, e.g. output.mp3 (default: ./output.mp3 if present)")
    parser.add_argument("--output", default="final.mp4", metavar="PATH")
    parser.add_argument("--workdir", default="montage_work", metavar="DIR",
                        help="intermediate clips, prepped stills and montage_report.json")
    parser.add_argument("--template", choices=sorted(TEMPLATES), default="cinematic",
                        help="visual template: " + "; ".join(
                            f"{t.name} ({t.description})" for t in TEMPLATES.values()))
    parser.add_argument("--transition", choices=TRANSITIONS, default=None,
                        help="override template transition (default: template's)")
    parser.add_argument("--transition-duration", type=float, default=None, metavar="S",
                        help="override template transition duration in seconds")
    parser.add_argument("--backend", choices=BACKENDS, default="auto",
                        help="auto: local Diffusers (GPU) -> HF Inference (token) -> Ken Burns; "
                             "diffusers/hf-inference: strict; kenburns: no model")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                        help="open I2V model id (Diffusers local repo or HF Inference model)")
    parser.add_argument("--prompt", default="", help="motion prompt for prompt-accepting I2V models")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ai-num-frames", type=int, default=None, help="override model default")
    parser.add_argument("--ai-fps", type=int, default=None, help="override model default frame rate")
    parser.add_argument("--ai-steps", type=int, default=None, help="inference steps override")
    parser.add_argument("--ai-timeout", type=int, default=300, help="HF Inference timeout in seconds")
    parser.add_argument("--allow-cpu-ai", action="store_true",
                        help="allow local Diffusers generation on CPU (very slow)")
    parser.add_argument("--strict-ai", action="store_true",
                        help="fail (exit 3) if no AI backend can generate a clip, instead of Ken Burns fallback")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--video-bitrate", default="12000k", help="e.g. 12000k for high-bitrate 1080p")
    parser.add_argument("--audio-bitrate", default="192k")
    parser.add_argument("--preset", default="medium", help="libx264 preset (veryfast..placebo)")
    parser.add_argument("--segment-duration", type=float, default=5.0,
                        help="seconds per still when no --audio is present")
    parser.add_argument("--title", default="")
    parser.add_argument("--subtitle", default="")
    parser.add_argument("--audio-volume", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the assembly plan as JSON and exit without rendering")
    parser.add_argument("--version", action="version", version=f"montage_engine.py {VERSION}")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    cfg = Config(
        images=_split_paths(args.image),
        videos=_split_paths(args.video),
        audio=Path(args.audio) if args.audio else None,
        output=Path(args.output),
        workdir=Path(args.workdir),
        template_name=args.template,
        transition=args.transition,
        transition_duration=args.transition_duration,
        backend=args.backend,
        model_id=args.model_id,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        ai_num_frames=args.ai_num_frames,
        ai_fps=args.ai_fps,
        ai_steps=args.ai_steps,
        ai_timeout=args.ai_timeout,
        allow_cpu_ai=args.allow_cpu_ai,
        strict_ai=args.strict_ai,
        width=args.width,
        height=args.height,
        fps=args.fps,
        video_bitrate=args.video_bitrate,
        audio_bitrate=args.audio_bitrate,
        preset=args.preset,
        segment_duration=args.segment_duration,
        title=args.title,
        subtitle=args.subtitle,
        audio_volume=args.audio_volume,
        dry_run=args.dry_run,
    )

    # --dry-run/AI stages must work on a bare machine (planning only); the
    # actual render needs numpy/Pillow/MoviePy.
    if not cfg.dry_run:
        try:
            check_runtime_deps()
        except RenderError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE

    try:
        return run(cfg)
    except AIError as exc:
        log.error("AI generation failed: %s", exc)
        return EXIT_AI
    except RenderError as exc:
        log.error("render failed: %s", exc)
        return EXIT_RENDER
    except KeyboardInterrupt:
        log.error("interrupted")
        return EXIT_GENERIC


if __name__ == "__main__":
    sys.exit(main())
