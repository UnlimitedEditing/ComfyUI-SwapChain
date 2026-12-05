"""Control chains: two chained jobs for control-guided video, in the same "the mp4 carries its own state" style as SwapChain.

1. Control MAP chain (tag ctlmap/1): source clip -> per-frame control map (canny / gray), a long clip in several jobs.
     video 0 = control map so far, audio 0 = the source's audio, video 1 = the prepared source (dropped when done).
   The filters work per frame, so chunk joins are exact.
2. Control RENDER chain (tag ctlrender/1): control video -> model render, one chunk per job.
     video 0 = render so far, audio 0 = its sound, video 1 = the prepared control video, audio 1 = the control file's own
     sound (both carried until done). Later chunks start TAIL frames early, anchored on the last rendered frames.

Positions are counted in whole frames at 24 fps. No model code here.
"""
import asyncio
import json
import math
import os
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from . import core
from .nodes import _image_tensor, _resolve, _write_status_card

FPS = core.FPS
SR = core.SR
MAP_TAG = "ctlmap/1"
RENDER_TAG = "ctlrender/1"
TAIL = 22                 # frames of the previous step pinned at the start of the next (17k+5 grid)
MODES = ("canny", "gray")
NEW_PROMPT_WORDS = 4      # a later step's prompt shorter than this keeps the stored one
TRIGGER = "Styl3_transf3r, Use <Picture 1> as the exact style reference."      # Ashmotv H3 style-transfer LoRA


def _ff(args, what, data=None):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], input=data, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"{what} failed: {r.stderr[-400:]!r}")
    return r.stdout


def read_tags(path):
    """The chain state stored in the comment tag, or {} for an ordinary video."""
    info = core.probe(path)
    raw = {k.lower(): v for k, v in info.get("format", {}).get("tags", {}).items()}.get("comment", "")
    try:
        st = json.loads(raw) if raw.startswith("{") else {}
    except ValueError:
        st = {}
    return st if st.get("tag") in (MAP_TAG, RENDER_TAG) else {}


def count_frames(path, stream=0):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"v:{stream}", "-count_packets", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", path], capture_output=True)
    if r.returncode:
        raise RuntimeError(f"frame count failed: {r.stderr[-300:]!r}")
    return int(r.stdout.decode().strip().split(",")[0])


def decode_frames(path, stream, start, n, w, h):
    """Frames [start, start+n) of a constant-24fps stream as uint8 [n,h,w,3]; the last frame is repeated past the end.
    The seek lands half a frame early so rounding can never skip frame `start`."""
    args = ["-ss", f"{max(0.0, (start - 0.5) / FPS):.5f}", "-i", path, "-map", f"0:v:{stream}", "-vsync", "0", "-frames:v", str(n),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    a = np.frombuffer(_ff(args, "decode"), dtype=np.uint8)
    k = a.size // (w * h * 3)
    if k == 0:
        raise RuntimeError(f"no frames at position {start}")
    a = a[: k * w * h * 3].reshape(k, h, w, 3)
    if k < n:
        a = np.concatenate([a, np.repeat(a[-1:], n - k, axis=0)], axis=0)
    return a


def encode_video(frames, path, crf=17):
    h, w = frames.shape[1:3]
    _ff(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", "24000",
         "-movflags", "+faststart", path], "encode", np.ascontiguousarray(frames).tobytes())
    return path


def concat_video(parts, work):
    lst = os.path.join(work, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p in parts:
            f.write("file '" + p.replace("\\", "/").replace("'", r"'\''") + "'\n")
    out = os.path.join(work, "joined.mp4")
    _ff(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], "concat")
    return out


def pcm_read(path, stream=0):
    a = np.frombuffer(_ff(["-i", path, "-map", f"0:a:{stream}", "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
                          "audio decode"), dtype=np.float32)
    return a.reshape(-1, 2).copy()


def fit_len(a, n):
    return a[:n] if len(a) >= n else np.concatenate([a, np.zeros((n - len(a), 2), np.float32)], axis=0)


def resample(wave, rate):
    """[N,2] float32 at `rate` -> [M,2] at SR."""
    if int(rate) == SR:
        return wave
    out = _ff(["-f", "f32le", "-ar", str(int(rate)), "-ac", "2", "-i", "-", "-ar", str(SR), "-f", "f32le", "-"], "resample",
              np.ascontiguousarray(wave, np.float32).tobytes())
    return np.frombuffer(out, dtype=np.float32).reshape(-1, 2).copy()


def output_file(filename_prefix, step):
    import folder_paths
    sub, prefix = os.path.split(filename_prefix)
    base = folder_paths.get_output_directory()
    os.makedirs(os.path.join(base, sub), exist_ok=True)
    name = f"{prefix}_{int(time.time())}_{step:03d}.mp4"
    return sub, name, os.path.join(base, sub, name)


def shown_outputs(sub, name, out_path, work, status_card, step, left, done):
    shown = [{"filename": name, "subfolder": sub, "type": "output"}]
    if int(status_card):
        # a 2 s mp4 (not a PNG) so that item 0, which /video1:R<hash> binds, stays the chain file
        card = name[:-4] + "_status.mp4"
        png = os.path.join(work, "status_card.png")
        _write_status_card(png, step, left, done)
        core.png_to_clip(png, os.path.join(os.path.dirname(out_path), card))
        shown.append({"filename": card, "subfolder": sub, "type": "output"})
    return {"ui": {"images": shown, "animated": (True,)}}


# ---------------------------------------------------------------------------------------------------- control map chain

class ControlMapLoad:
    """Step 1: video = the source clip. Later steps: video = the previous step's result; every setting comes from it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("STRING", {"default": ""}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384}),
            "max_chunk_frames": ("INT", {"default": 720, "min": 24, "max": 2400}),
            "target_pixels": ("INT", {"default": 409600, "min": 65536, "max": 2097152}),
            "max_seconds": ("INT", {"default": 600, "min": 1, "max": 3600}),
            "mode": ("INT", {"default": 0, "min": 0, "max": len(MODES) - 1}),
            "canny_low": ("INT", {"default": 100, "min": 1, "max": 254}),
            "canny_high": ("INT", {"default": 200, "min": 2, "max": 255}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "INT", "INT")
    RETURN_NAMES = ("source_frames", "ctx", "width", "height")
    FUNCTION = "run"
    CATEGORY = "SwapChain/Control"

    async def run(self, **kw):
        return await asyncio.to_thread(self._run, **kw)

    def _run(self, video, width, height, max_chunk_frames, target_pixels, max_seconds, mode, canny_low, canny_high):
        work = tempfile.mkdtemp(prefix="ctlmap_")
        src = _resolve(video, work)
        if not src:
            raise RuntimeError("video is empty: give the source clip (/video1:URL) or the previous step (/video1:R<hash>)")
        st = read_tags(src)
        if st.get("tag") == RENDER_TAG:
            raise RuntimeError("this is a control RENDER chain file: continue it in the render workflow")
        if st:
            if st.get("done"):
                raise RuntimeError("this control map is already complete: give it to the render workflow")
            ctx = dict(st, prev=src, step=st["step"] + 1, work=work, guide_clip="", guide_audio="")
            source, stream = src, 1
        else:
            info = core.probe(src)
            vs, secs = core.main_video(info)
            secs = min(secs, float(max_seconds))
            w, h = core.pick_size(int(vs["width"]), int(vs["height"]), width, height, target_pixels)
            guide = core.prepare_guide(src, os.path.join(work, "source.mp4"), w, h, secs)
            audio = core.extract_audio(src, os.path.join(work, "source_audio.m4a"), secs)
            ctx = {"tag": MAP_TAG, "prev": "", "work": work, "guide_clip": guide, "guide_audio": audio or "",
                   "has_audio": bool(audio), "w": w, "h": h, "total_frames": count_frames(guide), "cursor": 0, "step": 1,
                   "mode": int(mode), "low": int(canny_low), "high": int(canny_high), "chunk": int(max_chunk_frames)}
            source, stream = guide, 0
        n = min(int(ctx["chunk"]), ctx["total_frames"] - ctx["cursor"])
        ctx["frames"] = n
        frames = decode_frames(source, stream, ctx["cursor"], n, ctx["w"], ctx["h"])
        return (_image_tensor(frames), json.dumps(ctx), ctx["w"], ctx["h"])


class ControlMapFilter:
    """Per-frame control map (mode, thresholds from ctx): 0 canny edges, 1 grayscale. Per frame, so chunk joins are exact."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "ctx": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "SwapChain/Control"

    async def run(self, images, ctx):
        return await asyncio.to_thread(self._run, images, ctx)

    def _run(self, images, ctx):
        import cv2
        import torch
        c = json.loads(ctx)
        src = (images.cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)
        out = np.empty_like(src)
        for i, f in enumerate(src):
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            if MODES[c["mode"]] == "canny":
                g = cv2.Canny(g, c["low"], c["high"], L2gradient=True)
            out[i] = g[..., None]
        return (torch.from_numpy(out.astype(np.float32) / 255.0),)


class ControlMapFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "ctx": ("STRING", {"forceInput": True}),
                             "filename_prefix": ("STRING", {"default": "video/ControlMap"}),
                             "status_card": ("INT", {"default": 1, "min": 0, "max": 1})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "SwapChain/Control"

    async def run(self, images, ctx, filename_prefix, status_card):
        return await asyncio.to_thread(self._run, images, ctx, filename_prefix, status_card)

    def _run(self, images, ctx, filename_prefix, status_card):
        c = json.loads(ctx)
        work = c["work"]
        frames = (images.cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)[: c["frames"]]
        clip = encode_video(frames, os.path.join(work, "newmap.mp4"), crf=12)
        cursor = c["cursor"] + c["frames"]
        done = cursor >= c["total_frames"]
        state = {k: c[k] for k in ("tag", "has_audio", "w", "h", "total_frames", "step", "mode", "low", "high", "chunk")}
        state.update(cursor=cursor, done=done)
        sub, name, out_path = output_file(filename_prefix, c["step"])
        core.finish(work, clip, c["prev"] or None, c["guide_clip"] or None, c["guide_audio"] or None, None, state, out_path,
                    c["total_frames"] / FPS)
        left = 0 if done else math.ceil((c["total_frames"] - cursor) / c["chunk"])
        return shown_outputs(sub, name, out_path, work, status_card, c["step"], left, done)


# ------------------------------------------------------------------------------------------------- control render chain

def wrap_prompt(prompt, has_ref, style_on):
    """The H3 ref2va prompt around the user's words. The tags are built here because Graydient strips <...> from prompts."""
    if "description:" in prompt or "<Picture" in prompt:
        body = prompt
    elif has_ref:
        body = ("subject_definitions: <Subject 1> is the main character shown in <Picture 1>. retention_analysis: <Subject 1>: "
                "fully_preserved - the face, hair, clothing, proportions, materials and rendering style stay exactly as in "
                "<Picture 1>. detailed_description: [Shot 1] <Subject 1> in this scene: " + prompt)
    else:
        body = "integrated_multimodal_description: [Shot 1] " + prompt
    return TRIGGER + chr(10) + body if has_ref and style_on else body


def render_plan(cursor, total, chunk, has_prev):
    """-> (overlap, start frame, model frame count on the 17k+5 grid, new frames kept)."""
    ov = TAIL if has_prev and cursor >= TAIL else 0
    start = cursor - ov
    cap = core.snap_down(chunk)
    remaining = total - start
    # A chunk with an anchor always renders at full length: a short remainder (e.g. 39 frames) is far below the trained
    # length, ignores the tail guide and redraws the scene from the reference. The extra frames are trimmed by `keep`.
    frames = cap if ov or remaining > cap else core.snap_up(remaining)
    keep = min(frames - ov, total - cursor)
    return ov, start, frames, keep


def render_steps_left(cursor, total, chunk):
    n = 0
    while cursor < total and n < 10000:
        cursor += render_plan(cursor, total, chunk, True)[3]
        n += 1
    return n


class ControlRenderLoad:
    """Step 1: video = the control video (a finished map, or any depth / pose / sketch video), prompt = the look,
    image1 (optional) = the identity / style reference, kept in the chain and shown to the model on every chunk (without
    it, a frame of step 1 becomes the reference). Later steps: video = the previous step's result.
    A prompt of 4+ words on a later step replaces the stored one; reroll shifts the stored seed."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("STRING", {"default": ""}),
            "image1": ("STRING", {"default": ""}),
            "prompt": ("STRING", {"default": "", "multiline": True}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384}),
            "max_chunk_frames": ("INT", {"default": 90, "min": 22, "max": 243}),
            "target_pixels": ("INT", {"default": 262144, "min": 65536, "max": 2097152}),
            "max_seconds": ("INT", {"default": 600, "min": 1, "max": 3600}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 60}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "keep_source_audio": ("INT", {"default": 0, "min": 0, "max": 1}),
            "reroll": ("INT", {"default": 0, "min": 0, "max": 1000000}),
            "style_ds": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
            "style_v11": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 3.0, "step": 0.05}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "BOOLEAN", "INT", "INT", "INT", "STRING", "FLOAT", "INT", "INT", "STRING", "IMAGE",
                    "BOOLEAN", "FLOAT", "FLOAT")
    RETURN_NAMES = ("control_frames", "anchor", "anchor_ready", "frames", "width", "height", "prompt", "strength", "steps",
                    "seed", "ctx", "reference", "reference_ready", "style_ds", "style_v11")
    FUNCTION = "run"
    CATEGORY = "SwapChain/Control"

    async def run(self, **kw):
        return await asyncio.to_thread(self._run, **kw)

    def _run(self, video, image1, prompt, width, height, max_chunk_frames, target_pixels, max_seconds, strength, steps,
             seed, keep_source_audio, reroll, style_ds=1.0, style_v11=1.5):
        work = tempfile.mkdtemp(prefix="ctlrender_")
        src = _resolve(video, work)
        if not src:
            raise RuntimeError("video is empty: give the control video (/video1:URL or R<hash>) or the previous render step")
        st = read_tags(src)
        if st.get("tag") == RENDER_TAG:
            if st.get("done"):
                raise RuntimeError("this render is already complete: nothing left to render")
            ctx = dict(st, prev=src, step=st["step"] + 1, work=work,
                       ref_png=core.extract_cover(src, os.path.join(work, "reference.png")))
            # Graydient needs some prompt text on every submit, so a filler word ("go", "next") must not replace the look
            ctx["prompt"] = prompt.strip() if len(prompt.split()) >= NEW_PROMPT_WORDS else st["prompt"]
            control, stream = src, 1
        else:
            if not prompt.strip():
                raise RuntimeError("the first step needs a prompt describing the look and the scene")
            info = core.probe(src)
            vs, secs = core.main_video(info)
            secs = min(secs, float(max_seconds))
            w, h = core.pick_size(int(vs["width"]), int(vs["height"]), width, height, target_pixels)
            guide = core.prepare_guide(src, os.path.join(work, "control.mp4"), w, h, secs)
            audio = core.extract_audio(src, os.path.join(work, "control_audio.m4a"), secs)
            ctx = {"tag": RENDER_TAG, "prev": "", "work": work, "control_clip": guide, "control_audio": audio or "",
                   "has_source_audio": bool(audio), "w": w, "h": h, "total_frames": count_frames(guide), "cursor": 0,
                   "step": 1, "prompt": prompt.strip(), "strength": float(strength), "steps": int(steps),
                   "seed": int(seed), "keep_source_audio": int(keep_source_audio), "chunk": int(max_chunk_frames),
                   "style_ds": float(style_ds), "style_v11": float(style_v11), "ref_png": ""}
            img = _resolve(image1, work)
            if img:
                im = Image.open(img).convert("RGB")
                im.thumbnail((1024, 1024))
                ctx["ref_png"] = os.path.join(work, "reference.png")
                im.save(ctx["ref_png"])
            control, stream = guide, 0
        ov, start, frames, keep = render_plan(ctx["cursor"], ctx["total_frames"], ctx["chunk"], bool(ctx["prev"]))
        ctx.update(ov=ov, frames=frames, keep=keep)
        w, h = ctx["w"], ctx["h"]
        control_frames = decode_frames(control, stream, start, frames, w, h)

        anchor, ready = np.zeros((1, h, w, 3), np.uint8), False
        if ov:
            anchor, ready = decode_frames(ctx["prev"], 0, ctx["cursor"] - ov, ov, w, h), True
        has_ref = bool(ctx["ref_png"])
        ref = np.asarray(Image.open(ctx["ref_png"]).convert("RGB"))[None].copy() if has_ref else np.zeros((1, h, w, 3), np.uint8)
        style_on = ctx["style_ds"] > 0 or ctx["style_v11"] > 0
        return (_image_tensor(control_frames), _image_tensor(anchor), ready, frames, w, h,
                wrap_prompt(ctx["prompt"], has_ref, style_on), ctx["strength"], ctx["steps"],
                (ctx["seed"] + int(reroll)) % (2 ** 63), json.dumps(ctx), _image_tensor(ref), has_ref,
                ctx["style_ds"] if has_ref else 0.0, ctx["style_v11"] if has_ref else 0.0)


class ControlRenderFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "ctx": ("STRING", {"forceInput": True}),
                             "filename_prefix": ("STRING", {"default": "video/ControlRender"}),
                             "color_match_frames": ("INT", {"default": 24, "min": 0, "max": 96}),
                             "status_card": ("INT", {"default": 1, "min": 0, "max": 1})},
                "optional": {"audio": ("AUDIO",)}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "SwapChain/Control"

    async def run(self, images, ctx, filename_prefix, color_match_frames, status_card, audio=None):
        return await asyncio.to_thread(self._run, images, ctx, filename_prefix, color_match_frames, status_card, audio)

    def _run(self, images, ctx, filename_prefix, color_match_frames, status_card, audio=None):
        c = json.loads(ctx)
        work, ov, keep, prev, w, h = c["work"], c["ov"], c["keep"], c["prev"], c["w"], c["h"]
        frames = (images.cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)
        if frames.shape[1:3] != (h, w):
            raise RuntimeError(f"model output {frames.shape[2]}x{frames.shape[1]} does not match the chain size {w}x{h}")
        if ov and int(color_match_frames) > 0:
            tail = decode_frames(prev, 0, c["cursor"] - ov, ov, w, h)
            body = core.color_match(frames, ov, tail, int(color_match_frames))[:keep]
        else:
            body = frames[ov: ov + keep]
        clip = encode_video(body, os.path.join(work, "newclip.mp4"))
        video = concat_video([self._split_video(prev, work), clip] if prev else [clip], work)
        cursor = c["cursor"] + len(body)
        done = cursor >= c["total_frames"]

        # sound for the whole result so far
        per = SR / FPS
        total_n = int(round(cursor * per))
        source_audio = None
        if c["has_source_audio"]:
            source_audio = (prev, 1) if prev else (c["control_audio"], 0)
        pcm = None
        if c["keep_source_audio"] and source_audio:
            pcm = fit_len(pcm_read(*source_audio), total_n)
        elif audio is not None:
            wave = audio["waveform"][0].cpu().numpy().T.astype(np.float32)
            if wave.shape[1] == 1:
                wave = np.repeat(wave, 2, axis=1)
            wave = resample(wave[:, :2], audio["sample_rate"])
            first = int(round(ov * per))
            new = fit_len(wave[first:], total_n - int(round(c["cursor"] * per)))
            fade = min(len(new), SR // 100)
            new[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            old = fit_len(pcm_read(prev, 0), int(round(c["cursor"] * per))) if prev else np.zeros((0, 2), np.float32)
            if len(old):
                old[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
            pcm = np.concatenate([old, new], axis=0)

        state = {k: c[k] for k in ("tag", "has_source_audio", "w", "h", "total_frames", "step", "prompt", "strength",
                                   "steps", "seed", "keep_source_audio", "chunk", "style_ds", "style_v11")}
        state.update(cursor=cursor, done=done)
        sub, name, out_path = output_file(filename_prefix, c["step"])
        args = ["-i", video]
        n = 1
        a_map = None
        if pcm is not None:
            raw = os.path.join(work, "sound.f32")
            np.ascontiguousarray(pcm, np.float32).tofile(raw)
            args += ["-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", raw]
            a_map, n = f"{n}:a:0", n + 1
        carry = []
        if not done:
            if prev:
                args += ["-i", prev]
                carry = ["-map", f"{n}:v:1"] + (["-map", f"{n}:a:1"] if c["has_source_audio"] else [])
                n += 1
            else:
                args += ["-i", c["control_clip"]]
                carry = ["-map", f"{n}:v:0"]
                n += 1
                if c["control_audio"]:
                    args += ["-i", c["control_audio"]]
                    carry += ["-map", f"{n}:a:0"]
                    n += 1
        if not done:
            ref_png = c["ref_png"]
            if not ref_png:
                ref_png = os.path.join(work, "reference.png")
                Image.fromarray(body[len(body) // 3]).save(ref_png)
            args += ["-i", ref_png]
            carry += ["-map", f"{n}:v:0"]
            n += 1
        args += ["-map", "0:v:0"] + (["-map", a_map] if a_map else [])
        # a source audio track can only be carried as audio stream 1, so a silent audio 0 is needed in front of it
        if not done and c["has_source_audio"] and a_map is None:
            raise RuntimeError("no generated audio to place before the carried source audio")
        args += carry + ["-c:v", "copy"]
        if a_map:
            args += ["-c:a:0", "aac", "-b:a:0", "192k"]
            if not done and c["has_source_audio"]:
                args += ["-c:a:1", "copy", "-disposition:a:0", "default", "-disposition:a:1", "0"]
        if not done:
            args += ["-c:v:2", "png", "-disposition:v:0", "default", "-disposition:v:1", "0", "-disposition:v:2", "attached_pic"]
        args += ["-metadata", "comment=" + json.dumps(state, separators=(",", ":")), "-movflags", "+faststart", out_path]
        _ff(args, "final mux")
        left = 0 if done else render_steps_left(cursor, c["total_frames"], c["chunk"])
        return shown_outputs(sub, name, out_path, work, status_card, c["step"], left, done)

    @staticmethod
    def _split_video(prev, work):
        out = os.path.join(work, "prev_video.mp4")
        _ff(["-i", prev, "-map", "0:v:0", "-c", "copy", out], "previous video split")
        return out


class ControlTailLock:
    """Writes the previous step's last frames into the start of the H3 latent and masks them (0 = keep), so the sampler holds
    them at every step and only generates what follows. Uses core per-row masking (ComfyUI PR 15375)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",), "vae": ("VAE",), "anchor": ("IMAGE",),
                             "ready": ("BOOLEAN", {"forceInput": True})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    CATEGORY = "SwapChain/Control"

    def run(self, latent, vae, anchor, ready):
        if not ready:
            return (latent,)
        import torch
        from comfy.nested_tensor import NestedTensor
        video, audio = latent["samples"].unbind()
        tail = vae.encode(anchor[:TAIL, :, :, :3]).to(video.device, video.dtype)
        rows = tail.shape[2]
        if tail.shape[-2:] != video.shape[-2:] or rows >= video.shape[2]:
            raise RuntimeError(f"tail latent {tuple(tail.shape)} does not fit the render latent {tuple(video.shape)}")
        video = video.clone()
        video[:, :, :rows] = tail
        video_mask = torch.ones_like(video)
        video_mask[:, :, :rows] = 0
        return (dict(latent, samples=NestedTensor((video, audio)),
                     noise_mask=NestedTensor((video_mask, torch.ones_like(audio)))),)


NODE_CLASS_MAPPINGS = {
    "ControlTailLock": ControlTailLock,
    "ControlMapLoad": ControlMapLoad,
    "ControlMapFilter": ControlMapFilter,
    "ControlMapFinish": ControlMapFinish,
    "ControlRenderLoad": ControlRenderLoad,
    "ControlRenderFinish": ControlRenderFinish,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ControlTailLock": "Control Render - Lock Previous Tail",
    "ControlMapLoad": "Control Map - Load / Continue",
    "ControlMapFilter": "Control Map - Filter",
    "ControlMapFinish": "Control Map - Stitch and Save",
    "ControlRenderLoad": "Control Render - Load / Continue",
    "ControlRenderFinish": "Control Render - Stitch and Save",
}
