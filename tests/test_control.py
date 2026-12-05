"""Local end-to-end test of both control chains with real ffmpeg. The render 'model' returns the control frames unchanged,
so any misalignment between the chunks shows up as a pixel difference."""
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = tempfile.mkdtemp(prefix="ctl_out_")
inp = tempfile.mkdtemp(prefix="ctl_in_")
fp = types.ModuleType("folder_paths")
fp.get_output_directory = lambda: out
fp.get_input_directory = lambda: inp
sys.modules["folder_paths"] = fp
spec = importlib.util.spec_from_file_location("swapchain", os.path.join(root, "__init__.py"), submodule_search_locations=[root])
m = importlib.util.module_from_spec(spec)
sys.modules["swapchain"] = m
spec.loader.exec_module(m)
from swapchain import control, core  # noqa: E402

N = m.NODE_CLASS_MAPPINGS


def ff(*a):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *a], check=True)


def run(name, **kw):
    return asyncio.run(N[name]().run(**kw))


def path_of(result, i=0):
    item = result["ui"]["images"][i]
    return os.path.join(out, item["subfolder"], item["filename"])


def streams(path):
    s = core.probe(path)["streams"]
    return sum(x["codec_type"] == "video" for x in s), sum(x["codec_type"] == "audio" for x in s)


def frames_of(path):
    s = core.main_video(core.probe(path))[0]
    n = control.count_frames(path)
    return control.decode_frames(path, 0, 0, n, int(s["width"]), int(s["height"]))


def diff(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


for name, audio in (("source.mp4", True), ("silent.mp4", False)):
    extra = ["-f", "lavfi", "-i", "sine=f=300:d=10", "-c:a", "aac"] if audio else []
    ff("-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=10", *extra, "-c:v", "libx264", "-pix_fmt", "yuv420p",
       os.path.join(inp, name))


def make_map(src, chunk, mode):
    video, steps = src, 0
    while True:
        frames, ctx, w, h = run("ControlMapLoad", video=video, width=0, height=0, max_chunk_frames=chunk,
                                target_pixels=262144, max_seconds=600, mode=mode, canny_low=100, canny_high=200)
        (maps,) = run("ControlMapFilter", images=frames, ctx=ctx)
        res = run("ControlMapFinish", images=maps, ctx=ctx, filename_prefix="video/ControlMap", status_card=1)
        video, steps = path_of(res), steps + 1
        st = control.read_tags(video)
        if st["done"]:
            return video, steps, res


for src in ("source.mp4", "silent.mp4"):
    whole, n1, _ = make_map(src, 2400, 0)
    parts, n3, res = make_map(src, 100, 0)
    a, b = frames_of(whole), frames_of(parts)
    assert (n1, n3) == (1, 3), (n1, n3)
    assert len(a) == len(b) == 240, (len(a), len(b))
    assert diff(a, b) < 1.0, diff(a, b)
    assert streams(parts) == (1, 1 if src == "source.mp4" else 0), streams(parts)
    assert len(res["ui"]["images"]) == 2
    print(f"map {src}: 1 step vs 3 steps, 240 frames, mean diff {diff(a, b):.3f}")

    # render chain over the finished map; the fake model echoes the control frames and makes a tone
    for keep_src in (0, 1):
        video, steps, ovs = parts, 0, []
        while True:
            ctl, anchor, ready, frames, w, h, prompt, strength, nsteps, seed, ctx, ref, has_ref, ds, v11 = run(
                "ControlRenderLoad", video=video, image1="", prompt="a look" if steps == 0 else "go", width=0, height=0,
                max_chunk_frames=90, target_pixels=262144, max_seconds=600, strength=0.8, steps=12, seed=7,
                keep_source_audio=keep_src, reroll=0)
            c = json.loads(ctx)
            assert (frames - 5) % 17 == 0 and len(ctl) == frames and "a look" in prompt and seed == 7 and nsteps == 12
            assert ready == (steps > 0) and len(anchor) == (22 if steps else 1)
            assert has_ref == (steps > 0) and (("<Picture 1>" in prompt) == has_ref) and (ds > 0) == has_ref
            tone = {"waveform": torch.sin(torch.arange(int(frames / 24 * 32000)) * 0.05).repeat(1, 2, 1), "sample_rate": 32000}
            res = run("ControlRenderFinish", images=ctl, ctx=ctx, filename_prefix="video/ControlRender",
                      color_match_frames=0, status_card=1, audio=tone)
            video, steps = path_of(res), steps + 1
            st = control.read_tags(video)
            ovs.append(c["ov"])
            if not st["done"]:
                assert streams(video) == (3, 2 if src == "source.mp4" else 1), streams(video)
            else:
                break
        got = frames_of(video)
        assert len(got) == 240, len(got)
        assert streams(video) == (1, 1), streams(video)
        worst = max(diff(got[i], b[i]) for i in range(240))
        assert worst < 6.0, worst
        secs = len(control.pcm_read(video)) / control.SR
        assert abs(secs - 10.0) < 0.1, secs
        print(f"render {src} keep_source_audio={keep_src}: {steps} steps, overlaps {ovs}, worst frame diff {worst:.2f}, "
              f"audio {secs:.2f}s")

# a given picture is the reference from step 1 on, and is what later steps get back
ff("-f", "lavfi", "-i", "color=c=red:s=200x200", "-frames:v", "1", os.path.join(inp, "style.png"))
r = run("ControlRenderLoad", video=parts, image1="style.png", prompt="x", width=0, height=0, max_chunk_frames=90,
        target_pixels=262144, max_seconds=600, strength=1.0, steps=6, seed=1, keep_source_audio=0, reroll=2)
assert r[2] is False and r[12] is True and float(r[11][0, 5, 5, 0]) > 0.9 and r[9] == 3 and r[6].startswith("Styl3_transf3r")
res = run("ControlRenderFinish", images=r[0], ctx=r[10], filename_prefix="video/Ref", color_match_frames=0, status_card=0,
          audio={"waveform": torch.zeros(1, 2, 120000), "sample_rate": 32000})
r2 = run("ControlRenderLoad", video=path_of(res), image1="", prompt="go", width=0, height=0, max_chunk_frames=90,
         target_pixels=262144, max_seconds=600, strength=1.0, steps=6, seed=0, keep_source_audio=0, reroll=0)
assert r2[12] is True and float(r2[11][0, 5, 5, 0]) > 0.9 and r2[2] is True
print("fixed reference carried + reroll ok")


# tail lock: previous frames become the first latent rows and are masked as keep, audio is generated
class Nested:
    def __init__(self, tensors):
        self.tensors = list(tensors)

    def unbind(self):
        return self.tensors


class Vae:
    def encode(self, frames):
        assert frames.shape[0] == 22 and frames.shape[-1] == 3
        return torch.full((1, 24, 7, frames.shape[1] // 16, frames.shape[2] // 16), 5.0)


nt = types.ModuleType("comfy.nested_tensor")
nt.NestedTensor = Nested
sys.modules["comfy"] = types.ModuleType("comfy")
sys.modules["comfy.nested_tensor"] = nt
latent = {"samples": Nested((torch.zeros(1, 24, 37, 24, 42), torch.zeros(1, 32, 2, 207)))}
lock = m.NODE_CLASS_MAPPINGS["ControlTailLock"]()
assert lock.run(latent, None, None, False)[0] is latent
got = lock.run(latent, Vae(), torch.zeros(22, 384, 672, 3), True)[0]
video, audio = got["samples"].unbind()
video_mask, audio_mask = got["noise_mask"].unbind()
assert float(video[:, :, :7].min()) == 5 and float(video[:, :, 7:].abs().max()) == 0
assert float(video_mask[:, :, :7].max()) == 0 and float(video_mask[:, :, 7:].min()) == 1
assert audio_mask.shape == audio.shape and float(audio_mask.min()) == 1
assert float(latent["samples"].unbind()[0].abs().max()) == 0
print("tail lock ok")
print("ALL OK")
