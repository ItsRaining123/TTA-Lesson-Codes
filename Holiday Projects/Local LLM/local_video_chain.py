import base64
import os
import time

import httpx
import imageio.v3 as iio
from dotenv import load_dotenv

load_dotenv()

studio = httpx.Client(
    base_url="http://192.168.100.12:8888", headers={"Authorization": "Bearer " + os.getenv("API_KEY")}, timeout=None
)

MODEL = "unsloth/Wan2.2-TI2V-5B-GGUF"
STYLE = ""

PROMPTS = []
OUTPUT = "video_chained.mp4"
SEED = 42  # fixed seed helps keep the look consistent between clips


def call(method, path, **kwargs):
    response = studio.request(method, path, **kwargs)
    response.raise_for_status()
    return response

def generate_clip(prompt, first_frame=None):
    """Generate one clip and return its mp4 bytes."""
    body = {"model": MODEL, "prompt": prompt, "seed": SEED}
    if first_frame is not None:
        body["first_frame"] = first_frame  # image-to-video: start from this image
    job = call("POST", "/v1/videos", json=body).json()
    while job["status"] in ("queued", "in_progress"):
        time.sleep(5)
        job = call("GET", f"/v1/videos/{job['id']}").json()
    if job["status"] != "completed":
        raise RuntimeError(job.get("error"))
    return call("GET", f"/v1/videos/{job['id']}/content").content


def last_frame_as_data_url(mp4_bytes):
    """Take the final frame of a clip and encode it as a PNG data URL."""
    frames = iio.imread(mp4_bytes, extension=".mp4")
    png = iio.imwrite("<bytes>", frames[-1], extension=".png")
    return "data:image/png;base64," + base64.b64encode(png).decode()


clips = []
first_frame = None
for i, prompt in enumerate(PROMPTS, start=1):
    print(f"Generating clip {i}/{len(PROMPTS)}...")
    clip = generate_clip(prompt, first_frame)
    with open(f"video_part{i}.mp4", "wb") as f:
        f.write(clip)
    clips.append(clip)
    first_frame = last_frame_as_data_url(clip)

# Stitch the clips together. Each clip after the first begins with the same
# frame the previous one ended on, so drop that duplicate frame.
fps = iio.immeta(clips[0], extension=".mp4").get("fps", 24)
all_frames = []
for i, clip in enumerate(clips):
    frames = list(iio.imread(clip, extension=".mp4"))
    all_frames.extend(frames if i == 0 else frames[1:])
iio.imwrite(OUTPUT, all_frames, fps=fps, extension=".mp4")
print(f"Saved {OUTPUT}: {len(all_frames)} frames, {len(all_frames) / fps:.1f} seconds")
