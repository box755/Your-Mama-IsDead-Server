"""Resume the Qwen3-14B-AWQ shard download with retries."""
import time
from huggingface_hub import hf_hub_download

REPO = "Qwen/Qwen3-14B-AWQ"
DST  = "/workspace/weights/Qwen3-14B-AWQ"
FILES = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
]

for f in FILES:
    for attempt in range(10):
        try:
            print(f"[{f}] attempt {attempt+1}", flush=True)
            p = hf_hub_download(repo_id=REPO, filename=f, local_dir=DST)
            print(f"  done -> {p}", flush=True)
            break
        except Exception as e:
            print(f"  err {type(e).__name__}: {e}", flush=True)
            time.sleep(15)
    else:
        print(f"[{f}] GAVE UP after 10 tries", flush=True)
