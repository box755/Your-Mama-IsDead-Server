"""Smoke + INSPECT — runs a WS query, then dumps stats of the 52-d ARKit
frames in each chunk so we can confirm jawOpen / mouth channels are alive."""
import asyncio, json, struct, sys
import numpy as np
import websockets

URL = "ws://127.0.0.1:8012/ws"
TEXT = sys.argv[1] if len(sys.argv) > 1 else "今天天氣真好你今天過得怎麼樣"

# Fixed channel order from a2e_libai.json metadata
EYE_LOOK = list(range(10, 18))
EYE_BLINK = [8, 9]
INTERESTING = {
    8: "eyeBlinkLeft", 9: "eyeBlinkRight",
    24: "jawOpen", 25: "jawRight",
    26: "mouthClose", 27: "mouthDimpleLeft", 30: "mouthFunnel",
    36: "mouthPucker", 37: "mouthRight", 41: "mouthSmileLeft",
    42: "mouthSmileRight", 47: "mouthStretchLeft",
}


async def main():
    async with websockets.connect(URL, max_size=64 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"type": "user", "text": TEXT}))
        chunk_id = 0
        text_seen = ""
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=180)
            if isinstance(msg, str):
                m = json.loads(msg)
                if m["type"] == "text_delta": text_seen += m["text"]
                elif m["type"] == "done":
                    print(f"\nFinal text: {text_seen!r}"); return
                elif m["type"] == "error":
                    print(f"ERROR {m['msg']}"); return
            else:
                meta_len = struct.unpack("<I", msg[:4])[0]
                meta = json.loads(msg[4:4+meta_len].decode("utf-8"))
                a_off = 4 + meta_len
                f_off = a_off + meta["audio_len"]
                p_off = f_off + meta["frames_len"]
                frames = np.frombuffer(msg[f_off:p_off], dtype=np.float32).reshape(-1, 52)
                pose = None
                if meta.get("pose_len", 0) > 0:
                    pose = np.frombuffer(msg[p_off:p_off + meta["pose_len"]],
                                         dtype=np.float32).reshape(-1, 3)
                print(f"\n--- chunk {meta['chunk_id']} '{meta['sentence'][:30]}' frames={frames.shape[0]} ---")
                # eyeLook should be ~0 (we damp to 0)
                el_max = np.abs(frames[:, EYE_LOOK]).max()
                print(f"  eyeLook (10-17) |max|={el_max:.4f}  (expect ~0)")
                # eyeBlink
                print(f"  eyeBlinkL max={frames[:, 8].max():.3f}  R max={frames[:, 9].max():.3f}")
                # jawOpen
                jaw = frames[:, 24]
                print(f"  jawOpen min={jaw.min():.3f} max={jaw.max():.3f} mean={jaw.mean():.3f}")
                # other mouth channels
                for idx, name in INTERESTING.items():
                    v = frames[:, idx]
                    print(f"  ch{idx:2d} {name:<24} max={v.max():.3f}")
                if pose is not None:
                    print(f"  head_pose |max|={np.abs(pose).max():.3f}")
                chunk_id += 1


asyncio.run(main())
