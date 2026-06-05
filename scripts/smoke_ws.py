"""Smoke-test the avatar chat backend over the WebSocket."""
import asyncio, json, struct, sys
import websockets

URL = "ws://127.0.0.1:8012/ws"
TEXT = sys.argv[1] if len(sys.argv) > 1 else "你好，請用一句話自我介紹。"


async def main():
    async with websockets.connect(URL, max_size=64 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"type": "user", "text": TEXT}))
        chunks_seen = 0
        text_seen = ""
        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=180)
            except asyncio.TimeoutError:
                print("[client] timeout"); break
            if isinstance(msg, str):
                m = json.loads(msg)
                if m["type"] == "text_delta":
                    text_seen += m["text"]
                elif m["type"] == "done":
                    print(f"\n[client] DONE. text={text_seen!r} chunks={chunks_seen}")
                    break
                elif m["type"] == "error":
                    print(f"\n[client] ERROR {m['msg']}")
                    break
            else:
                meta_len = struct.unpack("<I", msg[:4])[0]
                meta = json.loads(msg[4:4+meta_len].decode("utf-8"))
                chunks_seen += 1
                print(f"[client] chunk {meta['chunk_id']} "
                      f"audio={meta['audio_len']//1024}KB "
                      f"frames={meta['num_frames']} "
                      f"sentence={meta['sentence']!r}")


asyncio.run(main())
