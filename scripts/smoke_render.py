"""Smoke-test /render with a signed JWT."""
import asyncio, json, os, struct, sys, time
import jwt as pyjwt
import websockets

# Read JWT_SECRET from the same .env file the backend uses.
def _load_env():
    env_path = "/workspace/.env"
    if not os.path.exists(env_path):
        return {}
    out = {}
    for line in open(env_path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out

# .env is one level up from /workspace/scripts via the bind mount layout
_env = _load_env()
SECRET = os.environ.get("JWT_SECRET", _env.get("JWT_SECRET", ""))
AUD    = os.environ.get("JWT_AUDIENCE", _env.get("JWT_AUDIENCE", "ymid-render"))
URL    = "ws://127.0.0.1:8012/render"

if not SECRET:
    print("WARN: no JWT_SECRET found, smoke will be rejected"); sys.exit(1)


def sign(secret=SECRET):
    now = int(time.time())
    return pyjwt.encode(
        {"sub": "test-user-1", "aud": AUD, "iat": now, "exp": now + 600,
         "voice": "libai"},
        secret, algorithm="HS256",
    )


async def main():
    token = sign()
    print(f"[smoke] token len={len(token)}")
    async with websockets.connect(f"{URL}?token={token}", max_size=64*1024*1024) as ws:
        await ws.send(json.dumps({
            "type": "chat",
            "request_id": "r1",
            "messages": [
                {"role": "system", "content": "你是 grandma 林阿嬤，1932 生於台南，講話溫柔慈祥，用一兩句話回應。 /no_think"},
                {"role": "user", "content": "奶奶你還記得我嗎？"},
            ],
        }))
        text = ""; chunks = 0
        while True:
            m = await asyncio.wait_for(ws.recv(), timeout=180)
            if isinstance(m, str):
                d = json.loads(m)
                if d["type"] == "text_delta": text += d["text"]
                elif d["type"] == "done":
                    print(f"\n[smoke] done req={d.get('request_id')}  text={text!r}  chunks={chunks}")
                    break
                elif d["type"] == "error":
                    print(f"\n[smoke] error: {d}")
                    break
            else:
                meta_len = struct.unpack("<I", m[:4])[0]
                meta = json.loads(m[4:4+meta_len].decode("utf-8"))
                chunks += 1
                print(f"[smoke] chunk {meta['chunk_id']} '{meta['sentence'][:20]}'")


# Bad-token test
async def bad():
    bad_token = pyjwt.encode({"sub": "x", "exp": int(time.time())+60},
                              "WRONG-SECRET", algorithm="HS256")
    try:
        async with websockets.connect(f"{URL}?token={bad_token}") as ws:
            print("[smoke] BAD TOKEN ACCEPTED (bug)")
    except Exception as e:
        print(f"[smoke] bad token rejected: {type(e).__name__}: {e}")


if __name__ == "__main__":
    asyncio.run(main())
    asyncio.run(bad())
