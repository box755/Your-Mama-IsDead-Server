"""List all bone names + morph target names from a skin.glb so we can write
the right regex for lockedBones and confirm A2E/ARTalk channels map right."""
import sys, struct, json, zipfile

def inspect(p: str):
    if p.endswith(".zip"):
        with zipfile.ZipFile(p) as zf:
            sk = [n for n in zf.namelist() if n.endswith("skin.glb")][0]
            glb = zf.read(sk)
    else:
        glb = open(p, "rb").read()
    clen = struct.unpack("<I", glb[12:16])[0]
    gltf = json.loads(glb[20:20+clen].decode("utf-8"))
    skins = gltf.get("skins", [])
    nodes = gltf["nodes"]
    print(f"=== {p} ===")
    print(f"skins: {len(skins)}, bones: {len(skins[0]['joints']) if skins else 0}")
    eye_like = []
    jaw_like = []
    head_like = []
    for j in skins[0]["joints"]:
        n = nodes[j].get("name", f"node{j}")
        low = n.lower()
        if "eye" in low or "pupil" in low or "iris" in low:
            eye_like.append(n)
        if "jaw" in low or "mouth" in low or "lip" in low:
            jaw_like.append(n)
        if low == "head" or low.startswith("head_"):
            head_like.append(n)
    print(f"head-ish ({len(head_like)}): {head_like[:6]}")
    print(f"jaw-ish ({len(jaw_like)}): {jaw_like[:30]}")
    print(f"eye-ish ({len(eye_like)}): {eye_like}")

for p in sys.argv[1:]:
    inspect(p)
