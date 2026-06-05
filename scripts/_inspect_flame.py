"""Print structure of ARTalk's FLAME_with_eye.pt + the skin.glb morph targets
so we know exactly what dimensions to project between."""
import sys, os, json, zipfile, io, struct
import torch

# 1) FLAME_with_eye.pt
print("=== FLAME_with_eye.pt ===")
d = torch.load("/workspace/repos/ARTalk/assets/FLAME_with_eye.pt", map_location="cpu", weights_only=True)
print("keys:", list(d.keys()))
for k, v in d.items():
    if torch.is_tensor(v):
        print(f"  {k:<30} {tuple(v.shape)}  {v.dtype}")
    else:
        print(f"  {k:<30} type={type(v).__name__}")

# 2) skin.glb from my_avatar.zip
print("\n=== my_avatar.zip → skin.glb ===")
zp = "/workspace/outputs/my_avatar.zip"
with zipfile.ZipFile(zp) as zf:
    skin_name = [n for n in zf.namelist() if n.endswith("skin.glb")][0]
    glb = zf.read(skin_name)
print(f"skin.glb size: {len(glb)/1024:.0f} KB")

# Parse glTF header
assert glb[:4] == b"glTF"
length = struct.unpack("<I", glb[8:12])[0]
# chunk 0 = JSON
clen = struct.unpack("<I", glb[12:16])[0]
ctype = glb[16:20]
assert ctype == b"JSON"
jbytes = glb[20:20+clen]
gltf = json.loads(jbytes.decode("utf-8"))
# chunk 1 = BIN
off = 20 + clen
blen = struct.unpack("<I", glb[off:off+4])[0]
btype = glb[off+4:off+8]
assert btype == b"BIN\x00"
binbuf = glb[off+8:off+8+blen]

# Find the mesh with morphs
meshes = gltf.get("meshes", [])
for mi, m in enumerate(meshes):
    for pi, p in enumerate(m.get("primitives", [])):
        targets = p.get("targets", [])
        if not targets: continue
        print(f"  mesh[{mi}] prim[{pi}] targets={len(targets)} pos_attr={p['attributes'].get('POSITION')}")
        pos_acc = gltf["accessors"][p["attributes"]["POSITION"]]
        print(f"    POSITION count={pos_acc['count']} type={pos_acc['type']} component={pos_acc['componentType']}")
        # first target POSITION
        t0 = targets[0]
        if "POSITION" in t0:
            tacc = gltf["accessors"][t0["POSITION"]]
            print(f"    target0 POSITION count={tacc['count']} type={tacc['type']}")
print("morphTargetCount:", len(meshes[0]["primitives"][0].get("targets", [])))
# Also names if present in extras / extensions
if "extras" in meshes[0]:
    print("extras keys:", list(meshes[0].get("extras", {}).keys()))
if "extras" in meshes[0]["primitives"][0]:
    print("prim extras:", meshes[0]["primitives"][0].get("extras"))
