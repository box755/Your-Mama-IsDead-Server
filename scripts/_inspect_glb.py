"""Inspect a glb file: morphs / nodes / skins / bones / vertex count."""
import sys, struct, json

path = sys.argv[1]
glb = open(path, "rb").read()
clen = struct.unpack("<I", glb[12:16])[0]
gltf = json.loads(glb[20:20+clen].decode("utf-8"))
m = gltf["meshes"][0]
p0 = m["primitives"][0]
n_morph = len(p0.get("targets", []))
n_nodes = len(gltf["nodes"])
n_skins = len(gltf.get("skins", []))
n_bones = len(gltf["skins"][0]["joints"]) if n_skins else 0
pos_idx = p0["attributes"]["POSITION"]
pos_acc = gltf["accessors"][pos_idx]
n_pos = pos_acc["count"]
print(f"morphs={n_morph} nodes={n_nodes} skins={n_skins} bones={n_bones} verts={n_pos}")
names_extras = m.get("extras", {}).get("targetNames", [])
if names_extras:
    print(f"targetNames[:8] = {names_extras[:8]}")
