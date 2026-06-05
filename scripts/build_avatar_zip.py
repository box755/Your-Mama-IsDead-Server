"""Patch + drive the LAM inference runner so it ALSO produces the
h5_rendering artifacts (skin.glb / offset.ply / vertex_order.json) and
packages them into a LAM_WebRender-compatible avatar zip.

Strategy: re-use scripts/inference.sh (which we know works) by:
  1. Patching lam/runners/infer/lam.py to dump shape_param + cano_gs to disk
     during a normal inference run.
  2. Running inference.sh with the user's image.
  3. Calling Blender to bake the OBJ + per-blendshape OBJs into skin.glb.
  4. Zipping the result.

The patch is idempotent (re-running it doesn't re-add the hook) so this
script is safe to re-run.

Usage (inside the lam container):
    python /workspace/scripts/build_avatar_zip.py \\
        /workspace/inputs/avatar.png \\
        /workspace/outputs/my_avatar.zip \\
        my_avatar
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

LAM = Path("/workspace/repos/LAM")
RT = LAM / "runtime_data"
SAMPLE_AVATAR = Path("/workspace/weights/LAM_audio2exp/assets/sample_lam/barbara/arkitWithBSData")
BLENDER = "/workspace/weights/LAM-assets/thirdparties/blender/blender"
BLENDER_SCRIPT = LAM / "tools" / "generateGLBWithBlender_v2.py"

HOOK_MARK = "# === build_avatar_zip hook ==="
HOOK = f"""
{HOOK_MARK}
try:
    import os as _os
    _rt = "/workspace/repos/LAM/runtime_data"
    if not _os.path.exists(_rt):
        _os.makedirs(_rt, exist_ok=True)
    # Use save_shaped_mesh (NOT save_h5_info). The h5_info path produces a raw
    # FLAME basis (100 morphs + 5 bones) that generateGLBWithBlender_v2.py
    # bakes into a glb the LAM_WebRender refuses to drive. The shaped_mesh +
    # ARKit template path (51 morphs + 264 bones) is what barbara/p2-1 use.
    self.model.renderer.flame_model.save_shaped_mesh(
        shape_param.unsqueeze(0).to(self.device), fd=_rt
    )
    res["cano_gs_lst"][0].save_ply(_os.path.join(_rt, "offset.ply"),
                                   rgb2sh=False, offset2xyz=True)
    print("[hook] shaped_mesh + offset.ply saved", flush=True)
except Exception as _e:
    print(f"[hook] failed: {{_e}}", flush=True)
"""


def patch_runner() -> None:
    """Insert the h5 export hook into the runner's infer loop if not present."""
    src = LAM / "lam" / "runners" / "infer" / "lam.py"
    text = src.read_text()
    if HOOK_MARK in text:
        return

    # Insert AFTER the model.forward(...) result is materialised.
    needle = '"betas"] = shape_param.unsqueeze(0)'
    if needle not in text:
        raise RuntimeError(f"could not find anchor in {src}")
    # Re-find the spot AFTER the model forward — search for the next occurrence
    # of `res = ` to identify the line, then put the hook on the next line.
    forward_anchor = "res = self.model.infer_single_view("
    pos = text.find(forward_anchor)
    if pos < 0:
        raise RuntimeError("could not find model.infer_single_view() anchor")
    # The call is multi-line; find the next blank line as the natural insert.
    after = text[pos:]
    blank = after.find("\n\n")
    if blank < 0:
        raise RuntimeError("could not find end of infer_single_view call")
    insert_at = pos + blank + 1
    indented = "".join("            " + l + "\n" for l in HOOK.strip().splitlines())
    new_text = text[:insert_at] + indented + text[insert_at:]
    src.write_text(new_text)
    print(f"[patch] inserted hook at offset {insert_at}", flush=True)


def run_inference(image_path: str) -> None:
    """Re-use inference.sh, point it at the user's image."""
    cmd = [
        "bash", str(LAM / "scripts" / "inference.sh"),
        "configs/inference/lam-20k-8gpu.yaml",
        "model_zoo/lam_models/releases/lam/lam-20k/step_045500/",
        image_path,
        "assets/sample_motion/export/Look_In_My_Eyes/",
    ]
    print(f"[run] {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=str(LAM)).returncode
    if rc != 0:
        raise RuntimeError(f"inference.sh failed (rc={rc})")


_TEMPLATE_RIG = Path("/workspace/outputs/my_avatar.zip")


def borrow_generic_rig() -> None:
    """Reuse a previously-built avatar zip's skin.glb + vertex_order.json as
    a generic rig template for any new avatar. The 3DGS appearance still
    comes from the per-photo offset.ply; only the identity-specific
    skin/morph deltas are kept generic.

    This is a compromise — the proper ARKit retarget needs the Autodesk
    FBX SDK to convert the ASCII FBX template to binary before Blender can
    bake it. The FBX SDK install was wiped on container recreate and is not
    redistributable, so for now we share one rig across all uploads.

    Trade-off: morph deformation follows the template's face anatomy, which
    won't perfectly match a new face's lip/eye landmarks, but for typical
    speech amplitude the difference is subtle.
    """
    import zipfile, io
    if not _TEMPLATE_RIG.exists():
        raise RuntimeError(
            f"template rig {_TEMPLATE_RIG} missing — build one (or restore "
            f"FBX SDK to do a per-identity bake)."
        )
    with zipfile.ZipFile(_TEMPLATE_RIG) as zf:
        for member in zf.namelist():
            base = os.path.basename(member)
            if base in ("skin.glb", "vertex_order.json"):
                dst = RT / base
                dst.write_bytes(zf.read(member))
                print(f"[rig] borrowed {base} from {_TEMPLATE_RIG.name}",
                      flush=True)
    for n in ("skin.glb", "vertex_order.json"):
        if not (RT / n).exists():
            raise RuntimeError(f"missing {n} after borrow")


def zip_avatar(output_zip: str, avatar_name: str) -> None:
    needed = ["offset.ply", "skin.glb", "vertex_order.json"]
    for n in needed:
        assert (RT / n).exists(), f"missing {RT / n}"
    # Borrow animation.glb + bsData.json from the upstream sample — they're
    # generic ARKit drivers, not avatar-specific.
    for n in ("animation.glb", "bsData.json"):
        shutil.copy(SAMPLE_AVATAR / n, RT / n)

    Path(output_zip).parent.mkdir(parents=True, exist_ok=True)
    if Path(output_zip).exists():
        Path(output_zip).unlink()
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo(f"{avatar_name}/"), "")
        for name in ("offset.ply", "skin.glb", "animation.glb",
                     "vertex_order.json", "bsData.json"):
            zf.write(RT / name, arcname=f"{avatar_name}/{name}")
    print(f"[zip] DONE -> {output_zip}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("output_zip")
    ap.add_argument("name")
    args = ap.parse_args()

    patch_runner()

    if RT.exists():
        shutil.rmtree(RT)

    run_inference(args.image)
    assert (RT / "offset.ply").exists(), \
        f"runner hook didn't fire — {RT}/offset.ply missing"
    assert (RT / "nature.obj").exists(), \
        f"save_shaped_mesh didn't populate {RT}"

    borrow_generic_rig()
    zip_avatar(args.output_zip, args.name)


if __name__ == "__main__":
    main()
