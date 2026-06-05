"""Run LAM reconstruction for a single image and dump the canonical 3DGS
point cloud as offset.ply (the format the LAM_WebRender expects).

Bypasses the gradio app — no Blender needed; we skip the GLB step and just
hand off the .ply for a generic three.js / gsplat browser viewer.

Run inside the lam container, with cwd = /workspace/repos/LAM:
    python /workspace/scripts/dump_splat.py /workspace/inputs/avatar.png /workspace/outputs/avatar.ply
"""
import sys
import os

# torch.load monkey-patch (PyTorch 2.6+ default weights_only=True breaks
# the legacy MuseTalk/VGGHead/StyleMatte checkpoints).
import torch as _t
_ol = _t.load
_t.load = lambda *a, **k: _ol(*a, **{**k, "weights_only": False})

sys.path.insert(0, "/workspace/repos/LAM")
os.chdir("/workspace/repos/LAM")

from omegaconf import OmegaConf
from lam.runners.infer.lam import LAMInferrer
from lam.utils.video import images_to_video  # noqa: F401  (forces lazy imports)


def main():
    img = sys.argv[1]
    out = sys.argv[2]

    cfg_path = "configs/inference/lam-20k-8gpu.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg.model_name = "model_zoo/lam_models/releases/lam/lam-20k/step_045500/"
    cfg.image_input = img
    cfg.motion_seqs_dir = "assets/sample_motion/export/Look_In_My_Eyes/"
    cfg.export_video = False
    cfg.export_mesh = False
    cfg.save_ply = True
    cfg.save_img = False
    cfg.gaga_track_type = ""
    cfg.cross_id = False
    cfg.test_sample = False
    cfg.rank = 0
    cfg.nodes = 0

    with LAMInferrer(cfg) as runner:
        # The runner's infer() does full pipeline (tracking + recon +
        # render). We re-implement the head: call _just_ recon + dump ply.
        device = runner.device
        runner.flametracking.preprocess(img)
        runner.flametracking.optimize()
        export_dir = runner.flametracking.export()
        # Run model forward — this populates 'res' with cano_gs_lst
        res = runner._forward_on_export_dir(export_dir)
        gs = res["cano_gs_lst"][0]
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        gs.save_ply(out, rgb2sh=False, offset2xyz=True)
        print(f"[dump] saved {out}")


if __name__ == "__main__":
    main()
