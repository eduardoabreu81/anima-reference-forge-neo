"""reForge CPU check of anima-reference's reForge glue on a tiny Anima built with reForge's own ComfyUI code.
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\Scripts\python.exe <extension>\tests\reforge_cpu_check.py <extension folder>
It builds a tiny model with reForge's own ComfyUI code and samples it on the CPU; no checkpoint or GPU needed."""
import os
import sys

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.path[:0] = [REFORGE, EXT]

import torch

torch.manual_seed(0)

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True  # as reForge's --always-cpu does through its bootstrap
import comfy.model_management  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.supported_models  # noqa: E402

try:
    from modules_forge.unet_patcher import UnetPatcher
    PATCHER = "modules_forge.unet_patcher.UnetPatcher"
except Exception as e:  # outside the WebUI the A1111 modules may not import
    from comfy.model_patcher import ModelPatcher

    class UnetPatcher(ModelPatcher):
        def set_transformer_option(self, k, v):
            self.model_options.setdefault("transformer_options", {})[k] = v

    PATCHER = f"ModelPatcher stand-in ({type(e).__name__}: {e})"

from lib_anima_ref import adapter as adapter_mod, kv, patches, reforge  # noqa: E402

cfg = dict(image_model="anima", max_img_h=240, max_img_w=240, max_frames=128, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
           model_channels=128, concat_padding_mask=True, crossattn_emb_channels=1024, pos_emb_cls="rope3d", pos_emb_learnable=True,
           pos_emb_interpolation="crop", min_fps=1, max_fps=30, use_adaln_lora=True, adaln_lora_dim=32, num_blocks=2, num_heads=4,
           extra_per_block_abs_pos_emb=False, rope_h_extrapolation_ratio=4.0, rope_w_extrapolation_ratio=4.0, rope_t_extrapolation_ratio=1.0,
           extra_h_extrapolation_ratio=1.0, extra_w_extrapolation_ratio=1.0, extra_t_extrapolation_ratio=1.0, rope_enable_fps_modulation=False)
mc = comfy.supported_models.Anima(cfg)
mc.set_inference_dtype(torch.float32, None)
model = mc.get_model({}, device=torch.device("cpu"))
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for name, p in model.diffusion_model.named_parameters():
        p.copy_(torch.randn(p.shape, generator=g) * (0.02 if p.ndim > 1 else 0.1) + (1.0 if "norm" in name and p.ndim == 1 else 0.0))
cpu = torch.device("cpu")
unet = UnetPatcher(model, load_device=cpu, offload_device=cpu)
dm = model.diffusion_model
print("patcher:", PATCHER, "| DiT:", type(dm).__module__ + "." + type(dm).__name__, "| blocks:", len(dm.blocks))

ctx = torch.randn(1, 16, 1024, generator=g)
positive = [[ctx, {}]]
negative = [[torch.randn(1, 16, 1024, generator=g), {}]]
latent = torch.zeros(1, 16, 1, 8, 8)
noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(7))


def sample(patcher, cfg_scale=4.0):
    return comfy.sample.sample(patcher, noise, 3, cfg_scale, "euler", "simple", positive, negative, latent, denoise=1.0, seed=7, disable_pbar=True)


def make_adapter(kind):
    t, gen = {}, torch.Generator().manual_seed(3)
    for b in range(2):
        for proj in ("q_proj", "k_proj", "v_proj"):
            base = f"diffusion_model.blocks.{b}.self_attn.{proj}"
            t[base + ".lora_down.weight"] = torch.randn(4, 128, generator=gen) * 0.5
            t[base + ".lora_up.weight"] = torch.randn(128, 4, generator=gen) * 0.5
    return adapter_mod.Adapter(t, name=kind, compute_dtype=torch.float32 if kind == "kv" else None)


ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


assert not reforge.check(), reforge.check()
check("reforge.available()", reforge.available())
reforge.apply()

base = sample(unet)
check("baseline finite", torch.isfinite(base).all())

# 1) wrapper on, no reference -> identical
clone = unet.clone()
from comfy.patcher_extension import WrappersMP  # noqa: E402

clone.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, reforge.WRAPPER_KEY, reforge._wrapper)
check("passthrough wrapper is identical", torch.equal(sample(clone), base), f"max diff {(sample(clone) - base).abs().max():.2e}")

# 2) Ref Adapter with reference guidance + APG
calls = {"ref": 0, "base": 0}
orig_run, orig_calc = patches.RefAdapterReference.run, comfy.samplers.calc_cond_batch


def counting_run(self, *a, **k):
    calls["ref"] += 1
    return orig_run(self, *a, **k)


def counting_calc(model_, conds, *a, **k):
    if len(conds) == 1:
        calls["base"] += 1
    return orig_calc(model_, conds, *a, **k)


patches.RefAdapterReference.run = counting_run
comfy.samplers.calc_cond_batch = counting_calc
ref_latent = torch.randn(1, 16, 1, 8, 8, generator=g)
ad = make_adapter("ref")
check("prepare() ok", reforge.prepare(type("SD", (), {"forge_objects": type("FO", (), {"unet": unet})()})(), ad) is None)
ref_unet = reforge.patch_unet(unet, patches.RefAdapterReference([ref_latent], ad, 1.0, 1.0), 4.5, "apg", 0.5)
out = sample(ref_unet)
check("Ref Adapter finite", torch.isfinite(out).all())
check("Ref Adapter changes the result", not torch.allclose(out, base), f"mean |diff| {(out - base).abs().mean():.3e}")
check("reference forward ran", calls["ref"] > 0, f"{calls['ref']} calls")
check("branch without the reference ran (reference guidance)", calls["base"] > 0, f"{calls['base']} calls")
check("eager_reason set for torch.compile", ref_unet.model_options["transformer_options"].get("eager_reason") == "Anima Reference")

calls.update(ref=0, base=0)
out1 = sample(reforge.patch_unet(unet, patches.RefAdapterReference([ref_latent], ad, 1.0, 1.0), 1.0, "none", 0.5))
check("Ref Adapter at guidance 1 skips the base branch", calls["base"] == 0 and torch.isfinite(out1).all(), f"base calls {calls['base']}")
patches.RefAdapterReference.run, comfy.samplers.calc_cond_batch = orig_run, orig_calc

# hires size: a latent of another size is picked by exact size
big = torch.randn(1, 16, 1, 16, 16, generator=g)
x_big = torch.zeros(1, 16, 1, 16, 16)
from lib_anima_ref.forward import pick_ref  # noqa: E402

check("pick_ref takes the exact-size latent (hires)", pick_ref([ref_latent, big], (16, 16)) is big)

# 3) Role Ref KV
kad = make_adapter("kv")
kv_unet = reforge.patch_unet_kv(unet, patches.RoleRefKVReference(ref_latent, kad, 1.0))
outk = sample(kv_unet)
check("Role Ref KV finite", torch.isfinite(outk).all())
check("Role Ref KV changes the result", not torch.allclose(outk, base), f"mean |diff| {(outk - base).abs().mean():.3e}")

# 4) nothing stays switched on
check("original unet unchanged afterwards", torch.equal(sample(unet), base))
check("no adapter left active", adapter_mod._active["adapter"] is None)
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
