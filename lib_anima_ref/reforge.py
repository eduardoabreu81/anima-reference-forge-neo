# Anima Reference — reForge (Panchovix) glue
# reForge runs Anima on ComfyUI's own code (comfy/ldm/cosmos/predict2.py, comfy/ldm/anima/model.py), the code both
# methods were first written for, so the core (adapter, forward, kv, guidance) is the same as on Forge Neo. What
# differs is how a generation reaches the model, all in memory (no reForge or comfy file is edited):
#   * the reference runs through a DIFFUSION_MODEL wrapper on a clone of the unet patcher (MiniTrainDIT.forward hands
#     its call to the wrappers in transformer_options), instead of replacing Anima.forward; reForge rebuilds
#     forge_objects from forge_objects_after_applying_lora at every batch, so nothing stays switched on;
#   * comfy's cosmos Attention.forward reads or adds the Role Ref KV cache when the block's options carry kv.State;
#   * reference guidance uses ComfyUI's pre-CFG / CFG function formats (args dicts) and comfy.samplers.calc_cond_batch.
# Imports of reForge and comfy stay inside functions, so the rest of lib_anima_ref is testable without reForge.

import torch

from lib_anima_ref import guidance, kv
from lib_anima_ref.adapter import Adapter
from lib_anima_ref.patches import OPTION_KEY, TAG, RefAdapterReference, RoleRefKVReference, preserve_memory, without_reference

WRAPPER_KEY = "anima_ref"
SCRIPT_TITLE = "Anima Reference"  # the title of the extension's script, as reForge lists it
REQUIRED = {
    "comfy.ldm.cosmos.predict2": ("MiniTrainDIT", "Attention"),
    "comfy.ldm.anima.model": ("Anima",),
    "comfy.samplers": ("calc_cond_batch",),
    "comfy.patcher_extension": ("WrappersMP",),
    "modules_forge.unet_patcher": ("UnetPatcher",),
}
UNET_METHODS = ("clone", "set_transformer_option", "set_model_sampler_cfg_function", "set_model_sampler_pre_cfg_function", "add_wrapper_with_key")
DIT_ATTRS = ("prepare_embedded_sequence", "unpatchify", "forward", "t_embedder", "t_embedding_norm", "final_layer", "pos_embedder")
ATTENTION_ATTRS = ("compute_qkv", "compute_attention", "forward")


def available() -> bool:
    """True on reForge: its comfy package and unet patcher import."""
    try:
        import comfy.ldm.cosmos.predict2  # noqa: F401
        import modules_forge.unet_patcher  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    import importlib

    problems: list[str] = []
    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")
    if problems:
        return problems

    from comfy.ldm.cosmos.predict2 import Attention, MiniTrainDIT
    from modules_forge.unet_patcher import UnetPatcher

    missing = [m for m in UNET_METHODS if not hasattr(UnetPatcher, m)]
    if missing:
        problems.append(f"UnetPatcher is missing {', '.join(missing)}")
    # attributes set in __init__ (t_embedder, final_layer, ...) are checked on the class's methods only
    missing = [a for a in ("prepare_embedded_sequence", "unpatchify", "forward") if not hasattr(MiniTrainDIT, a)]
    if missing:
        problems.append(f"comfy MiniTrainDIT is missing {', '.join(missing)}")
    missing = [a for a in ATTENTION_ATTRS if not hasattr(Attention, a)]
    if missing:
        problems.append(f"comfy cosmos Attention is missing {', '.join(missing)}")
    return problems


def report(problems: list[str]):
    print(f"{TAG} disabled, this reForge is missing what the extension needs (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


def mark_verified() -> None:
    """Puts the extension's script in reForge's list of verified third-party scripts, for every family: it acts on
    Anima only and does nothing on the others, so reForge's "not verified with third-party scripts" notice, written
    on every generation of a family reForge has not verified, need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply():
    """Role Ref KV: comfy's cosmos self-attention reads or adds the reference cache when the options carry one."""
    mark_verified()
    from comfy.ldm.cosmos.predict2 import Attention

    if getattr(Attention, "_anima_ref_original", None) is None:
        original = Attention.forward

        def forward(self, x, context=None, rope_emb=None, transformer_options={}):
            state = (transformer_options or {}).get(kv.OPTION_KEY)
            if state is None or context is not None:
                return original(self, x, context, rope_emb=rope_emb, transformer_options=transformer_options)
            return kv.self_attention(self, x, rope_emb, transformer_options, state)

        Attention._anima_ref_original = original
        Attention.forward = forward


def diffusion_model(sd_model):
    return sd_model.forge_objects.unet.model.diffusion_model


def is_anima(sd_model) -> bool:
    """reForge's family name (the ComfyUI model config's class), checked against the loaded DiT's class."""
    family = getattr(getattr(sd_model, "family", None), "name", None)
    if family is not None and family != "Anima":
        return False
    try:
        from comfy.ldm.anima.model import Anima

        return isinstance(diffusion_model(sd_model), Anima)
    except Exception:
        return False


# Forge Neo's Anima block mappings (backend/nn/anima.py, BLOCK_MAPPINGS): for a model deeper than the adapter's, the
# trained block each of its blocks reads. reForge has none, so the extension carries the same table, and an adapter
# trained on Anima base (28 blocks) runs on the 2.9B models as it does on Forge Neo.
BLOCK_MAPPINGS = {
    (28, 40): [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 16, 17, 18, 18, 19, 20, 20, 21, 22, 22, 23, 24, 24, 25, 26, 27],
    (28, 52): [0, 1, 1, 1, 2, 3, 3, 3, 4, 5, 5, 5, 6, 7, 7, 7, 8, 9, 9, 9, 10, 11, 11, 11, 12, 13, 14, 14, 14, 15, 16, 16, 16, 17, 18, 18, 18, 19, 20, 20, 20, 21, 22, 22, 22, 23, 24, 24, 24, 25, 26, 27],
    (40, 52): [0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 22, 23, 23, 24, 25, 26, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 35, 35, 36, 37, 38, 39],
}


def prepare(sd_model, adapter: Adapter) -> str | None:
    """Hooks the adapter into the loaded Anima; returns why it cannot run there, or None."""
    dm = diffusion_model(sd_model)
    blocks = len(getattr(dm, "blocks", ()))
    try:
        adapter.install(dm, BLOCK_MAPPINGS)
    except ValueError as e:
        return str(e)
    if adapter.blocks and blocks != adapter.blocks and blocks not in adapter.announced:
        adapter.announced.add(blocks)
        print(f"{TAG} {adapter.name} was trained for {adapter.blocks} blocks; spreading it over this model's {blocks} blocks, with Forge Neo's block mapping")
    return None


@torch.inference_mode()
def encode(sd_model, pixels: torch.Tensor) -> torch.Tensor:
    """(1, H, W, 3) in [0, 1] -> Anima latent in the model's space (comfy VAE.encode + the model's process_in)."""
    latent = sd_model.forge_objects.vae.encode(pixels)
    return sd_model.forge_objects.unet.model.process_latent_in(latent).cpu()


def _wrapper(executor, x, timesteps, context, *args, **kwargs):
    """MiniTrainDIT.forward's DIFFUSION_MODEL wrapper: hands the call to the generation's reference when the
    transformer_options carry one (the branch without the reference, for reference guidance, drops it)."""
    transformer_options = kwargs.get("transformer_options") or {}
    reference = transformer_options.get(OPTION_KEY)
    if reference is None:
        return executor(x, timesteps, context, *args, **kwargs)
    return reference.run(executor.class_obj, x, timesteps, context, transformer_options)


def _with_reference(unet, reference):
    from comfy.patcher_extension import WrappersMP

    unet = unet.clone()
    unet.set_transformer_option(OPTION_KEY, reference)
    unet.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, _wrapper)
    # the reference forward changes the call path (adapter hooks, Role Ref KV attention): no torch.compile meanwhile
    unet.set_transformer_option("eager_reason", "Anima Reference")
    preserve_memory(unet, reference.adapter)
    return unet


def patch_unet_kv(unet, reference: RoleRefKVReference):
    """A clone of the unet patcher that samples with the Role Ref KV reference (plain CFG)."""
    return _with_reference(unet, reference)


def patch_unet(unet, reference: RefAdapterReference, ref_guidance: float, correction: str, rescale_phi: float):
    """A clone of the unet patcher that samples with the Ref Adapter reference and the reference guidance."""
    from comfy.samplers import calc_cond_batch

    unet = _with_reference(unet, reference)
    captured = {}

    def pre_cfg(args):
        conds = args["conds"]
        captured["uncond"] = conds[1] if len(conds) > 1 else None
        return args["conds_out"]

    def cfg(args):
        x, pos, neg = args["input"], args["cond_denoised"], args["uncond_denoised"]
        base = None
        if guidance.needs_base(ref_guidance) and captured.get("uncond") is not None:
            base = calc_cond_batch(args["model"], [captured["uncond"]], x, args["timestep"], without_reference(args["model_options"]))[0]
        return x - guidance.combine(pos, neg, base, args["cond_scale"], ref_guidance, correction, rescale_phi)

    # with ref guidance the negative branch is needed even at CFG 1
    unet.set_model_sampler_pre_cfg_function(pre_cfg, disable_cfg1_optimization=guidance.needs_base(ref_guidance))
    unet.set_model_sampler_cfg_function(cfg, disable_cfg1_optimization=guidance.needs_base(ref_guidance))
    return unet
