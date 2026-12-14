<p align="center">
  <img src=".github/banner.jpg" alt="Anima Reference for Forge Neo banner"/>
</p>

# 🧬 Anima Reference for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.3.0-brightgreen)](https://github.com/eduardoabreu81/anima-reference-forge-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Give **[Anima](https://huggingface.co/circlestone-labs/Anima)** one picture of a character and a prompt that only describes the scene: **who** is drawn - hair, eyes, outfit, accessories - comes from the picture, while **pose, place and framing** follow the prompt. No character name, artist tag or appearance tags needed, so it works for your original characters too.

Two community methods, each with its authors' own weights and math, switched on by their LoRA tag in the prompt: ElectronGirl's **[Ref Adapter](https://github.com/ElectronGirl/ComfyUI-Anima-Ref-Adapter)** and AnticPan's **[Role Ref KV](https://huggingface.co/AnticPan/Anima-Role-Ref-KV)**.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch). On an older version it stays disabled and tells you so in the console - Forge Neo itself keeps working as usual.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Examples](#%EF%B8%8F-examples)
- [Features](#-features)
- [reForge](#-reforge)
- [Installation](#-installation)
- [How to Use](#%EF%B8%8F-how-to-use)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Limitations](#%EF%B8%8F-limitations)
- [API](#-api)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.3.0 - Runs On reForge

- **Runs on reForge** - the same install now also works on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Panchovix, Gradio 6), which loads Anima on ComfyUI's code; the extension adds only what reForge lacks and changes no reForge file
- **Both methods there** - Ref Adapter and Role Ref KV, switched on by their LoRA tag with the same settings; at CFG 1 the reference guidance runs as 1, as on Forge Neo
- **Reference picture on reForge** - in the extension's own Anima Reference accordion (reForge has no ImageStitch); hires fix gets an exact-size reference too
- **Forge Neo unchanged** - the same pictures as v0.2.0, pixel for pixel

Full version history: [Changelog](https://github.com/eduardoabreu81/anima-reference-forge-neo/wiki/Changelog) on the wiki.

---

## 🖼️ Examples

Each row is one scene, with the same seed in every column. **Ref Adapter** and **Role Ref KV** got only the scene, as did **No reference**; **With appearance tags** is what Anima draws when the prompt also describes the character with tags - the usual way without this extension.

<p align="center"><img src=".github/images/grid-girl.jpg" alt="An original girl with short silver hair, a red hooded raincoat and a yellow scarf, drawn in four scenes by both methods, without a reference and with appearance tags" width="100%"></p>

<p align="center"><img src=".github/images/grid-boy.jpg" alt="An original young man with spiky orange hair, round glasses and a beige trench coat, drawn in four scenes by both methods, without a reference and with appearance tags" width="100%"></p>

In these runs both methods kept the face, hair, eyes and colors in every scene. **Ref Adapter** held on to the whole outfit - the hood stays up and the raincoat stays on even at the beach - while **Role Ref KV** let the scene change the clothes more. Small accessories such as the glasses come and go with both.

Every picture: an Anima turbo checkpoint (`anima_aesthetic_turbo_v11`), Euler, Simple, 8 steps, CFG 1, 768x1024, adapter strength 1, prompt `masterpiece, best quality, score_7, newest, highres, absurdres, safe, <gender>, solo, <scene>`. Seeds were not cherry-picked. Both references are original characters made with the same checkpoint.

---

## 🎯 Features

### 🧬 Ref Adapter

- By **[ElectronGirl](https://github.com/ElectronGirl/ComfyUI-Anima-Ref-Adapter)** - see the authors' **[technical report](https://github.com/ElectronGirl/ComfyUI-Anima-Ref-Adapter/blob/main/docs/report.md)** for the method, data and failure modes
- The reference is fitted into the picture's size and becomes a **second picture next to the one being drawn**, clean at every step, placed one picture height away so the model reads it without copying its pose
- A small LoRA (92 MB), on only while the reference is there, teaches the model to read it
- **Reference guidance** (in Settings) on top of your CFG Scale: higher values bring more of the character's details and style, with **APG** or **CFG rescale** to keep colors in check

### 🔑 Role Ref KV

- By **[AnticPan](https://huggingface.co/AnticPan/Anima-Role-Ref-KV)**
- The reference goes through the model **once per generation**, at its own size; every step of the picture then looks at what the model saw there
- Your usual CFG: the prompt pass sees the reference, the negative pass does not
- A larger LoRA (529 MB), run in FP32 as in the authors' code

### ⚡ Turbo Checkpoints and Anima 2.9B

- Both methods work with Anima turbo checkpoints at their usual **8 steps and CFG 1**
- Both work with the deeper **Anima 2.9B** models too, turbo included: the methods were trained on the 28 blocks of Anima base v1.0, and on a model with more blocks each extra block borrows the weights of a trained one, the same way Forge Neo loads ordinary Anima LoRAs on those models. The console says so when it happens
- **Hires. fix** works with both: the second pass reads the reference again at its own size

### 🎛️ Familiar Forge Controls

- No panel and no separate tab: the method's **LoRA tag** in the prompt switches it on, like any LoRA - from the LoRA tab or typed
- The reference picture goes in **ImageStitch Integrated**, Forge Neo's own place for reference pictures
- Your checkpoint, other LoRAs, sampler, CFG and Hires. fix as usual; post-CFG extensions still run after it
- Knows each method's file by its own metadata, wherever it is in your LoRA folders
- The tag and the settings go into the infotext and come back with **PNG Info → Send to txt2img**

### 🛡️ Safe by Design

- Changes no Forge Neo file - remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- The methods' tags never load as ordinary LoRAs: their weights run only inside the reference passes, and never in other generations
- Other models are not affected

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which loads Anima itself on ComfyUI's code. There the extension adds only what reForge lacks, without changing any reForge file:

- **Both methods** - Ref Adapter and Role Ref KV, switched on by their LoRA tag as on Forge Neo, with the same settings and reference guidance
- **The picture** goes in the extension's own **Anima Reference** accordion (reForge has no ImageStitch, and its Reference images field does not show for Anima)
- **Hires fix** gets an exact-size reference too
- **Anima 2.9B** - the adapters, trained on 28 blocks, are spread over the deeper models with Forge Neo's block mapping, which the extension brings along (reForge has none)

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/anima-reference-forge-neo`
4. Click **Install** and restart the WebUI
5. Download the weights of the method you want into `models/Lora` (any subfolder works):

| Method | File | Size |
| :--- | :--- | :--- |
| Ref Adapter | [`anima_ref_adapter_pilot_r32.safetensors`](https://huggingface.co/ElectronGirl/anima-ref-adapter/blob/main/anima_ref_adapter_pilot_r32.safetensors) | 92 MB |
| Role Ref KV | [`comfy/anima-role-ref-kv-v1.0.safetensors`](https://huggingface.co/AnticPan/Anima-Role-Ref-KV/blob/main/comfy/anima-role-ref-kv-v1.0.safetensors) - the file in the `comfy` folder | 529 MB |

6. You also need an Anima checkpoint, the Qwen3-0.6B text encoder and the Qwen-Image VAE from [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima), set up as for any Anima generation

> [!Note]
> The extension takes these two files out of Forge Neo's own LoRA loading and runs them itself. Without the extension, their tags would load as ordinary LoRAs and do nothing useful.

---

## 🖱️ How to Use

1. Pick an Anima checkpoint
2. Open **ImageStitch Integrated**, tick it and add the reference picture to its gallery (**Image to Upload** → **Append Pasted Image**)
3. Write the scene and add the method's LoRA, from the LoRA tab or typed - for example `masterpiece, best quality, score_7, newest, highres, absurdres, safe, 1girl, solo, upper body, sitting, eating, cake, cafe, indoors <lora:anima_ref_adapter_pilot_r32:1>`
4. Generate

| Tag | Method |
| :--- | :--- |
| `<lora:anima_ref_adapter_pilot_r32:1>` | Ref Adapter |
| `<lora:anima-role-ref-kv-v1.0:1>` | Role Ref KV |

The tag's weight is the method's strength; 1 is what it was trained at. Other LoRAs in the prompt work as usual.

**Settings → Stable Diffusion → Anima Reference** (Ref Adapter only):

| Setting | What it does |
| :--- | :--- |
| **Reference guidance** | 1 = the reference in both CFG passes (faster); higher = more of the character's details and style, and more saturation. Needs CFG above 1 |
| **Correction** | `apg` keeps colors under control at high reference guidance; `rescale` (with **Rescale phi**) is the alternative |
| **Reference RoPE offset** | where the reference sits next to the picture; keep 1.0, the training value |
| **Letterbox fill** | the grey around the reference when its shape differs from the picture; 255 (white) as in training |

---

## ⚙️ Recommended Settings

The authors' settings, on Anima base v1.0:

| Method | Sampler | Schedule type | Steps | CFG | Size | Other |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Ref Adapter | Euler | Simple | 28-30 | 4.5 | 896x1152 | Reference guidance 4.5-6, Correction apg |
| Role Ref KV | Euler | Simple | 28 | 4 | about 1 MP: 832x1216, 1024x1024, 1216x832 | BF16 |

With a turbo checkpoint, keep its own steps and CFG (8 and 1 in the examples above).

---

## 💡 Tips

- Leave **Settings → [Anima] Enable Reference** off: it is for the Edit LoRA, and with it on ImageStitch also gives the picture to Forge Neo's own reference
- ImageStitch can hold several pictures; the extension uses the first one
- One reference tag per prompt: with two, the first one is used
- Use a clear picture of one character, unobstructed - a full-body picture on a plain background works best
- Describe only the scene: the pose, the place, the framing, the expression. Appearance tags fight the reference
- In img2img, the picture you start from competes with the reference: around 0.8 Denoising strength the face, hair and eyes follow the reference while the outfit and framing still come mostly from the picture. To put the whole character in a scene, use txt2img
- With Ref Adapter on Anima base v1.0, reference guidance 4.5 brings the most of the outfit; at 1 the character is already there, with fewer details
- At CFG 1, Forge Neo skips the negative prompt, and Ref Adapter's reference guidance is built from it: the extension runs it as 1, says so in the console and writes `Anima Ref guidance: 1.0` in the infotext. For more of the reference on a turbo checkpoint, raise CFG a little (1.5 worked) and reference guidance with it
- Role Ref KV's weights take 529 MB of video memory on top of the model while it runs

---

## ⚠️ Limitations

From the authors:

- **Ref Adapter** (pilot release: 300 training characters): identity transfers much better than style; small patterns, scars, earrings and unusual skin tones are often lost; large garments can drift in color; the reference character occasionally reappears as an object in the scene
- **Role Ref KV**: details may drift with difficult references or strong prompt changes; other base models, quantized weights and additional LoRAs were not validated; NSFW content was filtered out of its training data
- Both were trained on Anima base v1.0 and inherit its biases; on Anima 2.9B the weights are spread over the extra blocks, which their authors did not train or test

In Forge Neo:

- Forge's own **[Anima] Enable Reference** setting (for the Edit LoRA) should stay off while a reference tag is in the prompt
- Batches use the same reference for every picture
- Role Ref KV was released for BF16 or FP32; where Anima runs in FP16 small differences from the authors' pictures are expected

---

## 🧭 API

```python
{
    "prompt": "... <lora:anima_ref_adapter_pilot_r32:1>",
    "alwayson_scripts": {
        "imagestitch integrated": {"args": [True, ["<reference picture as base64>"], 1024]}
    },
    "override_settings": {"anima_ref_guidance": 4.5, "anima_ref_correction": "apg"}
}
```

The method's tag goes in the prompt and the picture in ImageStitch Integrated (enable, gallery, maximum side length). The settings are ordinary options: `anima_ref_guidance`, `anima_ref_correction`, `anima_ref_rescale_phi`, `anima_ref_offset`, `anima_ref_fill`.

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[Anima](https://huggingface.co/circlestone-labs/Anima)** by CircleStone Labs
- **[ElectronGirl](https://github.com/ElectronGirl)** - the Anima Reference Adapter, its weights, report and [ComfyUI nodes](https://github.com/ElectronGirl/ComfyUI-Anima-Ref-Adapter)
- **[AnticPan](https://huggingface.co/AnticPan)** - [Anima Role Ref KV](https://huggingface.co/AnticPan/Anima-Role-Ref-KV), its weights and reference code

The weights of both methods are derivatives of the CircleStone Model, released by their authors under the CircleStone Non-Commercial License ([Ref Adapter](https://huggingface.co/ElectronGirl/anima-ref-adapter/blob/main/LICENSE.md), [Role Ref KV](https://huggingface.co/AnticPan/Anima-Role-Ref-KV/blob/main/LICENSE-MODEL.txt)); this extension does not include them. Not affiliated with or endorsed by CircleStone Labs or the methods' authors.

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE). The code ported from the methods keeps its Apache-2.0 notices - see [NOTICE](NOTICE) and [LICENSE-APACHE](LICENSE-APACHE).

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/anima-reference-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/anima-reference-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
