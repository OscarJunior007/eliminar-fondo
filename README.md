# eliminar-fondo

[Español](README.es.md) | **English**

Local photo tool with two jobs:

1. **Background removal** for people photos (school portraits, graduations, groups).
2. **Old photo restoration**: scratches, stains, torn edges, optional colorization.

Everything runs on your own machine. No photo is ever sent to an external service.
It ships with a Tkinter desktop app (UI in Spanish) and two command-line scripts.

## Privacy

This tool was built for photos laboratories. That is why:

- Processing is 100% local.
- No face restoration models (GFPGAN, CodeFormer...) are used, because they change identity.
- Originals are never modified; results are written as new PNG files.
- This repository contains no images at all.

## Requirements

- Python 3.12
- PyTorch with GPU support (tested with ROCm on an AMD RX 9060 XT 16 GB). CPU works but is much slower.
- Windows (the GUI and exe build are tested there).

```bash
# 1. Install torch for your hardware (see pytorch.org), then:
pip install -r requirements.txt
```

## Models

Models are not included. Download them into a `models/` folder next to the scripts:

| File | Source |
|------|--------|
| `RealESRGAN_x4plus.pth`, `realesr-general-x4v3.pth`, `realesr-general-wdn-x4v3.pth` | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases) |
| `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo – YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| `scratch_detection.safetensors` | [Bringing Old Photos Back to Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) (converted to safetensors) |
| `big-lama.safetensors` | [LaMa](https://github.com/advimman/lama) (converted to safetensors) |
| `ddcolor_modelscope.pth` | [DDColor](https://github.com/piddnad/DDColor) |

BiRefNet_HR (`ZhengPeng7/BiRefNet_HR`) and ViTMatte (`hustvl/vitmatte-base-composition-1k`)
are loaded from the Hugging Face Hub on first run.

> Never load checkpoints with `torch.load(weights_only=False)`. Convert them to safetensors.

## Usage

```bash
# Background removal (single image or folder)
python remove_bg.py <image|folder> [output]

# Restoration (add --color for DDColor colorization; colors are guesses)
python restore.py <image|folder> [output] [--color]

# Desktop app
python gui.py
```

Output: RGBA PNG files in `resultados/` (or the folder you pass).

## How it works

**Background removal** (`remove_bg.py`)
auto-orient with YuNet → Real-ESRGAN upscale for small images → BiRefNet_HR coarse mask
→ head-zoom refinement → trimap → tiled ViTMatte → island cleanup → pymatting foreground
estimation → transparent PNG.

**Restoration** (`restore.py`)
detect scanner bed / backdrop and crop → sepia/B&W stain fix → damage mask (scratch U-Net,
stains, specks, faces excluded) → careful per-face inpainting with thin masks → LaMa inpaint
→ auto-levels → optional DDColor → optional super-resolution.

## Using an NVIDIA GPU

The code was developed on AMD (ROCm). ROCm torch exposes the GPU through `torch.cuda`, so most of
the code already works on NVIDIA. Copy this prompt into an AI coding assistant to finish the port:

```text
This repo is a local photo tool (remove_bg.py, restore.py, gui.py, scratch_unet.py) built for an
AMD GPU with ROCm PyTorch. Adapt it to run on an NVIDIA GPU with CUDA PyTorch.

1. Find every AMD/ROCm-specific piece: MIOPEN_* environment variables (e.g. MIOPEN_FIND_MODE),
   ROCm checks, comments or workarounds that only apply to MIOpen/HIP. Remove them or guard them
   so they only run when torch.version.hip is set.
2. Keep device selection on torch.cuda and keep fp16 on GPU / fp32 on CPU.
3. Where safe, enable NVIDIA speedups: torch.backends.cudnn.benchmark = True for fixed-size tiles,
   and TF32 (torch.backends.cuda.matmul.allow_tf32 = True). Do not change model outputs.
4. Update requirements/README with the CUDA install command for torch
   (pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124).
5. Do not change the algorithms, thresholds, or output format. Do not add face restoration models.
   Keep loading checkpoints without torch.load(weights_only=False). Keep everything local.
6. Show me a diff of every change and explain why each one is needed before applying it.
```

## Build the exe

```bash
.venv\Scripts\pyinstaller --onefile --windowed --icon <absolute path>\icono.ico --collect-all tkinterdnd2 --name EliminarFondo gui.py
```

The exe must live in the same folder as the scripts and `.venv`.

## Credits

`scratch_unet.py` is vendored from Microsoft's
[Bringing Old Photos Back to Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) (MIT).
Each model keeps its own license.
