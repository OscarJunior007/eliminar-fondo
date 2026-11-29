"""Old-photo restoration (runs locally on the GPU).

Pipeline:
  1. Stains: on monochrome/sepia photos the image is rebuilt from the red channel, where
     yellow/brown water stains are almost invisible; remaining stain outlines are masked.
  2. Damage mask: scratches/cracks (Microsoft "Bringing Old Photos Back to Life" U-Net at two
     scales), torn-off parts (scanner background showing through, dark or white), and dust
     specks. The image is cropped to the photo and missing parts are filled in.
  3. LaMa fills the masked areas from their surroundings. Faces are repaired separately,
     enlarged and with a thin mask, so eyes and features are kept (they are NOT regenerated).
  4. Optional x4 upscale (Real-ESRGAN x4plus blended with bicubic, shared with remove_bg.py).
  5. Optional colorization (DDColor) of black-and-white photos. Colors are a plausible guess.

Usage:
    python restore.py <image_or_dir> [output_dir] [--color]

Output: "<output_dir>/<name>_restaurada.png".
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
import pillow_avif  # noqa: F401  (registers the AVIF decoder in Pillow)
import spandrel
import spandrel_extra_arches
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file

import scratch_unet

MODELS_DIR = Path(__file__).parent / "models"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
SUFFIX = "_restaurada"

WORK_MAX_SIDE = 2048     # detection + inpainting run at most at this size; full-res is kept elsewhere
SCRATCH_SCALES = (256, 512)  # short side used for the scratch U-Net (it was trained at 256)
SCRATCH_THRESHOLD = 0.4
MONO_MAX_CHROMA = 10.0   # median chroma spread (Lab) below this -> black-and-white/sepia photo
STAIN_LO, STAIN_HI = 6.0, 16.0  # chroma deviation that starts/finishes counting as stain
BG_MIN_AREA = 0.005      # background region touching the border must cover at least this fraction
BG_WHITE_L = 228         # scanner bed: Lab L above this ...
BG_WHITE_CHROMA = 7.0    # ... and nearly neutral (prints are cream/sepia, scanner bed is not)
BG_DARK_L = 60.0         # dark backdrop: a corner this much darker (Lab L) than the photo's median
BG_FLAT_STD = 6.0        # background is flat: std of Lab L inside the region below this
FACE_WORK = 384          # faces are repaired at (at least) this size in pixels
TEAR_RIM = 0.025         # torn edges show white paper fibers: grow the background by this fraction
                         # of the short side so they are filled too (otherwise LaMa copies the white)
SPECK_DIFF = 28          # dust speck: differs this much from its 5x5 median ...
SPECK_MAX_AREA = 40      # ... and is at most this many pixels (at work size)
SPECK_FLAT_STD = 10.0    # ... and sits in a smooth area (local std of the median image below this)
FACE_MIN_SCORE = 0.6     # faces are protected: only scratches are repaired inside them
FACE_GROW = 1.3          # face box enlargement for the protected zone
MASK_GROW = 5            # px (at work size) added around every damaged area
COLOR_SIZE = 512         # DDColor input size (training resolution)
SR_MIN_SIDE = 1500       # upscale only when the short side is below this


def load_models(device: torch.device, sr_model=None) -> dict:
    """Load restoration models. `sr_model` can be the Real-ESRGAN already loaded by remove_bg."""
    spandrel_extra_arches.install()
    net = scratch_unet.UNet(in_channels=1, out_channels=1, depth=4, conv_num=2, wf=6, padding=True,
                            batch_norm=True, up_mode="upsample", with_tanh=False, sync_bn=False,
                            antialiasing=True)
    net.load_state_dict(load_file(str(MODELS_DIR / "scratch_detection.safetensors")))
    lama = spandrel.ModelLoader().load_from_file(str(MODELS_DIR / "big-lama.safetensors"))
    color = spandrel.ModelLoader().load_from_file(str(MODELS_DIR / "ddcolor_modelscope.pth"))
    if sr_model is None:
        import remove_bg
        sr_model = remove_bg.load_sr_model(device)
    detector = cv2.FaceDetectorYN.create(str(MODELS_DIR / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.5)
    return {"device": device, "scratch": net.to(device).eval(), "lama": lama.to(device).eval(),
            "color": color.to(device).eval(), "sr": sr_model, "faces": detector}


# ---------- masks ----------
def chroma_deviation(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    return np.hypot(a - np.median(a), b - np.median(b))


def is_monochrome(rgb: np.ndarray, valid: np.ndarray | None = None) -> bool:
    """Black-and-white or sepia: colors vary little around one tone. `valid` limits the test
    to the print (scanner background excluded)."""
    sel = valid if valid is not None and valid.any() else np.ones(rgb.shape[:2], bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab[..., 1][sel] - 128, lab[..., 2][sel] - 128
    dev = np.hypot(a - np.median(a), b - np.median(b))
    return float(np.median(dev)) < MONO_MAX_CHROMA and float(np.median(np.hypot(a, b))) < 25


def scratch_mask(net, rgb: np.ndarray, device, scales=SCRATCH_SCALES) -> np.ndarray:
    h, w = rgb.shape[:2]
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    x = torch.from_numpy((g - 0.5) / 0.5)[None, None].to(device)
    mask = np.zeros((h, w), bool)
    for short in scales:
        k = short / min(h, w)
        sh, sw = max(16, int(round(h * k / 16) * 16)), max(16, int(round(w * k / 16) * 16))
        with torch.no_grad():
            p = torch.sigmoid(net(F.interpolate(x, (sh, sw), mode="bilinear")))
        mask |= F.interpolate(p, (h, w), mode="bilinear")[0, 0].cpu().numpy() >= SCRATCH_THRESHOLD
    return mask


def background_mask(rgb: np.ndarray) -> np.ndarray:
    """What is NOT the print: scanner bed (white, neutral) or a dark backdrop, visible around the
    photo and through torn-off parts. A region counts only if it touches the border and is flat
    (no texture): skies, walls and clothes in the photo have grain, a scanner bed does not."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, chroma = lab[..., 0], np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)  # OpenCV L is 0..255
    white = (L > BG_WHITE_L) & (chroma < BG_WHITE_CHROMA)
    # dark backdrop: grown from dark corners only (dark clothes/hair also touch borders)
    dark = np.zeros((h, w), bool)
    paper = float(np.median(L))
    for cx, cy in ((w - 3, 2), (2, 2), (w - 3, h - 3), (2, h - 3)):
        if paper - L[cy, cx] > BG_DARK_L:
            dark |= np.abs(L - L[cy, cx]) < 25
    mask = np.zeros((h, w), bool)
    for cand, need_flat in ((white, True), (dark, False)):
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
            if not touches or area < BG_MIN_AREA * h * w:
                continue
            region = lbl == i
            if not need_flat or float(L[region].std()) < BG_FLAT_STD:
                mask |= region
    return mask


def photo_box(bg: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of the print, i.e. everything that is not background."""
    ys, xs = np.nonzero(~bg)
    if len(xs) == 0:
        return 0, 0, bg.shape[1], bg.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def speck_mask(gray: np.ndarray) -> np.ndarray:
    """Dust: small isolated dots on smooth areas (sky, sand, walls). Smoothness matters because eyes,
    teeth and other fine details are also small high-contrast dots."""
    med = cv2.medianBlur(gray, 5)
    mf = med.astype(np.float32)
    std = np.sqrt(np.maximum(cv2.blur(mf * mf, (15, 15)) - cv2.blur(mf, (15, 15)) ** 2, 0))
    diff = (np.abs(gray.astype(np.int16) - med.astype(np.int16)) > SPECK_DIFF) & (std < SPECK_FLAT_STD)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(diff.astype(np.uint8), connectivity=8)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] <= SPECK_MAX_AREA
    return small[lbl]


def face_boxes(detector, rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Enlarged face boxes (x0, y0, x1, y1)."""
    h, w = rgb.shape[:2]
    boxes = []
    if detector is None:
        return boxes
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr)
    for f in faces if faces is not None else []:
        if f[-1] < FACE_MIN_SCORE:
            continue
        x, y, fw, fh = f[:4]
        cx, cy, s = x + fw / 2, y + fh / 2, max(fw, fh) * FACE_GROW / 2
        boxes.append((max(0, int(cx - s)), max(0, int(cy - s)), min(w, int(cx + s)), min(h, int(cy + s))))
    return boxes


def repair_face(m: dict, image: np.ndarray, box: tuple[int, int, int, int], device) -> np.ndarray:
    """Repair cracks inside one face at a larger size with a thin mask (keeps eyes and features)."""
    x0, y0, x1, y1 = box
    crop = image[y0:y1, x0:x1]
    k = max(1.0, FACE_WORK / max(1, min(crop.shape[:2])))
    big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else crop
    thin = scratch_mask(m["scratch"], big, device, scales=(512,))
    thin = cv2.dilate(thin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if not thin.any():
        return image
    fixed = inpaint(m["lama"], big, thin, device)
    if k > 1:
        fixed = cv2.resize(fixed, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    out = image.copy()
    out[y0:y1, x0:x1] = fixed
    return out


def stain_fix(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Monochrome photo -> (grayscale with stains mostly hidden, mask of leftover stain outlines)."""
    stain = np.clip((chroma_deviation(rgb) - STAIN_LO) / (STAIN_HI - STAIN_LO), 0, 1)
    stain = cv2.GaussianBlur(stain, (0, 0), 2)
    gray = rgb[..., 0]  # yellow/brown stains barely change the red channel
    outline = cv2.morphologyEx((stain > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    return gray, outline > 0


# ---------- models ----------
def inpaint(lama, image: np.ndarray, mask: np.ndarray, device) -> np.ndarray:
    h, w = mask.shape
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    it = torch.from_numpy(image).permute(2, 0, 1)[None].float().div(255)
    mt = torch.from_numpy(mask.astype(np.float32))[None, None]
    it = F.pad(it, (0, pw, 0, ph), mode="reflect").to(device)
    mt = F.pad(mt, (0, pw, 0, ph), mode="reflect").to(device)
    with torch.no_grad():
        out = lama(it, mt)
    return (out[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def colorize(model, rgb: np.ndarray, device) -> np.ndarray:
    """Predict colors at COLOR_SIZE and apply them to the full-resolution luminance."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (COLOR_SIZE, COLOR_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    with torch.no_grad():
        out = model(torch.from_numpy(small)[None, None].to(device))
    col = (out[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    ab = cv2.resize(cv2.cvtColor(col, cv2.COLOR_RGB2LAB)[..., 1:], (w, h), interpolation=cv2.INTER_CUBIC)
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., :1]
    return cv2.cvtColor(np.concatenate([L, ab], axis=2), cv2.COLOR_LAB2RGB)


def auto_levels(gray: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(gray, (0.5, 99.5))
    if hi - lo < 10:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)


# ---------- pipeline ----------
def restore_image(m: dict, path: Path, out_dir: Path, color: bool = False, upscale: bool = True,
                  progress=None) -> tuple[Path, str]:
    """Restore one photo and save "<out_dir>/<stem>_restaurada.png". Returns (path, "none")."""
    import remove_bg  # Real-ESRGAN helpers

    def report(frac: float, stage: str) -> None:
        if progress:
            progress(frac, stage)

    device = m["device"]
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, "white")
        img = Image.alpha_composite(bg, img)
    full = np.asarray(img.convert("RGB"))
    H, W = full.shape[:2]
    k = min(1.0, WORK_MAX_SIDE / max(H, W))
    work = cv2.resize(full, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA) if k < 1 else full

    report(0.02, "detect")
    # crop to the print; background inside the box (torn-off parts) is filled in later
    bg = background_mask(work)
    bx0, by0, bx1, by1 = photo_box(bg)
    work, bg = work[by0:by1, bx0:bx1], bg[by0:by1, bx0:bx1]
    fx0, fy0, fx1, fy1 = (round(v / k) for v in (bx0, by0, bx1, by1))
    full = full[fy0:fy1, fx0:fx1]
    H, W = full.shape[:2]

    mono = is_monochrome(work, ~bg)
    if mono:
        gray, outline = stain_fix(work)
        base = np.dstack([gray] * 3)
    else:
        outline = np.zeros(work.shape[:2], bool)
        base = work
    boxes = face_boxes(m.get("faces"), base)
    faces = np.zeros(work.shape[:2], bool)
    for x0, y0, x1, y1 in boxes:
        faces[y0:y1, x0:x1] = True
    soft_damage = outline | speck_mask(cv2.cvtColor(base, cv2.COLOR_RGB2GRAY))
    mask = (scratch_mask(m["scratch"], work, device) | soft_damage) & ~faces
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((MASK_GROW, MASK_GROW), np.uint8)) > 0
    rim = max(MASK_GROW, int(TEAR_RIM * min(work.shape[:2])) | 1)
    bg_grown = cv2.dilate(bg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim, rim))) > 0
    mask |= bg_grown

    report(0.15, "inpaint")
    for box in boxes:  # faces first, enlarged and with a thin mask
        base = repair_face(m, base, box, device)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] &= bg_grown[y0:y1, x0:x1]
    fixed = inpaint(m["lama"], base, mask, device)
    repaired = mask | faces
    if k < 1:  # paste the repaired areas back onto the full-resolution photo
        full_base = np.dstack([full[..., 0]] * 3) if mono else full
        up = cv2.resize(fixed, (W, H), interpolation=cv2.INTER_CUBIC)
        soft = cv2.GaussianBlur(cv2.resize(repaired.astype(np.float32), (W, H)), (0, 0), 2)[..., None]
        fixed = (full_base * (1 - soft) + up * soft).astype(np.uint8)
    if mono:
        fixed = np.dstack([auto_levels(fixed[..., 0])] * 3)

    report(0.45, "sr")
    pil = Image.fromarray(fixed)
    if upscale and min(pil.size) < SR_MIN_SIDE:
        pil = remove_bg.blend_with_bicubic(remove_bg.upscale(m["sr"], pil, device), pil)
    result = np.asarray(pil)

    if color and mono:
        report(0.85, "color")
        result = colorize(m["color"], result, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}{SUFFIX}.png"
    Image.fromarray(result).save(out)
    report(1.0, "done")
    print(f"{path.name} ({W}x{H}) mono={mono} faces={int(faces.any())} damaged={mask.mean() * 100:.1f}% -> {pil.size} rot=none", flush=True)
    return out, "none"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    color = "--color" in sys.argv
    src = Path(args[0]) if args else Path("arreglar.png")
    out_dir = Path(args[1]) if len(args) > 1 else Path("restauradas")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = load_models(device)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    for f in files:
        t = time.perf_counter()
        restore_image(m, f, out_dir, color=color)
        print(f"  {time.perf_counter() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
