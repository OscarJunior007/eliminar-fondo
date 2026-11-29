"""High-precision background removal.

Pipeline:
  -1. Auto-orientation: sideways photos are rotated upright (face position vs. subject centroid).
  0. Small images (short side < SR_MIN_SIDE) are upscaled x4 with Real-ESRGAN x4plus,
     blended 70/30 with a bicubic upscale to keep skin texture natural.
  1. BiRefNet-HR predicts a coarse alpha matte (subject = people + chairs).
  2. A trimap is built around its edges (sure foreground / sure background / unknown band).
  3. ViTMatte refines alpha inside the unknown band at full resolution (tiled).
  4. Foreground colors are re-estimated (pymatting) so edge pixels lose the wall color
     that bleeds into them (removes white halos).

Usage:
    python remove_bg.py [input_dir_or_image] [output_dir]
    python remove_bg.py --serve   (models stay loaded; jobs as JSON lines on stdin, used by gui.py)

Output: only the final transparent cutout, "<output_dir>/<name>.png".
Optional env overrides: SUFFIX, AUTO_ORIENT (1|0), HEAD_REFINE (1|0), SR_ENABLE (1|0), SR_MODEL (x4plus|general), SR_DENOISE, SR_BLEND.
"""

import os
import sys
import time
from pathlib import Path

# On AMD ROCm (Windows) the exhaustive MIOpen algorithm search can hang for minutes
# at high resolutions; FAST mode skips it. Must be set before importing torch.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
# Models are already in the local Hugging Face cache: skip network checks (they can stall startup).
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
import pillow_avif  # noqa: F401  (registers AVIF support in Pillow)
import spandrel
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from pymatting import estimate_foreground_ml
from transformers import (
    AutoModelForImageSegmentation,
    VitMatteForImageMatting,
    VitMatteImageProcessor,
)

SEG_REPO, SEG_SIZE = "ZhengPeng7/BiRefNet_HR", 2048
MATTE_REPO = "hustvl/vitmatte-base-composition-1k"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}

TILE = 1024          # ViTMatte tile size (pixels)
TILE_MARGIN = 64     # overlap discarded on each tile side to avoid seams
SURE_FG, SURE_BG = 0.95, 0.05
BAND_FRAC = 0.003    # unknown band half-width as a fraction of the short side (~9 px at 3072)
ALPHA_LO, ALPHA_HI = 0.15, 0.85  # levels: alpha below LO -> 0, above HI -> 1 (crisper edges)# Optional output name tag: "<name>_<SUFFIX>.png". Empty -> "<name>.png".
SUFFIX = os.environ.get("SUFFIX", "")

# Auto-orientation: photos shot vertically but stored sideways (no EXIF tag) are rotated
# so the subject stands upright. "Up" = direction from the subject's centroid to its faces.
AUTO_ORIENT = os.environ.get("AUTO_ORIENT", "1") == "1"
FACE_MIN_SCORE = 0.8  # ignore weak detections (hands, toys...) that could flip the decision
ORIENT_THUMB = 1280   # orientation is decided on a downscaled copy

# Head refinement: second segmentation pass on a crop around each detected face.
HEAD_REFINE = os.environ.get("HEAD_REFINE", "1") == "1"
HEAD_CONTEXT = 3.2     # crop side = HEAD_CONTEXT x face size (gives the model context)
HEAD_SEG_SIZE = 1024   # model input size for head crops
HEAD_REPLACE_W = 1.0   # replaced ellipse half-width  = factor x face size (covers ears)
HEAD_REPLACE_H = 1.25  # replaced ellipse half-height = factor x face size (hair + braids)
HEAD_MAX_REMOVAL = 0.25  # max area (x face size^2) of a removal that touches the zone border

# Loose-piece cleanup
ISLAND_BRIDGE = 0.035    # max gap (fraction of short side) to count a piece as attached (~105 px)
ISLAND_BRIDGE_THIN = 0.10  # same, for thin elongated pieces such as a cap cord (~300 px)
ISLAND_THIN_RATIO = 4.0    # bounding-box long/short side ratio to count a piece as thin
ISLAND_KEEP_AREA = 0.03  # pieces at least this big (fraction of the main subject) are always kept

# Super-resolution (applied BEFORE segmentation so masks are computed on more pixels).
MODELS_DIR = Path(__file__).parent / "models"
SR_MODEL = os.environ.get("SR_MODEL", "x4plus")  # "x4plus" or "general"
# general only: 1.0 = strong denoise (smooth), 0.0 = weak denoise (keeps more real texture)
SR_DENOISE = float(os.environ.get("SR_DENOISE", "0.5"))
# weight of the SR result vs. a plain bicubic upscale (1.0 = pure SR, lower = more natural)
SR_BLEND = float(os.environ.get("SR_BLEND", "0.7"))
SR_MIN_SIDE = 1500   # only upscale images whose short side is below this
SR_ENABLE = os.environ.get("SR_ENABLE", "1") == "1"  # super-resolution on/off
SR_TILE = 512        # input tile size for the upscaler (limits VRAM)
SR_TILE_PAD = 16

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def dtype_for(device: torch.device) -> torch.dtype:
    """Half precision on GPU (faster, less VRAM); full precision on CPU, where fp16 is slow/unsupported."""
    return torch.float16 if device.type == "cuda" else torch.float32


ROTATIONS = (None, Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180)


def face_centers(detector, image: Image.Image) -> list[tuple[float, float]]:
    """Face centers in `image` coordinates. Faces are searched in all 4 rotations (the detector
    works best on upright faces) and the rotation with the highest total score is used."""
    w, h = image.size
    best_score, best_pts = 0.0, []
    for t in ROTATIONS:
        rotated = image.transpose(t) if t is not None else image
        bgr = cv2.cvtColor(np.asarray(rotated), cv2.COLOR_RGB2BGR)
        detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = detector.detect(bgr)
        if faces is None:
            continue
        faces = faces[faces[:, -1] >= FACE_MIN_SCORE]
        pts = []
        for f in faces:
            u, v = f[0] + f[2] / 2, f[1] + f[3] / 2
            if t is None:
                pts.append((u, v))
            elif t == Image.Transpose.ROTATE_270:  # rotated 90 deg clockwise
                pts.append((v, h - 1 - u))
            elif t == Image.Transpose.ROTATE_90:  # rotated 90 deg counter-clockwise
                pts.append((w - 1 - v, u))
            else:
                pts.append((w - 1 - u, h - 1 - v))
        score = float(faces[:, -1].sum())
        if score > best_score:
            best_score, best_pts = score, pts
    return best_pts


def detect_rotation(seg_model, detector, image: Image.Image, device):
    """Return the PIL transpose that makes the subject upright, or None to keep it."""
    thumb = image.copy()
    thumb.thumbnail((ORIENT_THUMB, ORIENT_THUMB))
    alpha = coarse_alpha(seg_model, thumb, device)
    ys, xs = np.nonzero(alpha > 0.5)
    h, w = alpha.shape
    pts = [(x, y) for x, y in face_centers(detector, thumb)
           if alpha[min(int(y), h - 1), min(int(x), w - 1)] > 0.5]
    if not pts or len(xs) == 0:
        return None  # no reliable cue: keep as is
    dx = np.mean([p[0] for p in pts]) - xs.mean()
    dy = np.mean([p[1] for p in pts]) - ys.mean()
    if abs(dx) > abs(dy):
        return Image.Transpose.ROTATE_270 if dx < 0 else Image.Transpose.ROTATE_90
    return None if dy < 0 else Image.Transpose.ROTATE_180


def load_sr_model(device):
    """Load the upscaler. For "general", interpolate between the strong- and weak-denoise
    weights (deep network interpolation), as the official Real-ESRGAN tool does."""
    if SR_MODEL == "general":
        def params(name):
            sd = torch.load(MODELS_DIR / f"{name}.pth", map_location="cpu", weights_only=True)
            return sd.get("params_ema", sd.get("params", sd))
        strong, weak = params("realesr-general-x4v3"), params("realesr-general-wdn-x4v3")
        sd = {k: SR_DENOISE * strong[k] + (1 - SR_DENOISE) * weak[k] for k in strong}
        model = spandrel.ModelLoader().load_from_state_dict(sd)
    else:
        model = spandrel.ModelLoader().load_from_file(str(MODELS_DIR / "RealESRGAN_x4plus.pth"))
    model = model.to(device).eval()
    model.model.to(dtype_for(device))
    return model


def blend_with_bicubic(sr_image: Image.Image, original: Image.Image) -> Image.Image:
    if SR_BLEND >= 1.0:
        return sr_image
    bicubic = original.resize(sr_image.size, Image.BICUBIC)
    return Image.blend(bicubic, sr_image, SR_BLEND)


@torch.inference_mode()
def upscale(model, image: Image.Image, device) -> Image.Image:
    """Real-ESRGAN x4 upscaling, tiled with padding to avoid seams."""
    scale = model.scale
    x = torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float().div(255).unsqueeze(0)
    _, _, h, w = x.shape
    out = torch.zeros(1, 3, h * scale, w * scale)
    for y0 in range(0, h, SR_TILE):
        for x0 in range(0, w, SR_TILE):
            y1, x1 = min(y0 + SR_TILE, h), min(x0 + SR_TILE, w)
            py0, px0 = max(0, y0 - SR_TILE_PAD), max(0, x0 - SR_TILE_PAD)
            py1, px1 = min(h, y1 + SR_TILE_PAD), min(w, x1 + SR_TILE_PAD)
            tile = x[:, :, py0:py1, px0:px1].to(device, dtype_for(device))
            sr = model(tile).float().cpu()
            oy, ox = (y0 - py0) * scale, (x0 - px0) * scale
            out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] = sr[
                :, :, oy : oy + (y1 - y0) * scale, ox : ox + (x1 - x0) * scale
            ]
    arr = out[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def face_boxes(detector, image: Image.Image) -> list[tuple[float, float, float, float]]:
    """Face boxes (x, y, w, h) in full-resolution coords of an upright image."""
    thumb = image.copy()
    thumb.thumbnail((ORIENT_THUMB, ORIENT_THUMB))
    k = image.size[0] / thumb.size[0]
    bgr = cv2.cvtColor(np.asarray(thumb), cv2.COLOR_RGB2BGR)
    detector.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, faces = detector.detect(bgr)
    if faces is None:
        return []
    return [tuple(float(v) * k for v in f[:4]) for f in faces if f[-1] >= FACE_MIN_SCORE]


def guard_removals(crop_alpha: np.ndarray, region: np.ndarray, r: np.ndarray, s: float) -> np.ndarray:
    """The head crop may ADD subject freely (e.g. ears), but may only REMOVE small enclosed
    areas (e.g. wall between braids). A large removal that runs out of the head zone is
    usually another person cut by the crop (e.g. the adult standing behind): keep the global mask."""
    removed = ((region > 0.5) & (crop_alpha < 0.5) & (r < 1.0)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(removed, connectivity=8)
    keep_global = np.zeros_like(removed, dtype=bool)
    max_area = HEAD_MAX_REMOVAL * s * s
    for i in range(1, n):
        comp = labels == i
        reaches_out = (r[comp] > 0.9).any()
        if reaches_out and stats[i, cv2.CC_STAT_AREA] > max_area:
            keep_global |= comp
    if keep_global.any():
        keep_global = cv2.dilate(keep_global.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        crop_alpha = np.where(keep_global, np.maximum(crop_alpha, region), crop_alpha)
    return crop_alpha


def refine_heads(seg_model, image: Image.Image, alpha: np.ndarray, boxes, device) -> np.ndarray:
    """Second segmentation pass zoomed on each head. Small details (ears, gaps between braids)
    are only a few pixels in the global pass; on a head crop they get several times more."""
    h, w = alpha.shape
    out = alpha.copy()
    for bx, by, bw, bh in boxes:
        s = max(bw, bh)
        cx, cy = bx + bw / 2, by + bh / 2
        half = HEAD_CONTEXT * s / 2
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
        crop_alpha = coarse_alpha(seg_model, image.crop((x0, y0, x1, y1)), device, HEAD_SEG_SIZE)
        # soft elliptical weight around the head (hair + ears + braids), fading to 0
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ex, ey = HEAD_REPLACE_W * s, HEAD_REPLACE_H * s
        r = np.sqrt(((xx - cx) / ex) ** 2 + ((yy - cy) / ey) ** 2)
        weight = np.clip((1.0 - r) / 0.25, 0, 1)  # 1 inside, linear fade on the outer 25%
        region = out[y0:y1, x0:x1]
        crop_alpha = guard_removals(crop_alpha, region, r, s)
        out[y0:y1, x0:x1] = weight * crop_alpha + (1 - weight) * region
    return out


@torch.inference_mode()
def coarse_alpha(model, image: Image.Image, device, size: int = SEG_SIZE) -> np.ndarray:
    """BiRefNet alpha (H, W) in [0, 1] at original resolution."""
    w, h = image.size
    x = torch.from_numpy(np.asarray(image.resize((size, size), Image.BICUBIC))).float() / 255
    x = ((x.permute(2, 0, 1).unsqueeze(0) - MEAN) / STD).to(device, dtype_for(device))
    pred = model(x)[-1].sigmoid().float()
    pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
    return pred[0, 0].clamp(0, 1).cpu().numpy()


def build_trimap(alpha: np.ndarray) -> np.ndarray:
    """0 = background, 128 = unknown, 255 = foreground. Band width scales with image size."""
    band = max(3, round(min(alpha.shape) * BAND_FRAC))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    fg = cv2.erode((alpha > SURE_FG).astype(np.uint8), kernel)
    maybe_fg = cv2.dilate((alpha > SURE_BG).astype(np.uint8), kernel)
    trimap = np.full(alpha.shape, 128, np.uint8)
    trimap[maybe_fg == 0] = 0
    trimap[fg == 1] = 255
    return trimap


@torch.inference_mode()
def refine_alpha(model, processor, image: np.ndarray, trimap: np.ndarray, device, on_tile=None) -> np.ndarray:
    """Run ViTMatte on overlapping tiles that contain unknown pixels.
    `on_tile(done, total)` is called after each tile (progress reporting)."""
    h, w = trimap.shape
    alpha = (trimap == 255).astype(np.float32)
    step = TILE - 2 * TILE_MARGIN
    tiles = []
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            # core region this tile is responsible for
            cy1, cx1 = min(y0 + step, h), min(x0 + step, w)
            if (trimap[y0:cy1, x0:cx1] == 128).any():
                tiles.append((y0, x0, cy1, cx1))
    for n, (y0, x0, cy1, cx1) in enumerate(tiles, 1):
        # padded region actually fed to the model
        ty0, tx0 = max(0, y0 - TILE_MARGIN), max(0, x0 - TILE_MARGIN)
        ty1, tx1 = min(h, cy1 + TILE_MARGIN), min(w, cx1 + TILE_MARGIN)
        inputs = processor(
            images=Image.fromarray(image[ty0:ty1, tx0:tx1]),
            trimaps=Image.fromarray(trimap[ty0:ty1, tx0:tx1]),
            return_tensors="pt",
        ).to(device)
        pred = model(**inputs).alphas[0, 0].float().cpu().numpy()
        pred = pred[: ty1 - ty0, : tx1 - tx0]  # drop processor padding
        alpha[y0:cy1, x0:cx1] = pred[y0 - ty0 : cy1 - ty0, x0 - tx0 : cx1 - tx0]
        if on_tile:
            on_tile(n, len(tiles))
    alpha = np.clip((alpha - ALPHA_LO) / (ALPHA_HI - ALPHA_LO), 0, 1)
    alpha[trimap == 0] = 0.0
    alpha[trimap == 255] = 1.0
    return alpha


def remove_islands(alpha: np.ndarray) -> np.ndarray:
    """Drop small loose pieces far from the subject (background toys, wall decorations).

    A piece is kept if it lies within a bridge distance of the main subject OR of another kept
    piece (chained). Thin elongated pieces (cords, straps, strands) are what usually break off
    the subject, so they get a longer bridge than blob-like pieces (toys, balloons). Large
    pieces (>= ISLAND_KEEP_AREA of the main one, e.g. a person standing apart) are always kept."""
    solid = (alpha > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n <= 2:
        return alpha
    areas = stats[:, cv2.CC_STAT_AREA]
    main = 1 + int(np.argmax(areas[1:]))
    kept = {main} | {i for i in range(1, n) if areas[i] >= ISLAND_KEEP_AREA * areas[main]}
    short = min(alpha.shape)

    def bridge(i: int) -> float:
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        elongated = max(w, h) >= ISLAND_THIN_RATIO * max(1, min(w, h))
        return (ISLAND_BRIDGE_THIN if elongated else ISLAND_BRIDGE) * short

    changed = True
    while changed:
        changed = False
        dist = cv2.distanceTransform((~np.isin(labels, list(kept))).astype(np.uint8), cv2.DIST_L2, 5)
        for i in range(1, n):
            if i in kept:
                continue
            x, y, w, h = stats[i, :4]
            sl = (slice(y, y + h), slice(x, x + w))
            if dist[sl][labels[sl] == i].min() < bridge(i):
                kept.add(i)
                changed = True
    drop = (labels > 0) & ~np.isin(labels, list(kept))
    if not drop.any():
        return alpha
    # also clear the soft fringe around dropped pieces
    drop = cv2.dilate(drop.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    keep_mask = np.isin(labels, list(kept))
    out = alpha.copy()
    out[drop & ~keep_mask] = 0.0
    return out


def decontaminate(image: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Estimate true foreground colors so semi-transparent edges carry no wall color."""
    fg = estimate_foreground_ml(image.astype(np.float64) / 255, alpha.astype(np.float64))
    return (np.clip(fg, 0, 1) * 255).astype(np.uint8)


def save_rgba(rgb: np.ndarray, alpha: np.ndarray, path: Path) -> None:
    a = (alpha * 255).round().astype(np.uint8)
    Image.fromarray(np.dstack([rgb, a]), mode="RGBA").save(path)


ROT_NAMES = {None: "none", Image.Transpose.ROTATE_270: "90cw", Image.Transpose.ROTATE_90: "90ccw",
             Image.Transpose.ROTATE_180: "180"}

# Rough share of total time per stage, used to turn stage progress into one 0..1 fraction.
STAGE_WEIGHTS = {"orient": 0.06, "sr": 0.12, "seg": 0.17, "matte": 0.55, "decontam": 0.10}


def load_models() -> dict:
    """Load every model once; the result is reused for all images."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)
    seg = AutoModelForImageSegmentation.from_pretrained(SEG_REPO, trust_remote_code=True)
    seg = seg.to(device, dtype_for(device)).eval()
    processor = VitMatteImageProcessor.from_pretrained(MATTE_REPO)
    matte = VitMatteForImageMatting.from_pretrained(MATTE_REPO).to(device).eval()
    sr = load_sr_model(device)
    detector = cv2.FaceDetectorYN.create(str(MODELS_DIR / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.7)
    return {"device": device, "seg": seg, "processor": processor, "matte": matte, "sr": sr, "detector": detector}


def process_image(m: dict, path: Path, out_dir: Path, auto_orient: bool = AUTO_ORIENT,
                  sr_enable: bool = SR_ENABLE, head_refine: bool = HEAD_REFINE, progress=None) -> tuple[Path, str]:
    """Cut out one image and save it as "<out_dir>/<stem>.png". `progress(fraction, stage)` is
    called as stages advance (fraction of this image, 0..1). Returns (output path, rotation name)."""
    device = m["device"]
    pil = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # honor EXIF if present
    orig_size = pil.size
    rot = None
    if auto_orient:
        rot = detect_rotation(m["seg"], m["detector"], pil, device)
    if rot is not None:
        pil = pil.transpose(rot)
    needs_sr = sr_enable and min(pil.size) < SR_MIN_SIDE
    stages = [s for s in STAGE_WEIGHTS if (s != "orient" or auto_orient) and (s != "sr" or needs_sr)]
    total_w = sum(STAGE_WEIGHTS[s] for s in stages)
    offsets, acc = {}, 0.0
    for st in stages:
        offsets[st] = acc
        acc += STAGE_WEIGHTS[st] / total_w

    def report(stage: str, frac: float = 0.0) -> None:
        if progress and stage in offsets:
            progress(offsets[stage] + frac * STAGE_WEIGHTS[stage] / total_w, stage)

    report("sr")
    ts = time.perf_counter()
    if needs_sr:
        pil = blend_with_bicubic(upscale(m["sr"], pil, device), pil)
    sr_time = time.perf_counter() - ts
    rgb = np.asarray(pil)
    report("seg")
    t0 = time.perf_counter()
    a0 = coarse_alpha(m["seg"], pil, device)
    if head_refine:
        report("seg", 0.5)
        a0 = refine_heads(m["seg"], pil, a0, face_boxes(m["detector"], pil), device)
    trimap = build_trimap(a0)
    t1 = time.perf_counter()
    report("matte")
    a1 = remove_islands(refine_alpha(m["matte"], m["processor"], rgb, trimap, device,
                                     on_tile=lambda d, n: report("matte", d / n)))
    t2 = time.perf_counter()
    report("decontam")
    fg = decontaminate(rgb, a1)
    t3 = time.perf_counter()

    name = f"{path.stem}_{SUFFIX}.png" if SUFFIX else f"{path.stem}.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_rgba(fg, a1, out_dir / name)
    if progress:
        progress(1.0, "done")
    print(
        f"{path.name} {orig_size} rot={ROT_NAMES[rot]} -> {pil.size}: sr {sr_time:.1f}s | "
        f"seg {t1 - t0:.1f}s | matte {t2 - t1:.1f}s | decontam {t3 - t2:.1f}s",
        flush=True,
    )
    return out_dir / name, ROT_NAMES[rot]


def serve() -> None:
    """Keep models loaded and process jobs from stdin, one JSON object per line:
    {"path": ..., "out": ..., "auto_orient": bool, "sr": bool, "head": bool}, or
    {"task": "restore", "path": ..., "out": ..., "color": bool, "sr": bool} for old-photo restoration.
    Events go to stdout as lines starting with "@@" followed by JSON."""
    import json

    def emit(**event) -> None:
        print("@@" + json.dumps(event), flush=True)

    m = load_models()
    restore_models = None
    emit(event="ready")
    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        start = time.perf_counter()
        report = lambda f, st: emit(event="progress", frac=round(f, 4), stage=st)  # noqa: E731
        try:
            if job.get("task") == "restore":
                if restore_models is None:  # loaded on first use only
                    report(0.0, "loading")
                    import restore
                    restore_models = restore.load_models(m["device"], sr_model=m["sr"])
                out, rot = restore.restore_image(restore_models, Path(job["path"]), Path(job["out"]),
                                                 color=job.get("color", False), upscale=job.get("sr", True),
                                                 progress=report)
            else:
                out, rot = process_image(
                    m, Path(job["path"]), Path(job["out"]), job.get("auto_orient", True), job.get("sr", True),
                    job.get("head", True), progress=report)
            emit(event="done", path=job["path"], result=str(out), rot=rot, secs=round(time.perf_counter() - start, 1))
        except Exception as exc:  # report and keep serving the next job
            emit(event="error", path=job["path"], msg=f"{type(exc).__name__}: {exc}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--serve":
        serve()
        return
    in_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "images_procesar")
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "resultados")
    m = load_models()
    print(f"SR: {SR_MODEL} denoise={SR_DENOISE} blend={SR_BLEND} | auto-orient={AUTO_ORIENT}", flush=True)
    inputs = [in_dir] if in_dir.is_file() else sorted(p for p in in_dir.iterdir() if p.suffix.lower() in EXTS)
    for path in inputs:
        process_image(m, path, out_dir)


if __name__ == "__main__":
    main()
