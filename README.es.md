# eliminar-fondo

**Español** | [English](README.md)

Herramienta local de fotos con dos funciones:

1. **Eliminar el fondo** en fotos de personas (fotos escolares, grados, grupos).
2. **Restaurar fotos antiguas**: rayones, manchas, bordes rotos y coloreado opcional.

Todo se ejecuta en tu propio equipo. Ninguna foto se envía a servicios externos.
Incluye una aplicación de escritorio en Tkinter (interfaz en español) y dos scripts de línea de comandos.

## Privacidad

Esta herramienta se creó para laboratorios fotograficos que reciben todo tipo de fotos. Por eso:

- El procesamiento es 100 % local.
- No se usan modelos de restauración de rostros (GFPGAN, CodeFormer...), porque cambian la identidad.
- Los originales nunca se modifican; los resultados se guardan como PNG nuevos.
- Este repositorio no contiene ninguna imagen.

## Requisitos

- Python 3.12
- PyTorch con soporte de GPU (probado con ROCm en una AMD RX 9060 XT de 16 GB). Funciona en CPU, pero mucho más lento.
- Windows (la interfaz y el exe se probaron ahí).

```bash
# 1. Instala torch para tu hardware (ver pytorch.org) y luego:
pip install -r requirements.txt
```

## Modelos

Los modelos no están incluidos. Descárgalos en una carpeta `models/` junto a los scripts:

| Archivo | Origen |
|---------|--------|
| `RealESRGAN_x4plus.pth`, `realesr-general-x4v3.pth`, `realesr-general-wdn-x4v3.pth` | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases) |
| `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo – YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| `scratch_detection.safetensors` | [Bringing Old Photos Back to Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) (convertido a safetensors) |
| `big-lama.safetensors` | [LaMa](https://github.com/advimman/lama) (convertido a safetensors) |
| `ddcolor_modelscope.pth` | [DDColor](https://github.com/piddnad/DDColor) |

BiRefNet_HR (`ZhengPeng7/BiRefNet_HR`) y ViTMatte (`hustvl/vitmatte-base-composition-1k`)
se descargan del Hugging Face Hub en la primera ejecución.

> Nunca cargues checkpoints con `torch.load(weights_only=False)`. Conviértelos a safetensors.

## Uso

```bash
# Eliminar fondo (una imagen o una carpeta)
python remove_bg.py <imagen|carpeta> [salida]

# Restaurar (agrega --color para colorear con DDColor; los colores son estimados)
python restore.py <imagen|carpeta> [salida] [--color]

# Aplicación de escritorio
python gui.py
```

Salida: archivos PNG con transparencia en `resultados/` (o la carpeta que indiques).

## Cómo funciona

**Eliminar fondo** (`remove_bg.py`)
orientación automática con YuNet → ampliación con Real-ESRGAN si la imagen es pequeña
→ máscara inicial con BiRefNet_HR → refinado con zoom en la cabeza → trimap → ViTMatte por bloques
→ limpieza de islas → estimación del primer plano con pymatting → PNG transparente.

**Restauración** (`restore.py`)
detecta la cama del escáner o el fondo y recorta → corrige manchas en sepia/B&N → máscara de daños
(U-Net de rayones, manchas, motas; sin tocar rostros) → relleno cuidadoso por rostro con máscaras finas
→ relleno con LaMa → niveles automáticos → DDColor opcional → superresolución opcional.

## Usar una GPU NVIDIA

El código se desarrolló en AMD (ROCm). El torch de ROCm expone la GPU mediante `torch.cuda`, así que
la mayor parte del código ya funciona en NVIDIA. Copia este prompt en un asistente de IA para programar
y completar la adaptación:

```text
Este repositorio es una herramienta local de fotos (remove_bg.py, restore.py, gui.py, scratch_unet.py)
hecha para una GPU AMD con PyTorch ROCm. Adáptalo para que funcione en una GPU NVIDIA con PyTorch CUDA.

1. Encuentra todo lo específico de AMD/ROCm: variables de entorno MIOPEN_* (por ejemplo
   MIOPEN_FIND_MODE), comprobaciones de ROCm, comentarios o soluciones que solo aplican a MIOpen/HIP.
   Elimínalos o protégelos para que solo se ejecuten cuando torch.version.hip esté definido.
2. Mantén la selección de dispositivo con torch.cuda y mantén fp16 en GPU / fp32 en CPU.
3. Donde sea seguro, activa optimizaciones de NVIDIA: torch.backends.cudnn.benchmark = True para
   bloques de tamaño fijo y TF32 (torch.backends.cuda.matmul.allow_tf32 = True). No cambies los resultados.
4. Actualiza requirements/README con el comando de instalación de torch para CUDA
   (pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124).
5. No cambies los algoritmos, umbrales ni el formato de salida. No agregues modelos de restauración de
   rostros. Sigue cargando checkpoints sin torch.load(weights_only=False). Todo debe seguir siendo local.
6. Muéstrame un diff de cada cambio y explica por qué es necesario antes de aplicarlo.
```

## Compilar el exe

```bash
.venv\Scripts\pyinstaller --onefile --windowed --icon <ruta absoluta>\icono.ico --collect-all tkinterdnd2 --name EliminarFondo gui.py
```

El exe debe estar en la misma carpeta que los scripts y `.venv`.

## Créditos

`scratch_unet.py` proviene de
[Bringing Old Photos Back to Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) de Microsoft (MIT).
Cada modelo conserva su propia licencia.
