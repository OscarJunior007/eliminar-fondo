"""Tkinter launcher for remove_bg.py (UI in Spanish).

Starts `remove_bg.py --serve` once with the project's .venv Python: the models load a single
time when the window opens and stay in GPU memory until it closes. Photos are sent to that
worker as JSON jobs; it streams progress events back (lines starting with "@@").
The .exe must live in the project folder, next to remove_bg.py.

Build:  .venv\\Scripts\\pyinstaller --onefile --windowed --icon icono.ico --collect-all tkinterdnd2
        --name EliminarFondo gui.py
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

try:
    import pillow_avif  # noqa: F401  (lets PIL open .avif originals)
except ImportError:
    pass

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    BaseTk = TkinterDnD.Tk
except ImportError:  # drag and drop unavailable: buttons still work
    DND_FILES, BaseTk = None, tk.Tk

APP = "Eliminar fondo"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
STAGES = {
    "orient": "Enderezando la foto",
    "sr": "Mejorando la resolución",
    "seg": "Detectando a las personas",
    "matte": "Refinando bordes y cabello",
    "decontam": "Limpiando el color de los bordes",
    "done": "Guardando",
    "loading": "Cargando modelos de restauración (solo la primera vez)",
    "detect": "Buscando rayones, manchas y roturas",
    "inpaint": "Reparando los daños",
    "color": "Coloreando",
}
RESTORE_SUFFIX = "_restaurada"
BAR_MAX = 1000


def project_dir() -> Path:
    # frozen exe -> folder that contains the exe; script -> folder of this file
    return Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent


def fmt_time(secs: float) -> str:
    secs = max(0, int(round(secs)))
    return f"{secs // 60}:{secs % 60:02d}"


ROTATIONS = {"none": None, "90cw": Image.Transpose.ROTATE_270, "90ccw": Image.Transpose.ROTATE_90,
             "180": Image.Transpose.ROTATE_180}


def checkerboard(size: tuple[int, int], cell: int = 12) -> Image.Image:
    w, h = size
    tile = Image.new("RGB", (cell * 2, cell * 2), "#ffffff")
    tile.paste("#d9d9d9", (0, 0, cell, cell))
    tile.paste("#d9d9d9", (cell, cell, cell * 2, cell * 2))
    board = Image.new("RGB", size)
    for y in range(0, h, cell * 2):
        for x in range(0, w, cell * 2):
            board.paste(tile, (x, y))
    return board


class Compare(tk.Toplevel):
    """Before/after viewer: drag the divider (or use the arrow keys) to reveal the original
    photo on the left and the cutout on the right."""

    BACKGROUNDS = {"Cuadros": None, "Blanco": "#ffffff", "Negro": "#000000", "Azul oscuro": "#1f2a44"}

    def __init__(self, app: "App", items: list[dict], index: int) -> None:
        super().__init__(app)
        self.items, self.index = items, index
        self.split = 0.5
        self.before = self.after_rgba = None
        self.fit_before = self.fit_after = None
        self.offset = (0, 0)
        self.photo = None
        self._resize_job = None
        self.title("Antes / Después")
        self.geometry("1000x760")
        self.minsize(500, 400)
        icon = app.root_dir / "icono.ico"
        if icon.exists():
            self.iconbitmap(str(icon))

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=6)
        self.prev_btn = ttk.Button(bar, text="◀ Anterior", command=lambda: self._go(-1))
        self.prev_btn.pack(side="left")
        self.next_btn = ttk.Button(bar, text="Siguiente ▶", command=lambda: self._go(1))
        self.next_btn.pack(side="left", padx=6)
        self.name_lbl = ttk.Label(bar, text="", font=("Segoe UI", 10, "bold"))
        self.name_lbl.pack(side="left", padx=10)
        ttk.Button(bar, text="Abrir PNG", command=lambda: os.startfile(self.items[self.index]["result"])).pack(side="right")
        self.bg_var = tk.StringVar(value="Cuadros")
        bg_box = ttk.Combobox(bar, textvariable=self.bg_var, values=list(self.BACKGROUNDS), state="readonly", width=12)
        bg_box.pack(side="right", padx=6)
        bg_box.bind("<<ComboboxSelected>>", lambda _e: self._fit())
        ttk.Label(bar, text="Fondo:").pack(side="right")

        self.canvas = tk.Canvas(self, bg="#2b2b2b", highlightthickness=0, cursor="sb_h_double_arrow")
        self.canvas.pack(fill="both", expand=True)
        self.scale = ttk.Scale(self, from_=0, to=1, value=0.5, command=lambda v: self._set_split(float(v)))
        self.scale.pack(fill="x", padx=8, pady=6)
        ttk.Label(self, text="Arrastra sobre la foto o usa las flechas ← → para mover la división").pack(pady=(0, 6))

        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Button-1>", self._on_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.bind("<Left>", lambda _e: self._set_split(self.split - 0.02))
        self.bind("<Right>", lambda _e: self._set_split(self.split + 0.02))
        self._load()
        self.focus_set()

    def show(self, index: int) -> None:
        self.index = index
        self._load()
        self.lift()

    def _go(self, step: int) -> None:
        self.index = max(0, min(len(self.items) - 1, self.index + step))
        self._load()

    def _load(self) -> None:
        item = self.items[self.index]
        self.name_lbl.configure(text=f"{Path(item['path']).name}  ({self.index + 1} de {len(self.items)})")
        self.prev_btn.configure(state="normal" if self.index > 0 else "disabled")
        self.next_btn.configure(state="normal" if self.index < len(self.items) - 1 else "disabled")
        self.after_rgba = Image.open(item["result"]).convert("RGBA")
        try:
            before = ImageOps.exif_transpose(Image.open(item["path"])).convert("RGB")
            rot = ROTATIONS.get(item.get("rot", "none"))
            if rot is not None:
                before = before.transpose(rot)  # same rotation the cutout got
            self.before = before.resize(self.after_rgba.size, Image.LANCZOS)  # cutout may be upscaled
        except Exception:  # original moved/unreadable: grey placeholder on the left
            self.before = Image.new("RGB", self.after_rgba.size, "#808080")
        self._fit()

    def _on_resize(self, _event) -> None:
        if self._resize_job:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(80, self._fit)

    def _fit(self) -> None:
        """Scale both images to the canvas once; dragging only crops and pastes."""
        if self.before is None:
            return
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        iw, ih = self.after_rgba.size
        k = min(cw / iw, ch / ih)
        size = (max(1, int(iw * k)), max(1, int(ih * k)))
        self.fit_before = self.before.resize(size, Image.LANCZOS)
        cut = self.after_rgba.resize(size, Image.LANCZOS)
        color = self.BACKGROUNDS[self.bg_var.get()]
        bg = checkerboard(size) if color is None else Image.new("RGB", size, color)
        bg.paste(cut, (0, 0), cut)
        self.fit_after = bg
        self.offset = ((cw - size[0]) // 2, (ch - size[1]) // 2)
        self._render()

    def _set_split(self, value: float) -> None:
        self.split = max(0.0, min(1.0, value))
        if abs(float(self.scale.get()) - self.split) > 1e-3:
            self.scale.set(self.split)
        self._render()

    def _on_drag(self, event) -> None:
        if self.fit_after is not None:
            self._set_split((event.x - self.offset[0]) / self.fit_after.width)

    def _render(self) -> None:
        if self.fit_after is None:
            return
        w, h = self.fit_after.size
        x = int(w * self.split)
        frame = self.fit_after.copy()
        if x > 0:
            frame.paste(self.fit_before.crop((0, 0, x, h)), (0, 0))
        self.photo = ImageTk.PhotoImage(frame)
        ox, oy = self.offset
        c = self.canvas
        c.delete("all")
        c.create_image(ox, oy, anchor="nw", image=self.photo)
        c.create_line(ox + x, oy, ox + x, oy + h, fill="white", width=3)
        c.create_oval(ox + x - 14, oy + h // 2 - 14, ox + x + 14, oy + h // 2 + 14,
                      fill="white", outline="#3a3f8f", width=2)
        c.create_text(ox + x, oy + h // 2, text="◀▶", fill="#3a3f8f", font=("Segoe UI", 8, "bold"))
        for tx, label, anchor in ((ox + 10, "Antes", "nw"), (ox + w - 10, "Después", "ne")):
            c.create_text(tx + 1, oy + 11, text=label, fill="black", anchor=anchor, font=("Segoe UI", 12, "bold"))
            c.create_text(tx, oy + 10, text=label, fill="white", anchor=anchor, font=("Segoe UI", 12, "bold"))


class App(BaseTk):
    def __init__(self) -> None:
        super().__init__()
        self.root_dir = project_dir()
        self.python = self.root_dir / ".venv" / "Scripts" / "python.exe"
        self.script = self.root_dir / "remove_bg.py"
        self.worker: subprocess.Popen | None = None
        self.ready = False
        self.events: queue.Queue = queue.Queue()

        # batch state
        self.pending: list[Path] = []
        self.current: Path | None = None
        self.total = 0
        self.done = 0
        self.done_secs: list[float] = []
        self.batch_start = 0.0
        self.photo_start = 0.0
        self.photo_frac = 0.0
        self.stage = ""
        self.single = False
        self.out_dir = Path()
        self.history: list[dict] = []  # finished photos this session, for the before/after viewer
        self.viewer: Compare | None = None

        self.title(APP)
        self.geometry("760x640")
        self.minsize(640, 540)
        icon = self.root_dir / "icono.ico"
        if icon.exists():
            self.iconbitmap(str(icon))

        self.in_var = tk.StringVar(value=str(self.root_dir / "images_procesar"))
        self.out_var = tk.StringVar(value=str(self.root_dir / "resultados"))
        self.orient_var = tk.BooleanVar(value=True)
        self.sr_var = tk.BooleanVar(value=True)
        self.head_var = tk.BooleanVar(value=True)
        self.mode_var = tk.StringVar(value="cutout")  # "cutout" | "restore"
        self.color_var = tk.BooleanVar(value=False)
        self.default_out = {"cutout": self.root_dir / "resultados", "restore": self.root_dir / "restauradas"}
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll)
        self.after(500, self._tick)
        self._start_worker()

    # ---------- layout ----------
    def _build(self) -> None:
        pad = {"padx": 10, "pady": 4}

        modef = ttk.Frame(self)
        modef.pack(fill="x", padx=10, pady=(10, 0))
        ttk.Label(modef, text="¿Qué quieres hacer?", font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Radiobutton(modef, text="Quitar el fondo", value="cutout", variable=self.mode_var,
                        command=self._on_mode).pack(side="left", padx=10)
        ttk.Radiobutton(modef, text="Restaurar foto antigua", value="restore", variable=self.mode_var,
                        command=self._on_mode).pack(side="left")

        drop_text = ("Arrastra una foto aquí para quitarle el fondo\n(o haz clic para elegirla)"
                     if DND_FILES else "Haz clic aquí para elegir una foto")
        self.drop = tk.Label(self, text=drop_text, relief="groove", bd=2, height=4,
                             bg="#eef0fb", fg="#3a3f8f", font=("Segoe UI", 11), cursor="hand2")
        self.drop.pack(fill="x", padx=10, pady=(10, 4))
        self.drop.bind("<Button-1>", lambda _e: self._pick_file())
        if DND_FILES:
            self.drop.drop_target_register(DND_FILES)
            self.drop.dnd_bind("<<DropEnter>>", lambda _e: self.drop.configure(bg="#d6dbff"))
            self.drop.dnd_bind("<<DropLeave>>", lambda _e: self.drop.configure(bg="#eef0fb"))
            self.drop.dnd_bind("<<Drop>>", self._on_drop)

        frm = ttk.LabelFrame(self, text="Procesar una carpeta completa")
        frm.pack(fill="x", **pad)
        for row, (label, var) in enumerate((("Carpeta de entrada", self.in_var),
                                            ("Carpeta de salida", self.out_var))):
            ttk.Label(frm, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=4)
            ttk.Entry(frm, textvariable=var).grid(row=row, column=1, sticky="ew", padx=6)
            ttk.Button(frm, text="Buscar...", command=lambda v=var: self._pick_dir(v)).grid(row=row, column=2, padx=6)
        frm.columnconfigure(1, weight=1)

        self.opts = ttk.LabelFrame(self, text="Opciones")
        self.opts.pack(fill="x", **pad)
        self.cut_opts = ttk.Frame(self.opts)
        ttk.Checkbutton(self.cut_opts, text="Enderezar fotos acostadas", variable=self.orient_var).pack(side="left", padx=8, pady=4)
        ttk.Checkbutton(self.cut_opts, text="Mejorar resolución de fotos pequeñas", variable=self.sr_var).pack(side="left", padx=8)
        ttk.Checkbutton(self.cut_opts, text="Refinar cabezas (cabello, orejas)", variable=self.head_var).pack(side="left", padx=8)
        self.rest_opts = ttk.Frame(self.opts)
        ttk.Checkbutton(self.rest_opts, text="Colorear fotos en blanco y negro (los colores son inventados)",
                        variable=self.color_var).pack(side="left", padx=8, pady=4)
        ttk.Checkbutton(self.rest_opts, text="Mejorar resolución", variable=self.sr_var).pack(side="left", padx=8)
        self.cut_opts.pack(fill="x")

        btns = ttk.Frame(self)
        btns.pack(fill="x", **pad)
        self.start_btn = ttk.Button(btns, text="Procesar carpeta", command=self._start_folder)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(btns, text="Detener", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        ttk.Button(btns, text="Abrir carpeta de resultados", command=self._open_out).pack(side="right")
        self.compare_btn = ttk.Button(btns, text="Comparar antes / después", command=self._open_compare,
                                      state="disabled")
        self.compare_btn.pack(side="right", padx=6)

        prog = ttk.LabelFrame(self, text="Progreso")
        prog.pack(fill="x", **pad)
        self.status = ttk.Label(prog, text="Cargando modelos...", font=("Segoe UI", 10, "bold"))
        self.status.pack(anchor="w", padx=8, pady=(4, 0))
        self.detail = ttk.Label(prog, text="")
        self.detail.pack(anchor="w", padx=8)
        self.progress = ttk.Progressbar(prog, mode="indeterminate", maximum=BAR_MAX)
        self.progress.pack(fill="x", padx=8, pady=4)
        self.progress.start(15)
        times = ttk.Frame(prog)
        times.pack(fill="x", padx=8, pady=(0, 6))
        self.elapsed_lbl = ttk.Label(times, text="Tiempo transcurrido: --:--")
        self.elapsed_lbl.pack(side="left")
        self.eta_lbl = ttk.Label(times, text="Tiempo restante: --:--")
        self.eta_lbl.pack(side="right")

        logf = ttk.Frame(self)
        logf.pack(fill="both", expand=True, **pad)
        self.log = tk.Text(logf, height=8, state="disabled", wrap="none", font=("Consolas", 9))
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # ---------- worker ----------
    def _start_worker(self) -> None:
        if not (self.python.exists() and self.script.exists()):
            self.progress.stop()
            self.status.configure(text="No se encontró el programa")
            messagebox.showerror(APP, f"No se encontró .venv o remove_bg.py en:\n{self.root_dir}\n\n"
                                      "El .exe debe estar dentro de la carpeta del proyecto.")
            return
        self.ready = False
        self.load_start = time.perf_counter()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self.worker = subprocess.Popen(
            [str(self.python), "-u", str(self.script), "--serve"],
            cwd=self.root_dir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW)
        self.progress.configure(mode="indeterminate")
        self.progress.start(15)
        self.status.configure(text="Cargando modelos (solo una vez al abrir)...")
        self._append("--- Cargando modelos ---")
        threading.Thread(target=self._reader, args=(self.worker,), daemon=True).start()

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("@@"):
                self.events.put(json.loads(line[2:]))
            elif line and not line.startswith("  ") and "warn" not in line.lower():
                self.events.put({"event": "log", "text": line})
        proc.wait()
        self.events.put({"event": "exit", "code": proc.returncode, "proc": proc})

    def _send_next(self) -> None:
        if not self.pending:
            self._batch_finished()
            return
        self.current = self.pending.pop(0)
        self.photo_start = time.perf_counter()
        self.photo_frac = 0.0
        self.stage = "detect" if self.mode_var.get() == "restore" else ("orient" if self.orient_var.get() else "seg")
        if self.mode_var.get() == "restore":
            job = {"task": "restore", "path": str(self.current), "out": str(self.out_dir),
                   "color": self.color_var.get(), "sr": self.sr_var.get()}
        else:
            job = {"path": str(self.current), "out": str(self.out_dir), "auto_orient": self.orient_var.get(),
                   "sr": self.sr_var.get(), "head": self.head_var.get()}
        assert self.worker and self.worker.stdin
        self.worker.stdin.write(json.dumps(job) + "\n")
        self.worker.stdin.flush()

    # ---------- events ----------
    def _poll(self) -> None:
        try:
            while True:
                self._handle(self.events.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _handle(self, ev: dict) -> None:
        kind = ev["event"]
        if kind == "log":
            self._append(ev["text"])
        elif kind == "ready":
            self.ready = True
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)
            self._append(f"--- Modelos listos en {fmt_time(time.perf_counter() - self.load_start)} ---")
            if self.total:  # a photo was dropped while loading
                self._begin_batch()
            else:
                self.status.configure(text="Listo para empezar")
        elif kind == "progress":
            self.photo_frac = ev["frac"]
            self.stage = ev["stage"]
        elif kind == "done":
            self.done += 1
            self.done_secs.append(ev["secs"])
            self._append(f"✔ {Path(ev['path']).name} ({ev['secs']:.1f} s)")
            self.history.append({"path": ev["path"], "result": ev["result"], "rot": ev.get("rot", "none")})
            self.compare_btn.configure(state="normal")
            if self.single:
                self._open_compare()  # show the before/after right away
            self._send_next()
        elif kind == "error":
            self._append(f"✖ {Path(ev['path']).name}: {ev['msg']}")
            self._send_next()
        elif kind == "exit" and ev["proc"] is self.worker:
            self.worker = None
            self.ready = False
            self.progress.stop()
            if self.current or self.pending:
                self._append(f"--- El proceso se cerró inesperadamente (código {ev['code']}) ---")
                self.pending.clear()
                self.current = None
                self._set_idle("Error: el proceso se cerró. Se reiniciará al procesar otra foto.")
            else:
                self.status.configure(text="Modelos descargados. Se recargarán al procesar otra foto.")

    def _tick(self) -> None:
        """Refresh progress bar, timer and estimated time left twice per second."""
        if self.current and self.ready:
            now = time.perf_counter()
            photo_elapsed = now - self.photo_start
            overall = (self.done + self.photo_frac) / self.total
            self.progress.configure(value=overall * BAR_MAX)
            idx = self.done + 1
            self.status.configure(text=f"Foto {idx} de {self.total}: {self.current.name}")
            self.detail.configure(text=f"{STAGES.get(self.stage, '')}... {int(self.photo_frac * 100)}%")
            self.elapsed_lbl.configure(text=f"Tiempo transcurrido: {fmt_time(now - self.batch_start)}")
            # time per photo: average of finished photos, else extrapolate the current one
            if self.done_secs:
                per_photo = sum(self.done_secs) / len(self.done_secs)
            elif self.photo_frac > 0.05:
                per_photo = photo_elapsed / self.photo_frac
            else:
                per_photo = None
            if per_photo is None:
                self.eta_lbl.configure(text="Tiempo restante: calculando...")
            else:
                if self.photo_frac > 0.05:
                    current_left = photo_elapsed * (1 - self.photo_frac) / self.photo_frac
                else:
                    current_left = max(0.0, per_photo - photo_elapsed)
                left = current_left + per_photo * len(self.pending)
                self.eta_lbl.configure(text=f"Tiempo restante: ~{fmt_time(left)}")
        self.after(500, self._tick)

    # ---------- input ----------
    def _pick_dir(self, var: tk.StringVar) -> None:
        path = filedialog.askdirectory(initialdir=var.get() or str(self.root_dir))
        if path:
            var.set(path)

    def _pick_file(self) -> None:
        if self._busy():
            return
        path = filedialog.askopenfilename(
            initialdir=self.in_var.get() or str(self.root_dir), title="Elegir una foto",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.webp *.avif"), ("Todos los archivos", "*.*")])
        if path:
            self._start_single(Path(path))

    def _on_drop(self, event) -> str:
        self.drop.configure(bg="#eef0fb")
        files = [Path(f) for f in self.tk.splitlist(event.data)]
        images = [f for f in files if f.is_file() and f.suffix.lower() in EXTS]
        if not images:
            messagebox.showwarning(APP, "Suelta una imagen (jpg, png, webp o avif).")
        elif len(images) > 1:
            messagebox.showinfo(APP, "Suelta una sola foto. Para varias, usa «Procesar carpeta».")
        elif not self._busy():
            self._start_single(images[0])
        return event.action

    def _busy(self) -> bool:
        if self.current or self.pending:
            messagebox.showinfo(APP, "Espera a que termine el proceso actual.")
            return True
        return False

    # ---------- batches ----------
    def _start_single(self, photo: Path) -> None:
        out_dir = Path(self.out_var.get())
        result = out_dir / self._result_name(photo)
        if result.exists() and not messagebox.askyesno(
                APP, f"Ya existe «{result.name}» en la carpeta de salida y se va a reemplazar.\n\n¿Continuar?"):
            return
        self._queue([photo], out_dir, single=True, header=f"--- Procesando {photo.name} ---")

    def _start_folder(self) -> None:
        in_dir, out_dir = Path(self.in_var.get()), Path(self.out_var.get())
        if not in_dir.is_dir():
            messagebox.showerror(APP, "La carpeta de entrada no existe.")
            return
        photos = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in EXTS)
        if not photos:
            messagebox.showwarning(APP, "La carpeta de entrada no tiene imágenes (jpg, png, webp, avif).")
            return
        existing = sum((out_dir / self._result_name(p)).exists() for p in photos)
        if existing and not messagebox.askyesno(
                APP, f"{existing} resultado(s) ya existen en la carpeta de salida y se van a reemplazar.\n"
                     "Los demás archivos no se modifican.\n\n¿Continuar?"):
            return
        self._queue(photos, out_dir, single=False, header=f"--- Procesando {len(photos)} imagen(es) ---")

    def _queue(self, photos: list[Path], out_dir: Path, single: bool, header: str) -> None:
        self.pending = list(photos)
        self.total, self.done, self.done_secs = len(photos), 0, []
        self.single, self.out_dir = single, out_dir
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._append(header)
        if self.worker is None:
            self._start_worker()
        if self.ready:
            self._begin_batch()
        else:
            self.status.configure(text="Esperando a que terminen de cargar los modelos...")

    def _begin_batch(self) -> None:
        self.batch_start = time.perf_counter()
        self.progress.configure(mode="determinate", value=0)
        self._send_next()

    def _batch_finished(self) -> None:
        stopped = self.done < self.total
        elapsed = fmt_time(time.perf_counter() - self.batch_start)
        self.current = None
        self.progress.configure(value=BAR_MAX if not stopped else self.progress["value"])
        msg = (f"Detenido: {self.done} de {self.total} foto(s) en {elapsed}" if stopped
               else f"Terminado: {self.done} foto(s) en {elapsed}")
        self._append(f"--- {msg} ---")
        self._set_idle(msg)

    def _set_idle(self, msg: str) -> None:
        self.status.configure(text=msg)
        self.detail.configure(text="")
        self.eta_lbl.configure(text="Tiempo restante: --:--")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.total = 0

    def _stop(self) -> None:
        self.pending.clear()  # total is kept so the summary says "x de y"
        self.stop_btn.configure(state="disabled")
        self.detail.configure(text="Deteniendo: se termina la foto actual y no se procesan más...")

    # ---------- misc ----------
    def _result_name(self, photo: Path) -> str:
        suffix = RESTORE_SUFFIX if self.mode_var.get() == "restore" else ""
        return f"{photo.stem}{suffix}.png"

    def _on_mode(self) -> None:
        restore = self.mode_var.get() == "restore"
        (self.cut_opts if restore else self.rest_opts).pack_forget()
        (self.rest_opts if restore else self.cut_opts).pack(fill="x")
        # switch the output folder only if the user kept the default one
        if Path(self.out_var.get()) in self.default_out.values():
            self.out_var.set(str(self.default_out["restore" if restore else "cutout"]))
        verb = "restaurarla" if restore else "quitarle el fondo"
        if DND_FILES:
            self.drop.configure(text=f"Arrastra una foto aquí para {verb}\n(o haz clic para elegirla)")

    def _append(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _open_compare(self) -> None:
        if not self.history:
            return
        last = len(self.history) - 1
        if self.viewer and self.viewer.winfo_exists():
            self.viewer.show(last)
        else:
            self.viewer = Compare(self, self.history, last)

    def _open_out(self) -> None:
        out = Path(self.out_var.get())
        out.mkdir(parents=True, exist_ok=True)
        os.startfile(out)

    def _on_close(self) -> None:
        if (self.current or self.pending) and not messagebox.askyesno(
                APP, "Hay un proceso en curso. ¿Detenerlo y salir?"):
            return
        if self.worker:
            # the venv python.exe is a launcher with a child process: kill the whole tree
            # so the GPU memory held by the models is freed (/T = children too)
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.worker.pid)],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
