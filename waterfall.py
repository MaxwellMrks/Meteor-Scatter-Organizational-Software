"""
waterfall.py  -  detailed, zoomable waterfall viewer for long WAV recordings (hours).

    pip install numpy matplotlib sounddevice

VIEW (interactive):
    python waterfall.py night.wav
    python waterfall.py night.wav --start "2026-11-27 22:00"      (clock-time labels)

  Top strip  = the whole recording (overview). CLICK it to jump there.
  Main panel = full detail of the current stretch. It is recomputed every time
               you zoom or pan, so detail is never lost.

  Mouse:   use the magnifier button in the toolbar to drag a box -> zooms time AND frequency
           click in the main panel -> sets the play cursor (white line)
  Keys:    right / left    move forward / back half a screen
           up / down       zoom out / in (time)
           space           play 5 s of audio from the cursor   (esc = stop)
           [  ]            coarser / finer frequency detail (FFT size)
           m               toggle MAX-hold / average  (max keeps 0.1 s pings visible
                           even when zoomed out to hours)
           1               full band 0-3.5 kHz      2  pilot zoom 1150-1600 Hz
           c  / v          lower / raise contrast floor
           s               save the current view as PNG
           k  / K          next / previous colour palette
           e               MARK an event at the cursor (click the spot first)
           n  / p          jump to next / previous mark
           d               delete the mark nearest the cursor
  Marks are saved in  night.wav.marks.csv  (open it in Excel to add notes in the
  'note' column) and appear as arrows on the whole-night bar every time you open
  the file. They are also drawn on --poster and --export images.

EXPORT (full-detail images of the whole file, one per N minutes):
    python waterfall.py night.wav --export --minutes 5 --fmin 0 --fmax 3500
    python waterfall.py night.wav --export --minutes 5 --fmin 1150 --fmax 1600

WHOLE NIGHT IN ONE IMAGE (poster: one row per hour, 1 pixel = 1 second, max-hold):
    python waterfall.py night.wav --poster --fmin 1150 --fmax 1600
    python waterfall.py night.wav --poster --fmin 0 --fmax 3500 --row-hours 1

COLOURS:  --cmap NAME   (or press k in the viewer)
    speclab (Spectrum Lab style), magma, inferno, plasma, viridis, turbo, jet, hot,
    gray, gray_r (black on white), bone, cubehelix, ocean
"""
import argparse, os, struct, datetime as dt
import numpy as np

# ---------------- WAV access without loading the file into memory ----------------
def open_wav(path):
    with open(path, "rb") as fh:
        if fh.read(4) != b"RIFF": raise SystemExit("Not a WAV file")
        fh.read(4); fh.read(4)
        fmt = None
        while True:
            hdr = fh.read(8)
            if len(hdr) < 8: raise SystemExit("No data chunk found")
            cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if cid == b"fmt ":
                d = fh.read(size)
                code, ch, fs, _, _, bits = struct.unpack("<HHIIHH", d[:16])
                if code == 0xFFFE and size >= 26: code = struct.unpack("<H", d[24:26])[0]
                fmt = (code, ch, fs, bits)
            elif cid == b"data":
                off = fh.tell(); break
            else:
                fh.seek(size + (size & 1), 1)
    code, ch, fs, bits = fmt
    if code == 1 and bits == 16:   dtype, scale = np.int16, 32768.0
    elif code == 1 and bits == 32: dtype, scale = np.int32, 2.0**31
    elif code == 3 and bits == 32: dtype, scale = np.float32, 1.0
    else: raise SystemExit(f"Unsupported WAV ({bits}-bit, format {code}). In Audacity export as 16-bit PCM.")
    n = (os.path.getsize(path) - off) // (np.dtype(dtype).itemsize * ch)
    mm = np.memmap(path, dtype=dtype, mode="r", offset=off, shape=(n, ch))
    return mm, fs, scale

def samples(mm, scale, i0, i1):
    i0, i1 = max(0, int(i0)), min(len(mm), int(i1))
    return mm[i0:i1, 0].astype(np.float32) / scale

# ---------------- spectrogram of any stretch, pooled to ~ncol columns ----------------
def compute(mm, fs, scale, t0, t1, nfft, fmin, fmax, ncol=1600, mode="max"):
    i0, i1 = int(t0 * fs), int(t1 * fs)
    hop = int(max(nfft // 16, min(nfft // 2, (i1 - i0) // ncol)))   # more overlap when zoomed in
    nfr = max(1, (i1 - i0 - nfft) // hop + 1)
    pool = max(1, int(np.ceil(nfr / ncol)))
    f = np.fft.rfftfreq(nfft, 1 / fs); fm = (f >= fmin) & (f <= fmax)
    win = np.hanning(nfft).astype(np.float32)
    cols, times = [], []
    chunk = pool * max(1, 4000 // pool)                # frames per batch (memory-safe)
    for c0 in range(0, nfr, chunk):
        c1 = min(nfr, c0 + chunk)
        s = i0 + c0 * hop
        x = samples(mm, scale, s, s + (c1 - c0 - 1) * hop + nfft)
        k = (len(x) - nfft) // hop + 1
        if k <= 0: break
        idx = np.arange(nfft)[None, :] + hop * np.arange(k)[:, None]
        P = (np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2)[:, fm] + 1e-20
        g = (k // pool) * pool
        if g == 0: g, p = k, k
        else: p = pool
        Pg = P[:g].reshape(-1, p, P.shape[1])
        cols.append(Pg.max(1) if mode == "max" else Pg.mean(1))
        times.append((s + (np.arange(Pg.shape[0]) * p + p / 2) * hop + nfft / 2) / fs)
    D = 10 * np.log10(np.vstack(cols)).T
    return f[fm], np.concatenate(times), D

# ---------------- main ----------------
ap = argparse.ArgumentParser()
ap.add_argument("wav")
ap.add_argument("--start", help='clock time recording began, "YYYY-MM-DD HH:MM"')
ap.add_argument("--export", action="store_true")
ap.add_argument("--poster", action="store_true", help="whole recording in one image, one row per hour")
ap.add_argument("--row-hours", type=float, default=1.0, help="hours per poster row")
ap.add_argument("--sec-per-px", type=float, default=1.0, help="poster time resolution")
ap.add_argument("--minutes", type=float, default=5)
ap.add_argument("--fmin", type=float, default=0)
ap.add_argument("--fmax", type=float, default=3500)
ap.add_argument("--nfft", type=int, default=0, help="FFT size (default ~2.7 Hz detail)")
ap.add_argument("--cmap", default="magma", help="colour palette (see list at top of file)")
a = ap.parse_args()

mm, FS, SCALE = open_wav(a.wav)
DUR = len(mm) / FS
NFFT = a.nfft or int(2 ** round(np.log2(FS / 2.7)))
T0 = dt.datetime.strptime(a.start, "%Y-%m-%d %H:%M") if a.start else None
def clock(sec, full=True):
    if T0: s = (T0 + dt.timedelta(seconds=float(sec))).strftime("%H:%M:%S")
    else:
        s = int(round(sec)); s = f"{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}"
    return s if full else s[:5]
print(f"{a.wav}: {FS} Hz, {DUR/3600:.2f} h, FFT {NFFT} -> {FS/NFFT:.2f} Hz per bin")

# ---------------- event marks (saved next to the WAV) ----------------
import csv
MARKS_PATH = a.wav + ".marks.csv"
def load_marks():
    m = []
    if os.path.exists(MARKS_PATH):
        with open(MARKS_PATH, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try: m.append(dict(t=float(r["seconds"]), f=float(r.get("freq_hz") or 0), note=r.get("note", "") or ""))
                except Exception: pass
    return sorted(m, key=lambda d: d["t"])
def save_marks(m):
    with open(MARKS_PATH, "w", newline="", encoding="utf-8") as fh:
        w_ = csv.writer(fh); w_.writerow(["n", "seconds", "time", "freq_hz", "note"])
        for i, d in enumerate(sorted(m, key=lambda d: d["t"])):
            w_.writerow([i + 1, f"{d['t']:.2f}", clock(d["t"]), f"{d['f']:.1f}", d["note"]])
MARKS = load_marks()
if MARKS: print(f"Loaded {len(MARKS)} marks from {os.path.basename(MARKS_PATH)}")
def mark_label(i, d): return f"{i+1}" + (f" {d['note']}" if d["note"] else "")

import matplotlib
if a.export or a.poster: matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
SPECLAB = LinearSegmentedColormap.from_list("speclab",
    ["#000000", "#000060", "#0000ff", "#8000ff", "#ff0080", "#ff4000", "#ffc000", "#ffff80", "#ffffff"])
PALETTES = ["speclab", "magma", "inferno", "plasma", "viridis", "turbo", "jet", "hot",
            "gray", "gray_r", "bone", "cubehelix", "ocean"]
def cmap_of(name):
    if name == "speclab": return SPECLAB
    try: return plt.get_cmap(name)
    except Exception: raise SystemExit(f"Unknown colour palette '{name}'. Try: {', '.join(PALETTES)}")
CMAP = cmap_of(a.cmap)

if a.poster:
    row = a.row_hours * 3600; nrow = int(np.ceil(DUR / row)); ncol = int(round(row / a.sec_per_px))
    rows = []
    for r in range(nrow):
        t0, t1 = r * row, min(DUR, (r + 1) * row)
        f, t, D = compute(mm, FS, SCALE, t0, t1, NFFT, a.fmin, a.fmax,
                          ncol=max(1, int(round((t1 - t0) / a.sec_per_px))), mode="max")
        if len(f) > 450:                                   # keep rows a sensible height
            k = int(np.ceil(len(f) / 450)); g = (len(f) // k) * k
            D = D[:g].reshape(-1, k, D.shape[1]).max(1); f = f[:g].reshape(-1, k).mean(1)
        rows.append((t0, t1, f, t, D.astype(np.float32)))
        print(f"\r  row {r+1}/{nrow}", end="")
    allD = np.concatenate([d[4].ravel() for d in rows])
    lo, hi = np.percentile(allD, 30), np.percentile(allD, 99.9)
    nb = len(rows[0][2]); row_in = max(1.6, nb / 100 + 0.6)
    fig, axs = plt.subplots(nrow, 1, figsize=(ncol / 100 + 1.5, row_in * nrow + 0.8), squeeze=False)
    for (t0, t1, f, t, D), ax in zip(rows, axs[:, 0]):
        ax.imshow(D, aspect="auto", origin="lower", cmap=CMAP, vmin=lo, vmax=hi, interpolation="nearest",
                  extent=[t[0], t[-1], f[0], f[-1]])
        ax.set_xlim(t0, t0 + row)
        for i, d in enumerate(MARKS):
            if t0 <= d["t"] < t1:
                ax.plot(d["t"], f[-1], "v", color="cyan", ms=10, clip_on=False, mec="k")
                ax.annotate(mark_label(i, d), (d["t"], f[-1]), (3, 6), textcoords="offset points", color="k", fontsize=9,
                            annotation_clip=False)
        ax.set_xticks(np.arange(t0, t0 + row + 1, 300))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: clock(v, False)))
        ax.tick_params(labelsize=8)
        ax.text(0.002, 0.93, clock(t0, False), transform=ax.transAxes, color="w", fontsize=12, va="top",
                fontweight="bold", bbox=dict(facecolor="black", alpha=0.6, pad=2, edgecolor="none"))
        ax.set_yticks([f[0], (f[0] + f[-1]) / 2, f[-1]])
        ax.set_yticklabels([f"{v:.0f}" for v in (f[0], (f[0] + f[-1]) / 2, f[-1])], fontsize=7)
    fig.suptitle(f"{os.path.basename(a.wav)}  -  whole recording, one row per {a.row_hours:g} h, "
                 f"{a.sec_per_px:g} s per pixel, {a.fmin:.0f}-{a.fmax:.0f} Hz, max-hold", x=0.01, ha="left", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    name = os.path.splitext(a.wav)[0] + f"_poster_{int(a.fmin)}-{int(a.fmax)}Hz.png"
    plt.savefig(name, dpi=100); print("\nSaved", os.path.abspath(name)); raise SystemExit

if a.export:
    out = os.path.splitext(a.wav)[0] + f"_waterfall_{int(a.fmin)}-{int(a.fmax)}Hz"
    os.makedirs(out, exist_ok=True)
    step = a.minutes * 60; n = int(np.ceil(DUR / step))
    for i in range(n):
        t0, t1 = i * step, min(DUR, (i + 1) * step)
        f, t, D = compute(mm, FS, SCALE, t0, t1, NFFT, a.fmin, a.fmax, ncol=3000, mode="max")
        lo, hi = np.percentile(D, 30), np.percentile(D, 99.9)
        h = max(6, min(16, len(f) / 120))
        fig, ax = plt.subplots(figsize=(30, h))
        ax.imshow(D, aspect="auto", origin="lower", cmap=CMAP, vmin=lo, vmax=hi,
                  extent=[t[0], t[-1], f[0], f[-1]], interpolation="nearest")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: clock(v)))
        for j, d in enumerate(MARKS):
            if t0 <= d["t"] < t1:
                ax.axvline(d["t"], color="cyan", ls="--", lw=0.8)
                ax.annotate(mark_label(j, d), (d["t"], f[-1]), (3, -12), textcoords="offset points", color="cyan", fontsize=10)
        ax.set_xticks(np.arange(np.ceil(t0 / 15) * 15, t1, 15))
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
        ax.set_ylabel("audio Hz"); ax.set_title(f"{os.path.basename(a.wav)}   {clock(t0)} - {clock(t1)}   "
                                                f"({FS/NFFT:.1f} Hz detail, max-hold)", loc="left")
        plt.tight_layout(); name = f"{i:04d}_{clock(t0).replace(':','-')}.png"
        plt.savefig(os.path.join(out, name), dpi=100); plt.close(fig)
        print(f"\r  {i+1}/{n} images", end="")
    print("\nSaved to", os.path.abspath(out)); raise SystemExit

# ---------------- interactive viewer ----------------
try:
    import sounddevice as sd
except Exception:
    sd = None
st = dict(t0=0.0, span=min(60.0, DUR), fmin=a.fmin, fmax=min(a.fmax, FS / 2), nfft=NFFT,
          mode="max", cursor=0.0, cursor_f=0.0, floor_pct=30, busy=False,
          pal=PALETTES.index(a.cmap) if a.cmap in PALETTES else 0)

print("Building overview of the whole file...")
ov_f, ov_t, ov = compute(mm, FS, SCALE, 0, DUR, NFFT, 0, min(3500, FS / 2), ncol=2000, mode="mean")

fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 5], hspace=0.25)
axo = fig.add_subplot(gs[0]); ax = fig.add_subplot(gs[1])
ov_img = axo.imshow(ov, aspect="auto", origin="lower", cmap=CMAP, extent=[0, DUR, ov_f[0], ov_f[-1]],
           vmin=np.percentile(ov, 10), vmax=np.percentile(ov, 99.8))
axo.set_yticks([]); axo.set_title("Whole recording - click to jump", loc="left", fontsize=9)
axo.xaxis.set_major_formatter(FuncFormatter(lambda v, _: clock(v, False)))
box = axo.axvspan(0, st["span"], color="cyan", alpha=0.3)
img = None; cur_line = None; mark_artists = []

def draw_marks():
    for art in mark_artists: art.remove()
    mark_artists.clear()
    top = ov_f[-1]
    for i, d in enumerate(MARKS):
        mark_artists.extend(axo.plot(d["t"], top, "v", color="cyan", ms=9, mec="k", clip_on=False, zorder=5))
        if st["t0"] <= d["t"] <= st["t0"] + st["span"]:
            mark_artists.append(ax.axvline(d["t"], color="cyan", ls="--", lw=0.9))
            if d["f"] > 0: mark_artists.extend(ax.plot(d["t"], d["f"], "o", mfc="none", mec="cyan", ms=14, mew=1.5))
            mark_artists.append(ax.annotate(mark_label(i, d), (d["t"], 1), (4, -14), xycoords=("data", "axes fraction"),
                                            textcoords="offset points", color="cyan", fontsize=10, fontweight="bold"))

def render():
    global img, cur_line
    if st["busy"]: return
    st["busy"] = True
    t0, t1 = st["t0"], min(DUR, st["t0"] + st["span"])
    f, t, D = compute(mm, FS, SCALE, t0, t1, st["nfft"], st["fmin"], st["fmax"], ncol=1600, mode=st["mode"])
    lo, hi = np.percentile(D, st["floor_pct"]), np.percentile(D, 99.9)
    ext = [t[0], t[-1], f[0], f[-1]]
    if img is None:
        img = ax.imshow(D, aspect="auto", origin="lower", cmap=CMAP, vmin=lo, vmax=hi, extent=ext,
                        interpolation="nearest")
        ax.set_ylabel("audio Hz")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: clock(v)))
        cur_line = ax.axvline(st["cursor"], color="w", lw=0.8)
    else:
        img.set_data(D); img.set_extent(ext); img.set_clim(lo, hi)
    ax.set_xlim(t0, t1); ax.set_ylim(st["fmin"], st["fmax"])
    cur_line.set_xdata([st["cursor"]] * 2)
    draw_marks()
    if hasattr(box, "set_width"): box.set_x(t0); box.set_width(t1 - t0)      # newer matplotlib
    else: box.set_xy([[t0, 0], [t0, 1], [t1, 1], [t1, 0], [t0, 0]])           # older matplotlib
    ax.set_title(f"{clock(t0)} - {clock(t1)}   span {st['span']:.1f} s   detail {FS/st['nfft']:.2f} Hz   "
                 f"{'MAX-hold' if st['mode']=='max' else 'average'}   colours: {img.get_cmap().name}   marks: {len(MARKS)}   (keys: arrows space [ ] m 1 2 c v k  e=mark n/p=next/prev d=delete  s=save)",
                 loc="left", fontsize=9)
    fig.canvas.draw_idle(); st["busy"] = False

def on_lims(_axis):
    if st["busy"]: return
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    if abs(x0 - st["t0"]) > 1e-3 or abs((x1 - x0) - st["span"]) > 1e-3 or abs(y0 - st["fmin"]) > 0.5 or abs(y1 - st["fmax"]) > 0.5:
        st.update(t0=max(0, x0), span=max(0.5, x1 - x0), fmin=max(0, y0), fmax=min(FS / 2, y1))
        timer.stop(); timer.start()
timer = fig.canvas.new_timer(interval=250); timer.single_shot = True; timer.add_callback(render)
ax.callbacks.connect("xlim_changed", on_lims); ax.callbacks.connect("ylim_changed", on_lims)

def on_click(ev):
    if ev.inaxes is axo and ev.xdata is not None:
        st["t0"] = max(0, min(DUR - st["span"], ev.xdata - st["span"] / 2)); st["cursor"] = ev.xdata; st["cursor_f"] = 0.0; render()
    elif ev.inaxes is ax and ev.xdata is not None and (fig.canvas.toolbar is None or fig.canvas.toolbar.mode == ""):
        st["cursor"] = ev.xdata; st["cursor_f"] = ev.ydata or 0.0
        cur_line.set_xdata([ev.xdata] * 2); fig.canvas.draw_idle()

def on_key(ev):
    k = ev.key
    if k == "right": st["t0"] = min(DUR - st["span"], st["t0"] + st["span"] / 2)
    elif k == "left": st["t0"] = max(0, st["t0"] - st["span"] / 2)
    elif k == "up":
        c = st["t0"] + st["span"] / 2; st["span"] = min(DUR, st["span"] * 2); st["t0"] = max(0, min(DUR - st["span"], c - st["span"] / 2))
    elif k == "down":
        c = st["t0"] + st["span"] / 2; st["span"] = max(0.5, st["span"] / 2); st["t0"] = max(0, c - st["span"] / 2)
    elif k == "]": st["nfft"] = min(65536, st["nfft"] * 2)
    elif k == "[": st["nfft"] = max(256, st["nfft"] // 2)
    elif k == "m": st["mode"] = "mean" if st["mode"] == "max" else "max"
    elif k == "1": st["fmin"], st["fmax"] = 0, min(3500, FS / 2)
    elif k == "2": st["fmin"], st["fmax"] = 1150, 1600
    elif k == "c": st["floor_pct"] = max(0, st["floor_pct"] - 10)
    elif k == "v": st["floor_pct"] = min(95, st["floor_pct"] + 10)
    elif k == "e":
        MARKS.append(dict(t=st["cursor"], f=st["cursor_f"], note="")); MARKS.sort(key=lambda d: d["t"]); save_marks(MARKS)
        print(f"marked {clock(st['cursor'])}  {st['cursor_f']:.1f} Hz  -> {os.path.basename(MARKS_PATH)}")
    elif k == "d":
        if not MARKS: return
        j = int(np.argmin([abs(d["t"] - st["cursor"]) for d in MARKS]))
        if abs(MARKS[j]["t"] - st["cursor"]) > max(1.0, 0.05 * st["span"]): print("no mark near the cursor"); return
        print("deleted mark at", clock(MARKS.pop(j)["t"])); save_marks(MARKS)
    elif k in ("n", "p"):
        if not MARKS: print("no marks yet"); return
        ts = [d["t"] for d in MARKS]
        nxt = [t for t in ts if t > st["cursor"] + 0.01] if k == "n" else [t for t in ts if t < st["cursor"] - 0.01]
        if not nxt: print("no more marks that way"); return
        tm = nxt[0] if k == "n" else nxt[-1]
        st["cursor"] = tm; st["t0"] = max(0, min(DUR - st["span"], tm - st["span"] / 2))
    elif k in ("k", "K"):
        st["pal"] = (st["pal"] + (1 if k == "k" else -1)) % len(PALETTES)
        cm = cmap_of(PALETTES[st["pal"]]); img.set_cmap(cm); ov_img.set_cmap(cm)
    elif k == "s":
        name = f"view_{clock(st['t0']).replace(':','-')}.png"; fig.savefig(name, dpi=130); print("saved", name); return
    elif k == " ":
        if sd is None: print("pip install sounddevice  to play audio"); return
        y = samples(mm, SCALE, st["cursor"] * FS, (st["cursor"] + 5) * FS)
        sd.play(y / max(1e-6, np.abs(y).max()) * 0.8, FS); return
    elif k == "escape":
        if sd: sd.stop()
        return
    else: return
    render()

fig.canvas.mpl_connect("button_press_event", on_click)
fig.canvas.mpl_connect("key_press_event", on_key)
for k in ("left", "right", "s", "c", "v", "k", "K", "p", "e", "n", "d"):           # free these keys from matplotlib defaults
    for name, keys in plt.rcParams.items():
        if name.startswith("keymap.") and k in keys: keys.remove(k)
render(); plt.show()
