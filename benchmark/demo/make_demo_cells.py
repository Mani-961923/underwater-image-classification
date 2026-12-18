# make_demo_cells.py - builds the two one-line Kaggle cells of the benchmark demo.
#   cells/demo_prep_1line.py : CPU, one-time (~1.5-2 h): refit the 6 probes, gallery -> /kaggle/working/demo
#   cells/demo_app_1line.py  : interactive (CPU is enough, Internet ON): pip install gradio, launch with a public link
import os, zlib, base64
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f"{HERE}/cells", exist_ok=True)
def rd(n):  # this folder first, then ../gradcam and ../train (shared code is kept once in the repo)
    for d in (HERE, f"{HERE}/../gradcam", f"{HERE}/../train"):
        if os.path.exists(f"{d}/{n}"):
            return open(f"{d}/{n}").read()
    raise FileNotFoundError(n)

def build(name, files, body):
    src = f'''# ===== benchmark demo: {name} - written by make_demo_cells.py =====
import os, sys, time, subprocess
W = os.environ.get("DEMO_WORK", "/kaggle/working/demo_code"); os.makedirs(W, exist_ok=True); t_start = time.time()
for _n, _s in {files!r}.items():
    open(f"{{W}}/{{_n}}", "w").write(_s)
{body}'''
    open(f"{HERE}/cells/demo_{name}_src.py", "w").write(src)
    cell = "import zlib,base64;exec(zlib.decompress(base64.b64decode('" + base64.b64encode(zlib.compress(src.encode(), 9)).decode() + "')).decode())"
    open(f"{HERE}/cells/demo_{name}_1line.py", "w").write(cell); print(f"cells/demo_{name}_1line.py: {len(cell)} chars")

build("prep", {"train.py": rd("train.py"), "gradcam_core.py": rd("gradcam_core.py"), "demo_prep.py": rd("demo_prep.py")}, '''
r = subprocess.run([sys.executable, f"{W}/demo_prep.py", "--out", os.environ.get("DEMO_OUT", "/kaggle/working/demo")]
                   + os.environ.get("DEMO_TEST_ARGS", "").split(), capture_output=True, text=True)
print("\\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l)[-6000:])
print(f"DEMO_PREP rc={r.returncode} | wall {(time.time()-t_start)/60:.1f} min", flush=True)
''')

build("app", {"gradcam_core.py": rd("gradcam_core.py"), "demo_core.py": rd("demo_core.py"), "demo_app.py": rd("demo_app.py")}, '''
# Gradio is installed into its own folder (never into Kaggle's environment: upgrading Kaggle's packages inside a running
# notebook can kill the session) and the app runs as a separate process that sees that folder first.
LIB = os.environ.get("DEMO_LIB", "/kaggle/tmp/gradio_lib")
env = dict(os.environ, HF_HUB_DISABLE_XET="1", PYTHONUNBUFFERED="1",
           PYTHONPATH=os.pathsep.join([LIB, W, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
import threading as _th, queue as _qu
def _run(cmd, env_, beat, label, keep=lambda l: True, limit=None):
    """Run cmd, stream its output live and print a heartbeat line whenever it is silent for `beat` seconds
    (a cell that stays silent for minutes has been ending the Kaggle session)."""
    t0 = time.time(); q = _qu.Queue()
    pr = subprocess.Popen(cmd, cwd=W, env=env_, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    def _rd():
        for ln in pr.stdout: q.put(ln)
        q.put(None)
    _th.Thread(target=_rd, daemon=True).start()
    try:
        while True:
            try:
                ln = q.get(timeout=beat)
            except _qu.Empty:
                if limit and time.time() - t0 > limit:
                    print(f"time limit reached ({limit/3600:.1f} h) - stopping", flush=True); break
                print(f"[{time.time()-t0:5.0f}s] {label} ...", flush=True); continue
            if ln is None:
                break
            if keep(ln):
                print(ln, end="", flush=True)
    finally:
        if pr.poll() is None:
            pr.terminate()
    return pr.wait()
if not os.environ.get("DEMO_SKIP_PIP") and not os.path.exists(f"{LIB}/gradio/__init__.py"):
    print("installing gradio into a separate folder (about 1-3 min) ...", flush=True)
    rc = _run([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "--target", LIB, "gradio"], os.environ, 10,
              "still installing gradio", keep=lambda l: l.startswith(("Successfully", "ERROR", "error")) or "Downloading" in l)
    print("gradio installed" if rc == 0 else "pip failed (see the lines above)", flush=True)
    if rc != 0:
        raise SystemExit("gradio install failed - send the lines above")
    import glob as _g, shutil as _sh          # use Kaggle's own numpy / pandas / Pillow (built for its torch and OpenCV)
    for _p in [q for pat in ("numpy*", "pandas*", "PIL", "pillow*") for q in _g.glob(f"{LIB}/{pat}")]:
        _sh.rmtree(_p) if os.path.isdir(_p) else os.remove(_p)
if not os.environ.get("TRAIN_NO_PRETRAINED"):
    # Download the DINOv3 weights with Kaggle's own packages (as in the prep run); the newer Hugging Face libraries
    # that come with gradio crashed the session while downloading. The app then loads them from the local cache, offline.
    print("downloading the DINOv3 weights with Kaggle's own libraries (about 30-60 s) ...", flush=True)
    rc = _run([sys.executable, "-c", "import timm; timm.create_model('vit_base_patch16_dinov3.lvd1689m', "
               "pretrained=True, num_classes=0); print('weights cached')"], dict(os.environ, HF_HUB_DISABLE_XET="1"), 10,
              "still downloading the weights", keep=lambda l: "Warning" not in l)
    if rc != 0:
        raise SystemExit("weights download failed - send the lines above")
    env["HF_HUB_OFFLINE"] = "1"
# In a saved version (Save Version -> Save & Run All) the app serves for DEMO_HOURS (default 2) and then ends the run;
# in an interactive session it serves until the cell is stopped.
_batch = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "") == "Batch"
_limit = float(os.environ.get("DEMO_HOURS", "2")) * 3600 if _batch else None
rc = _run([sys.executable, "-u", f"{W}/demo_app.py"], env, 60,
          "app running - open the gradio.live link above" + (" (it stays up for %.1f h)" % (_limit / 3600) if _limit else "; stop the cell to end"),
          keep=lambda l: "Warning" not in l, limit=_limit)
print(f"app stopped (exit code {rc})", flush=True)
''')

build("weights", {"save_weights.py": rd("save_weights.py")}, '''
r = subprocess.run([sys.executable, f"{W}/save_weights.py"], capture_output=True, text=True)
print("\\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l)[-3000:])
print(f"DEMO_WEIGHTS rc={r.returncode} | wall {(time.time()-t_start)/60:.1f} min", flush=True)
''')
