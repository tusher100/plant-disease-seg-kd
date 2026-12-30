r"""Paper 2 phone benchmark, one click (via phone_bench.bat).
Needs: Android phone on USB with USB debugging ON (accept the "Allow USB debugging?" prompt on the phone).
Steps (all automatic, logged to phone_log.txt):
 1. finds adb (Android SDK platform-tools) and the phone
 2. makes a separate Python env for TFLite conversion (first run only, ~10 min, needs internet) - your cropai env is not touched
 3. converts the ONNX models in this folder to TFLite: float32, float16, dynamic-range INT8, full INT8
 4. downloads Google's official TFLite benchmark_model for Android, pushes it and the models to the phone
 5. times each model on the phone (CPU 4 threads; GPU delegate too), writes phone_latency.json
"""
import json, os, re, shutil, subprocess, sys, urllib.request, glob

D = os.path.join(os.environ.get("P2_WORK", "work"), "p2_extras")
ENV = os.environ.get("TFLITE_ENV", "")
MODELS = {"student": "student_mobile.onnx"}
BENCH_URL = "https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model"
PKGS = ["onnx==1.17.0", "onnxruntime==1.20.1", "onnxsim==0.4.36", "simple_onnx_processing_tools", "sne4onnx>=1.0.13",
        "sng4onnx>=1.0.4", "tensorflow==2.19.0", "tf-keras==2.19.0", "protobuf==3.20.3", "h5py==3.11.0", "psutil==5.9.5",
        "ml_dtypes==0.5.1", "flatbuffers>=23.5.26", "ai-edge-litert", "onnx-graphsurgeon", "onnx2tf"]


def run(cmd, timeout=3600, check=False):
    print(">", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    print(out[-3000:], flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f"FAILED: {cmd}")
    return out


def find_adb():
    for p in [os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"),
              shutil.which("adb") or ""]:
        if p and os.path.exists(p):
            return p
    raise SystemExit("adb not found. Install Android SDK platform-tools (Android Studio > SDK Manager).")


adb = find_adb(); print("adb:", adb)
out = run([adb, "devices"])
devs = [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]
if not devs:
    raise SystemExit("No phone found. Plug in USB, turn on USB debugging, accept 'Allow USB debugging?' on the phone, run again.")
model = run([adb, "shell", "getprop", "ro.product.model"]).strip().splitlines()[-1]
abi = run([adb, "shell", "getprop", "ro.product.cpu.abi"]).strip().splitlines()[-1]
soc = run([adb, "shell", "getprop", "ro.soc.model"]).strip().splitlines()[-1:] or [""]
print("phone:", model, abi, soc)
if "arm64" not in abi:
    raise SystemExit(f"phone ABI {abi} is not arm64; this script uses the arm64 benchmark tool")

# 1) conversion env (once)
py = os.path.join(ENV, "Scripts", "python.exe")
if not os.path.exists(py):
    run([sys.executable, "-m", "venv", ENV], check=True)
    run([py, "-m", "pip", "install", "-U", "pip"], check=True)
    run([py, "-m", "pip", "install"] + PKGS, timeout=5400, check=True)
o2t = os.path.join(ENV, "Scripts", "onnx2tf.exe")
chk = run([py, "-c", "import onnx_graphsurgeon, onnx2tf; print('CONVERTER_OK')"])
if "CONVERTER_OK" not in chk:
    run([py, "-m", "pip", "install", "onnx-graphsurgeon", "--extra-index-url", "https://pypi.ngc.nvidia.com"], timeout=1800)
    chk = run([py, "-c", "import onnx_graphsurgeon, onnx2tf; print('CONVERTER_OK')"])
    if "CONVERTER_OK" not in chk:
        raise SystemExit("converter still missing a package - send phone_log.txt to Claude")

# 1b) TFLite-friendly export of the student (plain additions in the FPN merge)
if not os.path.exists(os.path.join(D, "student_mobile.onnx")):
    run([sys.executable, os.path.join(D, "export_student_mobile.py")], timeout=1800)
# 2) convert (calibration: 20 real PlantSeg training images, RGB 0-1, NHWC 512x512)
calib = os.path.join(D, "calib_plantseg_20.npy")
if not os.path.exists(calib):
    import numpy as np, cv2
    imgs = sorted(glob.glob(os.path.join(os.environ.get("P2_WORK", "work"), "cache_768", "img", "train_*.jpg")))[::400][:20]
    arr = np.stack([cv2.resize(cv2.imread(p)[..., ::-1], (512, 512)).astype(np.float32) / 255.0 for p in imgs])
    np.save(calib, arr); print("calibration set", arr.shape, flush=True)
tfl = {}
for name, onnx in MODELS.items():
    src = os.path.join(D, onnx); od = os.path.join(D, "tflite_" + name)
    if not os.path.exists(src):
        print("missing", src); continue
    if not glob.glob(os.path.join(od, "*_float32.tflite")):
        try:
            run([py, os.path.join(D, "conv_tflite.py"), src, od, calib], timeout=7200)
        except Exception as e:
            print("conversion failed for", name, e)
    for f in glob.glob(os.path.join(od, "*.tflite")):
        kind = os.path.basename(f).rsplit("_", 1)[0].split(".")[0]
        for k in ("full_integer_quant", "integer_quant", "dynamic_range_quant", "float16", "float32"):
            if os.path.basename(f).endswith(k + ".tflite"):
                tfl[(name, k)] = f; break
print("tflite files:", {f"{k[0]}/{k[1]}": round(os.path.getsize(v) / 1e6, 1) for k, v in tfl.items()})

# 3) benchmark tool
bt = os.path.join(D, "android_aarch64_benchmark_model")
if not os.path.exists(bt):
    urllib.request.urlretrieve(BENCH_URL, bt)
run([adb, "push", bt, "/data/local/tmp/benchmark_model"], check=True)
run([adb, "shell", "chmod", "+x", "/data/local/tmp/benchmark_model"])

# 4) time
res = dict(phone=model, abi=abi, soc=soc[0] if soc else "", runs={})
plan = [("full_integer_quant", "cpu"), ("integer_quant", "cpu"), ("dynamic_range_quant", "cpu"), ("float32", "cpu"),
        ("float16", "gpu"), ("float32", "gpu")]
for name in MODELS:
    for kind, dev in plan:
        f = tfl.get((name, kind))
        if not f:
            continue
        remote = f"/data/local/tmp/{name}_{kind}.tflite"
        run([adb, "push", f, remote])
        args = [adb, "shell", "/data/local/tmp/benchmark_model", f"--graph={remote}", "--num_threads=4",
                "--warmup_runs=5", "--num_runs=50"]
        if dev == "gpu":
            args.append("--use_gpu=true")
        try:
            o = run(args, timeout=1800)
        except subprocess.TimeoutExpired:
            o = "timeout"
        m = re.search(r"Inference \(avg\):\s*([\d.e+]+)", o)
        key = f"{name}/{kind}/{dev}"
        res["runs"][key] = dict(avg_ms=round(float(m.group(1)) / 1000, 1) if m else None,
                                 size_MB=round(os.path.getsize(f) / 1e6, 1), ok=bool(m))
        print(key, res["runs"][key], flush=True)
        run([adb, "shell", "rm", remote])
        json.dump(res, open(os.path.join(D, "phone_latency.json"), "w"), indent=1)

json.dump(res, open(os.path.join(D, "phone_latency.json"), "w"), indent=1)
if not res["runs"]:
    raise SystemExit("No model was timed - send phone_log.txt to Claude")
print("\n==== RESULT (ms per 512x512 image) ====")
for k, v in res["runs"].items():
    print(f"{k:45s} {v['avg_ms']} ms   {v['size_MB']} MB")
print("saved phone_latency.json - tell Claude 'phone done'")
