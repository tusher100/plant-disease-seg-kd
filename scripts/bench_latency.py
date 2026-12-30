r"""Paper 2 latency benchmark (runs on the lab PC, no phone needed).
For HoGTail-Seg (gate_tkd s0) and the SegFormer-B5 teacher at 512x512:
  - PyTorch CPU latency, 4 threads (FP32)
  - GPU latency (FP16), if a GPU is free
  - ONNX export, ONNX Runtime CPU latency FP32 and dynamic INT8 (if onnxruntime is installed), file sizes
Writes $P2_WORK/p2_extras\latency.json and prints a table.
"""
import json, os, sys, time, traceback
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib as L

WORK = os.environ.get("P2_WORK", "work")
OUT = os.path.join(WORK, "p2_extras")
RUNS = {"HoGTail-Seg": "fpn_efficientvit_b1__gate_tkd__s0", "Teacher SegFormer-B5": "teacher-segformer_mit_b5__teacher__s0"}
torch.set_num_threads(4)
cfg = L.load_cfg(WORK); meta = L.Meta(WORK, cfg)
res = {}


def timeit(fn, n, warm=5):
    for _ in range(warm): fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 90))


class Wrap(torch.nn.Module):
    def __init__(self, n): super().__init__(); self.n = n
    def forward(self, x): return self.n(x)[0]


x = torch.randn(1, 3, 512, 512)
for name, run in RUNS.items():
    r = {}
    try:
        net, _ = L.load_model(WORK, run, meta, cfg, torch.device("cpu")); net.eval()
        r["params_M"] = round(L.count_params(net), 2)
        with torch.no_grad():
            r["cpu_fp32_torch_ms"] = timeit(lambda: net(x), 30 if "Teacher" not in name else 10)
        if torch.cuda.is_available():
            g = net.cuda().half(); xg = x.cuda().half()
            def f():
                with torch.no_grad(): g(xg)
                torch.cuda.synchronize()
            r["gpu_fp16_ms"] = timeit(f, 100)
            net = g.float().cpu(); torch.cuda.empty_cache()
        onnx_p = os.path.join(OUT, run + ".onnx")
        torch.onnx.export(Wrap(net), x, onnx_p, input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False)
        r["onnx_fp32_MB"] = round(os.path.getsize(onnx_p) / 1e6, 1)
        try:
            import onnxruntime as ort
            from onnxruntime.quantization import quantize_dynamic, QuantType
            so = ort.SessionOptions(); so.intra_op_num_threads = 4
            s = ort.InferenceSession(onnx_p, so, providers=["CPUExecutionProvider"]); xn = x.numpy()
            r["cpu_fp32_ort_ms"] = timeit(lambda: s.run(None, {"image": xn}), 30 if "Teacher" not in name else 10)
            q_p = onnx_p.replace(".onnx", "_int8.onnx")
            quantize_dynamic(onnx_p, q_p, weight_type=QuantType.QInt8)
            r["onnx_int8_MB"] = round(os.path.getsize(q_p) / 1e6, 1)
            sq = ort.InferenceSession(q_p, so, providers=["CPUExecutionProvider"])
            r["cpu_int8_ort_ms"] = timeit(lambda: sq.run(None, {"image": xn}), 30 if "Teacher" not in name else 10)
        except ImportError:
            r["onnxruntime"] = "not installed"
    except Exception as e:
        r["error"] = repr(e); traceback.print_exc()
    res[name] = r
    print(name, r, flush=True)

import platform
res["machine"] = dict(cpu=platform.processor(), torch=torch.__version__, threads=4,
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
json.dump(res, open(os.path.join(OUT, "latency.json"), "w"), indent=1)
print("saved latency.json")
