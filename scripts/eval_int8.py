r"""INT8 vs FP32 accuracy of HoGTail-Seg's phone (TFLite) models on the full PlantSeg test set (2,295 images).
Same protocol for both: image resized to 512 on the long side and zero-padded to 512x512; prediction
cropped and resized (nearest) to the original mask size. Writes int8_accuracy.json.
Runs in the conversion env (p2_tflite_env)."""
import os, glob, json, time
import numpy as np, cv2, pandas as pd
import tensorflow as tf
D = os.path.join(os.environ.get("P2_WORK", "work"), "p2_extras"); WORK = os.environ.get("P2_WORK", "work")
C, IGN = 116, 255
sp = pd.read_csv(os.path.join(WORK, "splits", "split.csv"), keep_default_na=False, dtype={"classes": str})
te = sp[sp.split == "test"].reset_index(drop=True)
grp = pd.read_csv(os.path.join(WORK, "splits", "class_stats.csv")).group.values
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
models = {k: (glob.glob(os.path.join(D, "tflite_student", "*_" + k + ".tflite")) or [None])[0]
          for k in ("dynamic_range_quant", "integer_quant")}
print(models, len(te), "test images", flush=True)

def miou(cm):
    cm = cm.astype(np.float64); tp = np.diag(cm); un = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"): iou = np.where(un > 0, tp / un, np.nan)
    return dict(mIoU=np.nanmean(iou) * 100, **{f"mIoU_{n}": np.nanmean(iou[grp == g]) * 100 for g, n in ((1, "head"), (2, "medium"), (3, "rare"))})

res = {}
for name, path in models.items():
    if not path: print("missing", name); continue
    it = tf.lite.Interpreter(model_path=path, num_threads=8); it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    print(name, "input", i_d["shape"], i_d["dtype"], "output", o_d["shape"], o_d["dtype"], flush=True)
    cm = np.zeros((C, C), np.int64); t0 = time.time()
    for k, r in te.iterrows():
        im = cv2.imread(r["image"], cv2.IMREAD_COLOR)[..., ::-1]
        m = cv2.imread(r["mask"], cv2.IMREAD_UNCHANGED)
        if m.ndim == 3: m = m[..., 0]
        if im.shape[:2] != m.shape: im = cv2.resize(im, (m.shape[1], m.shape[0]))
        h, w = m.shape; s = 512 / max(h, w); hh, ww = max(1, round(h * s)), max(1, round(w * s))
        x = np.zeros((512, 512, 3), np.float32)
        x[:hh, :ww] = (cv2.resize(im, (ww, hh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - mean) / std
        x = x[None]
        if i_d["dtype"] != np.float32:
            sc, zp = i_d["quantization"]; x = np.clip(np.round(x / sc + zp), -128, 127).astype(i_d["dtype"])
        it.set_tensor(i_d["index"], x); it.invoke()
        out = it.get_tensor(o_d["index"])[0]
        if out.shape[0] == C: out = out.transpose(1, 2, 0)
        pred = out[:hh, :ww].argmax(-1).astype(np.uint8)
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        y = m.astype(np.int64); v = (y != IGN) & (y < C)
        cm += np.bincount(y[v] * C + pred[v], minlength=C * C).reshape(C, C)
        if k % 250 == 0: print(name, k, "/", len(te), f"{time.time() - t0:.0f}s", flush=True)
    res[name] = {kk: round(vv, 2) for kk, vv in miou(cm).items()}; print(name, res[name], flush=True)
    json.dump(res, open(os.path.join(D, "int8_accuracy2.json"), "w"), indent=1)
print("DONE", res)
