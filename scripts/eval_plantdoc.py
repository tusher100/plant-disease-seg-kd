r"""External in-the-wild test of HoGTail-Seg on PlantDoc (Singh et al., 2020), never used in training.
1. Downloads PlantDoc from GitHub (once).
2. Removes PlantDoc images that are near-duplicates of any PlantSeg image (64-bit dHash, Hamming <= 6).
3. Runs each model and scores, per image:
   - crop accuracy (crop head top-1),
   - disease accuracy (most-predicted disease = PlantDoc label; no disease pixels = miss),
   - on healthy-leaf images: share of images with >1% of pixels called diseased (false alarms).
Writes plantdoc_v2_per_image.csv and plantdoc_v2_summary.csv in p2_extras. ~20-30 min on the GPU."""
import os, sys, time, zipfile, urllib.request, glob
import numpy as np, cv2, torch, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib as L

WORK = os.environ.get("P2_WORK", "work"); X = os.path.join(WORK, "p2_extras")
PD = os.path.join(X, "plantdoc"); ROOT = os.environ.get("PLANTDOC_ROOT", "data/PlantDoc-Dataset")
URL = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
RUNS = [f"fpn_efficientvit_b1__{m}__s{s}" for m in ("gate_tkd", "bal", "tkd", "hgate") for s in (0, 1, 2)] \
       + ["teacher-segformer_mit_b5__teacher__s0"]

# PlantDoc folder -> (PlantSeg class id of the disease, or None if healthy; PlantSeg id that fixes the crop)
MAP = {"Apple Scab Leaf": (4, 4), "Apple rust leaf": (3, 3), "Bell_pepper leaf spot": (15, 15),
       "Corn Gray leaf spot": (45, 45), "Corn leaf blight": (46, 46), "Corn rust leaf": (47, 47),
       "Potato leaf early blight": (76, 76), "Potato leaf late blight": (77, 77),
       "Squash Powdery mildew leaf": (90, 90), "Tomato Early blight leaf": (98, 98),
       "Tomato Septoria leaf spot": (102, 102), "Tomato leaf bacterial spot": (97, 97),
       "Tomato leaf late blight": (99, 99), "Tomato leaf mosaic virus": (101, 101),
       "Tomato leaf yellow virus": (103, 103), "Tomato mold leaf": (100, 100), "grape leaf black rot": (59, 59),
       "Apple leaf": (None, 4), "Bell_pepper leaf": (None, 15), "Blueberry leaf": (None, 19),
       "Cherry leaf": (None, 37), "Peach leaf": (None, 66), "Raspberry leaf": (None, 80),
       "Soyabean leaf": (None, 84), "Strawberry leaf": (None, 91), "Tomato leaf": (None, 98), "grape leaf": (None, 59)}

def imread(path, flag=cv2.IMREAD_COLOR):
    p = path if path.startswith("\\\\?\\") else "\\\\?\\" + os.path.abspath(path)
    try: return cv2.imdecode(np.fromfile(p, np.uint8), flag)
    except Exception: return None

def dhash(path):
    im = imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None: return None
    s = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())

# ---- 1. dataset (already on disk)
items = []
for split in ("train", "test"):
    for folder, (dis, cropref) in MAP.items():
        for p in glob.glob(os.path.join(ROOT, split, folder, "*")):
            if p.lower().endswith((".jpg", ".jpeg", ".png")): items.append(dict(path=p, split=split, folder=folder, disease=dis, cropref=cropref))
df = pd.DataFrame(items); print(len(df), "PlantDoc images", flush=True)

# ---- 2. near-duplicate check against all PlantSeg images
cfg = L.load_cfg(WORK); meta = L.Meta(WORK, cfg); C = meta.C
ps = pd.concat([meta.frame(s) for s in ("train", "val", "test")])["image"].tolist()
t0 = time.time(); H = [h for h in (dhash(p) for p in ps) if h is not None]; H = np.stack(H)
print(f"hashed {len(H)} PlantSeg images in {time.time()-t0:.0f}s", flush=True)
dup = []
for p in df["path"]:
    h = dhash(p)
    if h is None: dup.append(True); continue
    d = np.unpackbits(np.bitwise_xor(H, h), axis=1).sum(1).min()
    dup.append(bool(d <= 6))
df["dup_of_plantseg"] = dup; print(int(df.dup_of_plantseg.sum()), "near-duplicates removed", flush=True)
df = df[~df.dup_of_plantseg].reset_index(drop=True)

# ---- 3. models
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
out = []
for run in RUNS:
    try: net, _ = L.load_model(WORK, run, meta, cfg, dev)
    except Exception as e: print("skip", run, e, flush=True); continue
    M = getattr(net, "M", None); t0 = time.time()
    with torch.no_grad():
        for i, r in df.iterrows():
            im = imread(r["path"])
            if im is None: continue
            x = L._resize_long(im[..., ::-1], cfg["eval_long"], cv2.INTER_AREA).astype(np.float32) / 255.0
            hh, ww = x.shape[:2]; ph, pw = (32 - hh % 32) % 32, (32 - ww % 32) % 32
            x = np.pad((x - mean) / std, ((0, ph), (0, pw), (0, 0)))
            xt = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(dev)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                o = net.seg(xt) if hasattr(net, "seg") else net(xt)
            d, h = (o if isinstance(o, (tuple, list)) else (o, None))
            d = d.float(); crop_ok = np.nan
            if h is not None and M is not None:
                top = int(h.float().argmax(1)); true_crop = int(M[:, r["cropref"]].argmax())
                crop_ok = float(top == true_crop)
            if h is not None and getattr(net, "gate", "none") == "hard":
                d = d + net.alpha * torch.log(M[top] + net.eps)[None, :, None, None]
            pred = d[0, :, :hh, :ww].argmax(0)
            cnt = torch.bincount(pred.flatten(), minlength=C).cpu().numpy(); dis_px = cnt[1:].sum(); frac = dis_px / cnt.sum()
            top_dis = int(cnt[1:].argmax() + 1) if dis_px > 0 else 0
            out.append(dict(run=run, path=os.path.relpath(r["path"], ROOT), folder=r["folder"],
                            healthy=pd.isna(r["disease"]), crop_ok=crop_ok,
                            disease_ok=np.nan if pd.isna(r["disease"]) else float(top_dis == int(r["disease"])),
                            disease_frac=round(float(frac), 4), false_alarm=float(frac > 0.01) if pd.isna(r["disease"]) else np.nan))
            if i % 500 == 0: print(run, i, f"{time.time()-t0:.0f}s", flush=True)
    del net; torch.cuda.empty_cache()
    pd.DataFrame(out).to_csv(os.path.join(X, "plantdoc_v2_per_image.csv"), index=False)

res = pd.DataFrame(out)
summ = res.groupby("run").agg(n_diseased=("disease_ok", "count"), crop_acc=("crop_ok", "mean"),
                               disease_acc=("disease_ok", "mean"), n_healthy=("false_alarm", "count"),
                               false_alarm_rate=("false_alarm", "mean")).round(4)
summ.to_csv(os.path.join(X, "plantdoc_v2_summary.csv")); print(summ, flush=True)
res[res.run.str.contains("gate_tkd")].groupby("folder")[["crop_ok", "disease_ok", "false_alarm"]].mean().round(3)\
   .to_csv(os.path.join(X, "plantdoc_v2_per_class.csv"))
print("ALL DONE", flush=True)
