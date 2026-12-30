r"""Zero-shot cross-dataset test for Paper 2: PlantSeg-trained models on NLB maize test tiles (no retraining).
NLB masks: 0 = background, 255 = northern leaf blight lesion. PlantSeg class 46 = corn northern leaf blight.
Per model: lesion IoU / Dice (any disease predicted = lesion), share of detected lesion pixels named
corn NLB (class 46), share named a corn disease, crop accuracy (host head says corn).
Writes $P2_WORK/p2_extras\nlb_results.csv
"""
import os, sys, glob, json, time
import numpy as np, cv2, torch, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib as L

WORK = os.environ.get("P2_WORK", "work")
NLB = os.environ.get("NLB_ROOT", "data/nlbseg_wacv_tiles")
OUT = os.path.join(WORK, "p2_extras")
NLB_CLASS = 46
B = "fpn_efficientvit_b1__"
RUNS = [B + f"{m}__s{s}" for m in ("bal", "hgate", "tkd", "gate_tkd") for s in range(3)] + ["teacher-segformer_mit_b5__teacher__s0"]

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = L.load_cfg(WORK); meta = L.Meta(WORK, cfg)
corn = [i for i, h in enumerate(meta.hosts) if "corn" in h.lower() or "maize" in h.lower()]
corn_cls = [c for c in range(1, meta.C) if meta.cls_host[c] in corn]
print("corn host ids", corn, "corn classes", corn_cls, flush=True)
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
masks = sorted(glob.glob(os.path.join(NLB, "annotations", "test", "*.png")))
print(len(masks), "NLB test tiles", flush=True)


def find_img(stem):
    for e in (".jpg", ".JPG", ".jpeg", ".png"):
        p = os.path.join(NLB, "images", "test", stem + e)
        if os.path.exists(p): return p
    raise FileNotFoundError(stem)


rows = []
for run in RUNS:
    if not os.path.exists(os.path.join(WORK, "runs", run, "best.pt")):
        print("skip (no weights)", run); continue
    net, _ = L.load_model(WORK, run, meta, cfg, dev)
    I = U = P = G = n46 = ncorn = det = 0; host_ok = host_n = 0; t0 = time.time()
    with torch.no_grad():
        for mp in masks:
            stem = os.path.splitext(os.path.basename(mp))[0]
            m = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
            if m.ndim == 3: m = m[..., 0]
            gt = m > 127
            im = cv2.imread(find_img(stem), cv2.IMREAD_COLOR)[..., ::-1]
            if im.shape[:2] != m.shape: im = cv2.resize(im, (m.shape[1], m.shape[0]))
            x = L._resize_long(im, cfg["eval_long"], cv2.INTER_AREA).astype(np.float32) / 255.0
            hh, ww = x.shape[:2]; ph, pw = (32 - hh % 32) % 32, (32 - ww % 32) % 32
            x = np.pad((x - mean) / std, ((0, ph), (0, pw), (0, 0)))
            xt = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(dev)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                lg, hl = net(xt)
            pred = L.upsample_argmax(lg[:, :, :hh, :ww], m.shape).cpu().numpy()
            pl = pred > 0
            I += np.logical_and(pl, gt).sum(); U += np.logical_or(pl, gt).sum(); P += pl.sum(); G += gt.sum()
            hit = pl & gt; det += hit.sum(); n46 += (pred[hit] == NLB_CLASS).sum(); ncorn += np.isin(pred[hit], corn_cls).sum()
            if hl is not None and gt.any():
                host_n += 1; host_ok += int(hl.argmax(1).item() in corn)
    r = dict(run=run, lesion_IoU=100 * I / U, lesion_Dice=100 * 2 * I / (P + G), precision=100 * I / max(P, 1), recall=100 * I / max(G, 1),
             named_NLB=100 * n46 / max(det, 1), named_corn_disease=100 * ncorn / max(det, 1),
             crop_acc=(100 * host_ok / host_n) if host_n else float("nan"), minutes=(time.time() - t0) / 60)
    rows.append(r); print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    del net; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "nlb_results.csv"), index=False)
print("saved nlb_results.csv")
