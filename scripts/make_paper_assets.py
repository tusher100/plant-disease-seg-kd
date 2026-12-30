r"""Paper 2 assets (run on the lab PC, cropai env, ~45-60 min on the GPU).
For every PlantSeg test image (2,295) and 6 model variants - class-balanced, hard gate, tail-aware KD,
HoGTail-Seg, HoGTail-Seg WITHOUT its gate, teacher - it records per-image results, then saves the images,
masks and predictions of a pool of ~60 illustrative images for the paper figures.
Output: $P2_WORK/p2_extras\assets\  (per_image.csv, host_probs.csv, pool\...)
"""
import os, sys, json, time
import numpy as np, cv2, torch, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib as L

WORK = os.environ.get("P2_WORK", "work")
OUT = os.path.join(WORK, "p2_extras", "assets"); POOL = os.path.join(OUT, "pool")
os.makedirs(POOL, exist_ok=True)
B = "fpn_efficientvit_b1__"
RUNS = {"bal": B + "bal__s0", "hgate": B + "hgate__s0", "tkd": B + "tkd__s0", "ours": B + "gate_tkd__s0",
        "teacher": "teacher-segformer_mit_b5__teacher__s0"}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = L.load_cfg(WORK); meta = L.Meta(WORK, cfg); C, IGN = meta.C, cfg["ignore_index"]
te = meta.frame("test")
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
LONG = 512


def load(i):
    r = te.iloc[i]
    im = cv2.imread(r["image"], cv2.IMREAD_COLOR)[..., ::-1]
    m = L._read_mask(r["mask"])
    if im.shape[:2] != m.shape: im = cv2.resize(im, (m.shape[1], m.shape[0]))
    h, w = m.shape; s = LONG / max(h, w); hh, ww = max(1, round(h * s)), max(1, round(w * s))
    im_s = cv2.resize(im, (ww, hh), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(m, (ww, hh), interpolation=cv2.INTER_NEAREST)
    m_s = np.where(m_s >= C, IGN, m_s)
    return im_s, m_s


def tensor(im_s):
    hh, ww = im_s.shape[:2]; ph, pw = (32 - hh % 32) % 32, (32 - ww % 32) % 32
    x = np.pad((im_s.astype(np.float32) / 255 - mean) / std, ((0, ph), (0, pw), (0, 0)))
    return torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(dev)


def img_iou(pred, gt):
    """mean IoU over foreground classes present in GT or prediction (image level) + binary lesion IoU"""
    v = gt != IGN; p, g = pred[v], gt[v]
    cls = np.union1d(np.unique(p[p > 0]), np.unique(g[g > 0]))
    ious = [((p == c) & (g == c)).sum() / max(((p == c) | (g == c)).sum(), 1) for c in cls]
    les = ((p > 0) & (g > 0)).sum() / max(((p > 0) | (g > 0)).sum(), 1)
    return (100 * np.mean(ious) if len(ious) else np.nan), 100 * les


# ---------------- pass 1: per-image results, all variants
rows = [dict(i=i, uid=te.at[i, "uid"], host=int(te.at[i, "host"]), classes=te.at[i, "classes"]) for i in range(len(te))]
hostp = []
for key, run in RUNS.items():
    net, _ = L.load_model(WORK, run, meta, cfg, dev); t0 = time.time()
    with torch.no_grad():
        for i in range(len(te)):
            im_s, m_s = load(i); hh, ww = m_s.shape
            if i == 0 or key == "bal":
                rows[i]["fg_frac"] = 100 * float(((m_s > 0) & (m_s != IGN)).mean())
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                if key == "ours":
                    d, h = net.seg(tensor(im_s))
                    g = torch.log(net.M[h.argmax(1)] + net.eps)
                    outs = {"ours": d + (net.alpha * g)[:, :, None, None].to(d.dtype), "ours_nogate": d}
                    pr = torch.softmax(h.float(), 1)[0].cpu().numpy(); top = np.argsort(-pr)[:3]
                    hostp.append(dict(i=i, host=rows[i]["host"], **{f"top{k+1}": int(top[k]) for k in range(3)},
                                      **{f"p{k+1}": float(pr[top[k]]) for k in range(3)}))
                    rows[i]["host_pred"] = int(top[0])
                else:
                    lg, _ = net(tensor(im_s)); outs = {key: lg}
            for k2, lg in outs.items():
                pred = lg[0, :, :hh, :ww].float().argmax(0).cpu().numpy().astype(np.uint8)
                rows[i][f"miou_{k2}"], rows[i][f"les_{k2}"] = img_iou(pred, m_s)
            if i % 500 == 0: print(key, i, f"{time.time() - t0:.0f}s", flush=True)
    del net; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "per_image.csv"), index=False)
pd.DataFrame(hostp).to_csv(os.path.join(OUT, "host_probs.csv"), index=False)
df = pd.DataFrame(rows)

# ---------------- pick the pool of illustrative images
grp = meta.group
def dom_group(s):
    cs = [int(c) for c in str(s).split()]
    return int(max(grp[c] for c in cs)) if cs else 0
df["grp"] = [dom_group(s) for s in df.classes]
df["gate_gain"] = df.miou_ours - df.miou_ours_nogate
ok = df.fg_frac.between(1, 70)
pool = {}
for i in df[ok & (df.host_pred == df.host)].sort_values("gate_gain", ascending=False).i.head(10): pool[i] = "gate_fix"
for i in df[ok & (df.host_pred != df.host)].sort_values("gate_gain").i.head(6): pool[i] = "gate_hurt"
rng = np.random.default_rng(0)
for g in (1, 2, 3):
    c = df[ok & (df.grp == g) & (df.miou_ours >= df.miou_bal)]
    for i in c.sample(min(10, len(c)), random_state=g).i: pool.setdefault(i, f"qual_g{g}")
c = df[ok & (df.fg_frac > 5) & (df[["miou_bal", "miou_ours", "miou_teacher"]].max(1) < 15)]
for i in c.sample(min(8, len(c)), random_state=7).i: pool.setdefault(i, "failure")
json.dump({str(k): v for k, v in pool.items()}, open(os.path.join(OUT, "pool.json"), "w"), indent=1)
print("pool", len(pool), flush=True)

# ---------------- pass 2: save image, GT and every variant's prediction for the pool
for key, run in RUNS.items():
    net, _ = L.load_model(WORK, run, meta, cfg, dev)
    with torch.no_grad():
        for i in pool:
            im_s, m_s = load(i); hh, ww = m_s.shape; u = te.at[i, "uid"]
            if key == "bal":
                cv2.imwrite(os.path.join(POOL, f"{u}_img.jpg"), im_s[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(os.path.join(POOL, f"{u}_gt.png"), m_s)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                if key == "ours":
                    d, h = net.seg(tensor(im_s)); g = torch.log(net.M[h.argmax(1)] + net.eps)
                    outs = {"ours": d + (net.alpha * g)[:, :, None, None].to(d.dtype), "ours_nogate": d}
                else:
                    outs = {key: net(tensor(im_s))[0]}
            for k2, lg in outs.items():
                cv2.imwrite(os.path.join(POOL, f"{u}_{k2}.png"), lg[0, :, :hh, :ww].float().argmax(0).cpu().numpy().astype(np.uint8))
    del net; torch.cuda.empty_cache()
print("ALL DONE", flush=True)
