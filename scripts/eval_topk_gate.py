r"""Top-k host gate (inference only, no retraining): allow the diseases of the k most likely crops.
Evaluates HoGTail-Seg seeds 0-2 with k = 1 (paper's gate), 2, 3 on the full PlantSeg test set, same protocol
as p2lib.eval_split (original-resolution masks). Writes topk_gate.csv. ~30 min on the GPU."""
import os, sys, time
import numpy as np, cv2, torch, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib as L
WORK = os.environ.get("P2_WORK", "work"); OUT = os.path.join(WORK, "p2_extras", "topk_gate.csv")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = L.load_cfg(WORK); meta = L.Meta(WORK, cfg); C, IGN = meta.C, cfg["ignore_index"]
fr = meta.frame("test")
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
KS = (1, 2, 3); rows = []
for s in range(3):
    run = f"fpn_efficientvit_b1__gate_tkd__s{s}"
    net, _ = L.load_model(WORK, run, meta, cfg, dev)
    cms = {k: torch.zeros(C, C, dtype=torch.int64, device=dev) for k in KS}; t0 = time.time()
    with torch.no_grad():
        for i, r in fr.iterrows():
            im = cv2.imread(r["image"], cv2.IMREAD_COLOR)[..., ::-1]; m = L._read_mask(r["mask"])
            if im.shape[:2] != m.shape[:2]: im = cv2.resize(im, (m.shape[1], m.shape[0]))
            x = L._resize_long(im, cfg["eval_long"], cv2.INTER_AREA).astype(np.float32) / 255.0
            hh, ww = x.shape[:2]; ph, pw = (32 - hh % 32) % 32, (32 - ww % 32) % 32
            x = np.pad((x - mean) / std, ((0, ph), (0, pw), (0, 0)))
            xt = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(dev)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                d, h = net.seg(xt)
            d = d.float(); top = h.float().topk(3, 1).indices[0]
            y = torch.from_numpy(m.astype(np.int64)).to(dev); y = torch.where(y >= C, torch.full_like(y, IGN), y)
            for k in KS:
                allow = net.M[top[:k]].max(0).values                    # union of the k crops' diseases
                lg = d + net.alpha * torch.log(allow + net.eps)[None, :, None, None]
                pred = L.upsample_argmax(lg[:, :, :hh, :ww], m.shape[:2])
                cms[k] += L.confusion(pred, y, C, IGN)
            if i % 500 == 0: print(run, i, f"{time.time() - t0:.0f}s", flush=True)
    for k in KS:
        res, _ = L.summarize_cm(cms[k].cpu().numpy(), meta)
        rows.append(dict(seed=s, k=k, **{kk: round(float(v), 2) for kk, v in res.items()}))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    del net; torch.cuda.empty_cache()
print("ALL DONE", flush=True)
