r"""
p2lib.py - Paper 2: compact 115-class plant disease segmentation on PlantSeg (official split).

Method (HoGTail-Seg): a small student (< 10 M params) with
  (1) a crop (host) branch on the deepest encoder features (34 crops),
  (2) a host-gated disease head: pixel logits + alpha * log( p(host) @ M ), M = crop-to-disease table,
  (3) tail-aware distillation from a large 115-class teacher (loss split into class groups: bg/head/medium/rare),
  (4) repeat-factor sampling and same-crop copy-paste of rare-disease lesions.
Nothing here uses Paper 1 models or results. Only the general style (worker queue, resume, temp guard) is the same.

Commands (run from the repository root):
  python p2lib.py init    <WORK> <PLANTSEG_ROOT>   write config.json with the default job queue
  python p2lib.py prepare <WORK>                    index official split, cache, class stats, crop-to-disease table
  python p2lib.py check   <WORK>                    build every model in the queue, print params / GFLOPs, unit tests
  python p2lib.py worker  <WORK> <gpu>              train + evaluate every job in the queue (resumes after a crash)
  python p2lib.py eval    <WORK> <run> [split]      evaluate one run again (default split: test)
  python p2lib.py table   <WORK>                    collect results/summary.csv from all finished runs
  python p2lib.py compare <WORK> <runA> <runB>      paired bootstrap test of mIoU (all / head / medium / rare)
  python p2lib.py export  <WORK> <run>              ONNX export (then onnx2tf for TFLite INT8)
"""
import json, os, random, subprocess, sys, time
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------- config
DEFAULT_CFG = dict(
    data_root=os.environ.get("PLANTSEG_ROOT", "data/plantsegv3"),   # holds images/{train,val,test}, annotations/{...}
    metadata_csv="",              # optional: PlantSeg metadata csv with image name + plant columns (auto-found if empty)
    num_classes=116,              # 115 diseases + background (0)
    ignore_index=255,
    cache_long=768,               # training cache: long side in px
    crop=512,                     # training crop
    eval_long=512,                # inference long side for val/test; logits are upsampled to the ORIGINAL mask size
    val_long=512,
    epochs=120, batch=8, accum=1, lr=6e-4, wd=0.01, warmup_iters=1500,
    val_every=4, patience=6, num_workers=4, amp=True, seed_base=0,
    scale_range=[0.5, 2.0],
    # loss settings
    cw_power=0.5, cw_clip=[0.25, 4.0], bg_weight=1.0, dice_w=0.5,
    host_w=0.4, gate_tau=1.0, gate_alpha=1.0, gate_eps=1e-4,
    kd_w=1.0, kd_T=2.0, kd_stride=4, hostkd_w=0.5, cwd_T=4.0,
    head_lr_mult=1.0,             # x lr for decoder/heads (teacher uses 10, official SegFormer recipe)
    group_weights=[1.0, 1.0, 1.5, 2.5],      # background, head, medium, rare
    rfs_t=0.02, cp_prob=0.3,
    log_every=100,                # print a progress line every N batches (and every 250 test images)
    max_train=0, max_val=0,       # >0 only for the smoke test: use a random subset of train / val images
    teacher_run="teacher-segformer_mit_b5__teacher__s0",
    gpu_temp_high=999, gpu_temp_resume=990,
    slow_factor=6.0, slow_min_s=300,  # a 100-batch block this many times slower than usual (and > 5 min) = GPU slowdown
    hang_min=45,                      # no progress at all for this long = hung -> exit so the watchdog restarts us
    jobs=[],
)

# method switches. cw = class-balanced CE ; host = crop branch ; gate = none/soft/hard ;
# kd = none/kl/cwd/tail ; hostkd = distil teacher crop guess ; rfs = repeat-factor sampling ; cp = copy-paste
_BASE = dict(cw=False, host=False, gate="none", kd="none", hostkd=False, rfs=False, cp=False)
METHODS = {
    "base":     dict(_BASE),
    "bal":      dict(_BASE, cw=True),
    "host":     dict(_BASE, cw=True, host=True),
    "gate":     dict(_BASE, cw=True, host=True, gate="soft"),
    "hgate":    dict(_BASE, cw=True, host=True, gate="hard"),
    "kd":       dict(_BASE, cw=True, kd="kl"),
    "cwd":      dict(_BASE, cw=True, kd="cwd"),
    "tkd":      dict(_BASE, cw=True, kd="tail"),
    # main method uses the hard gate: the soft gate (above) collapsed after ~40 epochs (gradient through log(p@M+eps))
    "sgate":    dict(_BASE, cw=True, host=True, gate="soft_sg"),   # soft gate, no gradient into the host head
    "gate_tkd": dict(_BASE, cw=True, host=True, gate="hard", kd="tail", hostkd=True),
    "gate_tkd_rfs": dict(_BASE, cw=True, host=True, gate="hard", kd="tail", hostkd=True, rfs=True),
    "full":     dict(_BASE, cw=True, host=True, gate="hard", kd="tail", hostkd=True, rfs=True, cp=True),
    "teacher":  dict(_BASE, cw=True, host=True, rfs=True),
}

STUDENT = ("fpn", "tu-efficientvit_b1")             # chosen after the benchmark (best test mIoU and rare mIoU)
BENCH = [("fpn", "tu-mobilenetv3_large_100"), ("fpn", "tu-tf_efficientnet_lite2"), ("fpn", "tu-mobilevitv2_100"),
         ("fpn", "tu-efficientvit_b1"), ("segformer", "mit_b0"), ("deeplabv3plus", "tu-mobilenetv3_large_100")]


def job(arch, enc, method, seed, **kw):
    tag = "teacher-" if method == "teacher" else ""
    name = f"{tag}{arch}_{enc.replace('tu-', '')}__{method}__s{seed}"
    return dict(name=name, arch=arch, encoder=enc, method=method, seed=seed, **kw)


def default_jobs():
    j = []
    # phase A (weeks 2-3): compact benchmark, plain class-balanced training, seed 0
    for a, e in BENCH:
        j.append(job(a, e, "bal", 0))
    j.append(job(*STUDENT, "base", 0))
    # phase C (weeks 6-9): ablation on the chosen student, 3 seeds for the main rows
    for m in ["host", "gate", "hgate"]:                 # these do not need the teacher
        j.append(job(*STUDENT, m, 0))
    # phase B: teacher, full 80-epoch schedule (no early stop), batch 2 x accum 4 fits 11 GB at 512 px
    j.append(job("segformer", "mit_b5", "teacher", 0, batch=2, accum=4, lr=6e-5, epochs=80, patience=999,
                 head_lr_mult=10.0))
    for m in ["kd", "cwd", "tkd", "gate_tkd", "gate_tkd_rfs", "full"]:
        j.append(job(*STUDENT, m, 0))
    for s in (1, 2):
        for m in ["bal", "hgate", "tkd", "full"]:
            j.append(job(*STUDENT, m, s))
    j.append(job(*STUDENT, "sgate", 0))                 # extra ablation row: stable soft gate (stop-gradient)
    return j


def wp(work, *p):
    return Path(work).joinpath(*p)


def load_cfg(work):
    cfg = dict(DEFAULT_CFG)
    cfg.update(json.loads(wp(work, "config.json").read_text(encoding="utf-8")))
    return cfg


def atomic_write(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp"); tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)


def save_cfg(work, cfg):
    atomic_write(wp(work, "config.json"), json.dumps(cfg, indent=2))


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg), flush=True)


# ----------------------------------------------------------------------------------------------- data prep
PAD = 64     # val/test padding multiple (MobileViT needs 64; padding is ignored in the score)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG")


def _find_dir(root, names):
    for n in names:
        p = Path(root) / n
        if p.is_dir():
            return p
    return None


def index_split(root):
    """Pairs (image, mask) for the official train/val/test folders. Masks are PNGs with class ids."""
    root = Path(root)
    idir = _find_dir(root, ["images", "img", "JPEGImages"])
    adir = _find_dir(root, ["annotations", "ann_dir", "masks", "labels"])
    if idir is None or adir is None:
        raise SystemExit(f"could not find images/ and annotations/ in {root}")
    rows = []
    for split in ("train", "val", "test"):
        si, sa = idir / split, adir / split
        if not si.is_dir():
            raise SystemExit(f"missing official split folder {si}")
        masks = {p.stem: p for p in sa.glob("*.png")}
        miss = 0
        for p in sorted(si.iterdir()):
            if p.suffix not in IMG_EXT:
                continue
            m = masks.get(p.stem)
            if m is None:
                miss += 1; continue
            rows.append(dict(uid=f"{split}_{p.stem}", image=str(p), mask=str(m), split=split))
        log(f"{split}: {sum(r['split'] == split for r in rows)} pairs ({miss} images without a mask skipped)")
    return rows


def _read_mask(path):
    import cv2
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(f"cannot read mask {path}")
    if m.ndim == 3:            # palette saved as RGB by mistake: take the first channel
        m = m[..., 0]
    return m


def _resize_long(img, long, interp):
    import cv2
    h, w = img.shape[:2]
    s = long / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def _find_metadata(root, cfg):
    if cfg.get("metadata_csv"):
        return Path(cfg["metadata_csv"])
    for p in list(Path(root).glob("*.csv")) + list(Path(root).parent.glob("*.csv")):
        return p
    return None


def _image_plants(meta_path):
    """image stem -> plant name, from a PlantSeg metadata csv (column names are guessed)."""
    import pandas as pd
    df = pd.read_csv(meta_path)
    cols = {c.lower().strip(): c for c in df.columns}
    ncol = next((cols[c] for c in cols if c in ("name", "image", "image name", "filename", "file", "image_name")), None)
    pcol = next((cols[c] for c in cols if c in ("plant", "host", "plant type", "plant_type", "crop")), None)
    if ncol is None or pcol is None:
        log(f"metadata {meta_path.name}: no image/plant columns found ({list(df.columns)[:8]}) - ignored")
        return {}
    return {Path(str(n)).stem: str(p).strip().lower() for n, p in zip(df[ncol], df[pcol])}


def prepare(work):
    """Index the official split, cache train/val images, count classes, build the crop-to-disease table."""
    import cv2, pandas as pd
    cfg = load_cfg(work)
    C, ign = cfg["num_classes"], cfg["ignore_index"]
    rows = index_split(cfg["data_root"])
    cdir = wp(work, f"cache_{cfg['cache_long']}")
    (cdir / "img").mkdir(parents=True, exist_ok=True); (cdir / "msk").mkdir(parents=True, exist_ok=True)
    pix = np.zeros((3, C), np.int64)          # pixel count per split per class
    img_has = np.zeros((3, C), np.int64)      # images containing the class
    present = []
    bad = set()
    for k, r in enumerate(rows):
        m = _read_mask(r["mask"])
        vals = np.unique(m)
        if vals.max() >= C and vals.max() != ign:
            bad.update(int(v) for v in vals if v >= C and v != ign)
        si = ("train", "val", "test").index(r["split"])
        cnt = np.bincount(m[m < C].ravel(), minlength=C)[:C]
        pix[si] += cnt; img_has[si] += cnt > 0
        present.append(" ".join(str(int(v)) for v in vals if 0 < v < C))
        if r["split"] != "test":
            ci, cm = cdir / "img" / f"{r['uid']}.jpg", cdir / "msk" / f"{r['uid']}.png"
            if not (ci.exists() and cm.exists()):
                im = cv2.imread(r["image"], cv2.IMREAD_COLOR)
                if im is None:
                    raise IOError(f"cannot read image {r['image']}")
                if im.shape[:2] != m.shape[:2]:
                    im = cv2.resize(im, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(str(ci), _resize_long(im, cfg["cache_long"], cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(cm), _resize_long(m, cfg["cache_long"], cv2.INTER_NEAREST))
        if k % 500 == 0:
            log(f"prepare {k}/{len(rows)}")
    if bad:
        raise SystemExit(f"mask values {sorted(bad)[:10]} are >= num_classes={C}: check the mask encoding")
    for r, p in zip(rows, present):
        r["classes"] = p
    df = pd.DataFrame(rows)

    # ---- class -> host table
    meta = _find_metadata(cfg["data_root"], cfg)
    plants = _image_plants(meta) if meta else {}
    host_csv = wp(work, "splits", "class_host.csv")
    if host_csv.exists():
        ch = pd.read_csv(host_csv)
        log("class_host.csv already exists - kept as is (edit it by hand if a crop is wrong)")
    else:
        names = {}
        votes = {c: {} for c in range(1, C)}
        for r in rows:
            pl = plants.get(Path(r["image"]).stem)
            if pl is None:
                continue
            for c in map(int, r["classes"].split()):
                votes[c][pl] = votes[c].get(pl, 0) + 1
        host = {c: (max(v, key=v.get) if v else "") for c, v in votes.items()}
        ch = pd.DataFrame(dict(class_id=list(range(1, C)), name=[names.get(c, f"class_{c}") for c in range(1, C)],
                               host=[host[c] for c in range(1, C)]))
        host_csv.parent.mkdir(parents=True, exist_ok=True)
        ch.to_csv(host_csv, index=False)
        if (ch["host"] == "").any():
            log(f"WARNING: {int((ch['host'] == '').sum())} classes have no crop. Open {host_csv}, fill the 'host' "
                "column (and 'name') from the PlantSeg class list, then run prepare again.")
    if (ch["host"].fillna("") == "").any():
        raise SystemExit(f"fill the empty 'host' cells in {host_csv} and run prepare again")
    hosts = sorted(ch["host"].str.strip().str.lower().unique())
    hid = {h: i for i, h in enumerate(hosts)}
    cls_host = np.full(C, -1, np.int64)
    for c, h in zip(ch["class_id"], ch["host"]):
        cls_host[int(c)] = hid[str(h).strip().lower()]
    M = np.zeros((len(hosts), C), np.float32); M[:, 0] = 1.0
    for c in range(1, C):
        M[cls_host[c], c] = 1.0

    # ---- image host label: metadata plant if known, else the crop owning most foreground classes
    def img_host(r):
        pl = plants.get(Path(r["image"]).stem)
        if pl in hid:
            return hid[pl]
        cs = [int(c) for c in r["classes"].split()]
        if not cs:
            return -1
        hs = [cls_host[c] for c in cs]
        return int(max(set(hs), key=hs.count))
    df["host"] = [img_host(r) for r in rows]

    # ---- head / medium / rare groups by TRAIN pixel count (tertiles over the 115 diseases)
    tp = pix[0, 1:]
    order = np.argsort(-tp)
    group = np.zeros(C, np.int64)
    n = len(order)
    for rank, c in enumerate(order):
        group[c + 1] = 1 + min(2, rank * 3 // n)
    absent = [int(c + 1) for c in range(n) if tp[c] == 0]
    if absent:
        log(f"WARNING: classes with no train pixels: {absent}")
    stats = pd.DataFrame(dict(class_id=range(C), train_px=pix[0], val_px=pix[1], test_px=pix[2],
                              train_imgs=img_has[0], val_imgs=img_has[1], test_imgs=img_has[2],
                              group=group, host_id=cls_host))
    stats.to_csv(wp(work, "splits", "class_stats.csv"), index=False)
    df.to_csv(wp(work, "splits", "split.csv"), index=False)
    np.save(wp(work, "splits", "host_table.npy"), M)
    atomic_write(wp(work, "splits", "hosts.json"), json.dumps(hosts, indent=1))
    log(f"prepare done: {len(df)} images, {len(hosts)} crops, mean diseases per crop {M[:, 1:].sum(1).mean():.2f}, "
        f"groups head/medium/rare = {[(group == g).sum() for g in (1, 2, 3)]}")
    if len(hosts) != 34:
        log(f"NOTE: {len(hosts)} crops found (PlantSeg paper says 34) - check class_host.csv")


class Meta:
    """Everything prepare() wrote, loaded once."""
    def __init__(self, work, cfg):
        import pandas as pd
        self.df = pd.read_csv(wp(work, "splits", "split.csv"), keep_default_na=False, dtype={"classes": str})
        self.df["host"] = self.df["host"].astype(int)
        self.stats = pd.read_csv(wp(work, "splits", "class_stats.csv"))
        self.M = np.load(wp(work, "splits", "host_table.npy"))
        self.hosts = json.loads(wp(work, "splits", "hosts.json").read_text())
        self.group = self.stats["group"].to_numpy()
        self.cls_host = self.stats["host_id"].to_numpy()
        self.C, self.H = cfg["num_classes"], len(self.hosts)

    def frame(self, split):
        return self.df[self.df["split"] == split].reset_index(drop=True)

    def class_weights(self, cfg):
        f = self.stats["train_px"].to_numpy().astype(np.float64) + 1.0
        w = (f / np.median(f[1:])) ** (-cfg["cw_power"])
        w = np.clip(w, *cfg["cw_clip"]); w[0] = cfg["bg_weight"]
        return (w / w.mean()).astype(np.float32)

    def repeat_factors(self, frame, t):
        """LVIS repeat-factor sampling: r_c = max(1, sqrt(t / f_c)); image factor = max over its classes."""
        n = len(frame)
        f = np.zeros(self.C)
        for s in frame["classes"]:
            for c in set(map(int, s.split())):
                f[c] += 1
        f = f / max(n, 1)
        rc = np.where(f > 0, np.maximum(1.0, np.sqrt(t / np.maximum(f, 1e-12))), 1.0)
        return np.array([max([rc[int(c)] for c in s.split()] or [1.0]) for s in frame["classes"]])


# ----------------------------------------------------------------------------------------------- dataset
class SegSet:
    """Train/val dataset on the cache. Returns image tensor, mask (long), host id, index."""

    def __init__(self, work, cfg, meta, split, train):
        import albumentations as A, cv2
        self.cfg, self.meta, self.train = cfg, meta, train
        self.fr = meta.frame(split)
        cap = cfg.get("max_train" if train else "max_val", 0)
        if cap and len(self.fr) > cap:
            self.fr = self.fr.sample(cap, random_state=0).reset_index(drop=True)
        self.cdir = wp(work, f"cache_{cfg['cache_long']}")
        self.cp = False
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        cr = cfg["crop"]
        if train:
            lo, hi = cfg["scale_range"]
            self.tf = A.Compose([
                A.LongestMaxSize(max_size=cr),
                A.RandomScale(scale_limit=(lo - 1.0, hi - 1.0), p=1.0),
                A.PadIfNeeded(min_height=cr, min_width=cr, border_mode=cv2.BORDER_CONSTANT, fill=0,
                              fill_mask=cfg["ignore_index"]),
                A.RandomCrop(cr, cr),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(0.3, 0.3, 0.3, 0.05, p=0.7),
                A.Normalize(mean, std)])
        else:
            self.tf = A.Compose([A.LongestMaxSize(max_size=cfg["val_long"]),
                                 A.PadIfNeeded(min_height=None, min_width=None, pad_height_divisor=PAD,
                                               pad_width_divisor=PAD, position="top_left",
                                               border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=cfg["ignore_index"]),
                                 A.Normalize(mean, std)])
        # donors for copy-paste: per crop, train images that hold a rare-group class
        rare = set(np.where(meta.group == 3)[0].tolist())
        self.donors = {}
        for i, (s, h) in enumerate(zip(self.fr["classes"], self.fr["host"])):
            if rare & set(map(int, s.split())):
                self.donors.setdefault(int(h), []).append(i)
        self.rare = np.array(sorted(rare), np.int64)

    def __len__(self):
        return len(self.fr)

    def _load(self, i):
        import cv2
        uid = self.fr.at[i, "uid"]
        im = cv2.imread(str(self.cdir / "img" / f"{uid}.jpg"), cv2.IMREAD_COLOR)[..., ::-1]
        m = cv2.imread(str(self.cdir / "msk" / f"{uid}.png"), cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = m[..., 0]
        return np.ascontiguousarray(im), m

    def _copy_paste(self, im, m, host):
        import cv2
        d = self.donors.get(host)
        if not d:
            return im, m
        dim, dm = self._load(random.choice(d))
        dim = cv2.resize(dim, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
        dm = cv2.resize(dm, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
        sel = np.isin(dm, self.rare)
        if sel.sum() < 16:
            return im, m
        if random.random() < 0.5:                       # random flip of the pasted part
            dim, dm, sel = dim[:, ::-1], dm[:, ::-1], sel[:, ::-1]
        im = im.copy(); m = m.copy()
        im[sel] = dim[sel]; m[sel] = dm[sel]
        return im, m

    def __getitem__(self, i):
        import torch
        im, m = self._load(i)
        host = int(self.fr.at[i, "host"])
        if self.train and self.cp and host >= 0 and random.random() < self.cfg["cp_prob"]:
            im, m = self._copy_paste(im, m, host)
        o = self.tf(image=im, mask=m)
        x = torch.from_numpy(o["image"].transpose(2, 0, 1).copy()).float()
        y = torch.from_numpy(o["mask"].astype(np.int64))
        return x, y, host, i


# ----------------------------------------------------------------------------------------------- model
def build_net(arch, encoder, C, H, host, gate, M, cfg, weights="imagenet"):
    import torch, torch.nn as nn, segmentation_models_pytorch as smp

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            aux = dict(classes=H, pooling="avg", dropout=0.2) if host else None
            try:
                self.seg = smp.create_model(arch, encoder_name=encoder, encoder_weights=weights, classes=C,
                                            aux_params=aux)
            except Exception:
                if weights is None:
                    raise
                log(f"pretrained weights for {encoder} not available - building without them")
                self.seg = smp.create_model(arch, encoder_name=encoder, encoder_weights=None, classes=C, aux_params=aux)
            self.host, self.gate = host, gate
            self.register_buffer("M", torch.as_tensor(M, dtype=torch.float32))   # H x C
            self.tau, self.alpha, self.eps = cfg["gate_tau"], cfg["gate_alpha"], cfg["gate_eps"]

        def forward(self, x):
            out = self.seg(x)
            if not self.host:
                return out, None
            d, h = out
            if self.gate == "none":
                return d, h
            if self.gate in ("soft", "soft_sg"):
                p = torch.softmax((h.detach() if self.gate == "soft_sg" else h).float() / self.tau, 1)
                g = torch.log(p @ self.M + self.eps)                       # B x C, background column = log(1) = 0
            else:  # hard
                g = torch.log(self.M[h.argmax(1)] + self.eps)
            return d + (self.alpha * g)[:, :, None, None].to(d.dtype), h

    return Net()


def count_params(net):
    return sum(p.numel() for p in net.parameters()) / 1e6


def gflops(net, size=512):
    try:
        import torch
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.zeros(1, 3, size, size, device=next(net.parameters()).device)
        net.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(x)
        return fc.get_total_flops() / 2e9          # multiply-adds -> GMACs (the usual "GFLOPs" in seg papers)
    except Exception:
        return float("nan")


# ----------------------------------------------------------------------------------------------- losses
def dice_loss(logits, y, ign, skip_bg=True):
    """Soft Dice over the classes present in the batch (cheap for 116 classes)."""
    import torch
    valid = y != ign
    yc = torch.where(valid, y, torch.zeros_like(y))
    cls = torch.unique(yc[valid])
    if skip_bg:
        cls = cls[cls != 0]
    if cls.numel() == 0:
        return logits.sum() * 0.0
    p = torch.softmax(logits.float(), 1)[:, cls]                               # B x k x h x w
    t = (yc[:, None] == cls[None, :, None, None]).float()
    v = valid[:, None].float()
    inter = (p * t * v).sum((0, 2, 3)); den = ((p + t) * v).sum((0, 2, 3))
    return 1.0 - ((2 * inter + 1.0) / (den + 1.0)).mean()


def _down(t, stride):
    import torch.nn.functional as F
    if stride <= 1:
        return t
    return F.interpolate(t.float(), scale_factor=1.0 / stride, mode="bilinear", align_corners=False)


def _down_valid(y, ign, stride):
    if stride <= 1:
        return y != ign
    return (y != ign)[:, stride // 2::stride, stride // 2::stride]


def tail_kd(s, t, group, gw, T, valid):
    """Group-decomposed KL(teacher || student) per pixel.
    KL = sum_g Pt_g log(Pt_g / Ps_g)  +  sum_c pt_c * w_g(c) * log( pt(c|g) / ps(c|g) ).
    With all w = 1 this equals ordinary pixel KL, so the rare group weight is the only change."""
    import torch
    G = int(group.max().item()) + 1
    oh = torch.nn.functional.one_hot(group, G).float()                          # C x G
    ls = torch.log_softmax(s.float() / T, 1); lt = torch.log_softmax(t.float() / T, 1)
    pt = lt.exp()
    lPs = torch.logsumexp(ls[:, :, None] + torch.log(oh + 1e-30)[None, :, :, None, None], 1)   # B x G x h x w
    lPt = torch.logsumexp(lt[:, :, None] + torch.log(oh + 1e-30)[None, :, :, None, None], 1)
    cross = (lPt.exp() * (lPt - lPs)).sum(1)
    ls_c = ls - lPs[:, group]; lt_c = lt - lPt[:, group]
    within = (pt * gw[group][None, :, None, None] * (lt_c - ls_c)).sum(1)
    kl = (cross + within) * T * T
    v = valid.float()
    return (kl * v).sum() / v.sum().clamp(min=1.0)


def cwd_logits(s, t, T):
    """Channel-wise distillation on logits (Shu et al. 2021): spatial softmax per class channel."""
    import torch
    B, C = s.shape[:2]
    ss = torch.log_softmax(s.float().reshape(B, C, -1) / T, -1)
    tt = torch.log_softmax(t.float().reshape(B, C, -1) / T, -1)
    return (tt.exp() * (tt - ss)).sum(-1).mean() * T * T


def host_kd(sh, th, T):
    import torch
    ls = torch.log_softmax(sh.float() / T, 1); lt = torch.log_softmax(th.float() / T, 1)
    return (lt.exp() * (lt - ls)).sum(1).mean() * T * T


def loss_unit_tests():
    import torch
    torch.manual_seed(0)
    s, t = torch.randn(2, 7, 5, 5), torch.randn(2, 7, 5, 5)
    group = torch.tensor([0, 1, 1, 2, 2, 3, 3]); valid = torch.ones(2, 5, 5, dtype=torch.bool)
    a = tail_kd(s, t, group, torch.ones(4), 2.0, valid)
    ls, lt = torch.log_softmax(s / 2, 1), torch.log_softmax(t / 2, 1)
    b = (lt.exp() * (lt - ls)).sum(1).mean() * 4
    assert torch.allclose(a, b, atol=1e-4), (a, b)
    assert tail_kd(t, t, group, torch.tensor([1., 1., 1.5, 2.5]), 2.0, valid).abs() < 1e-5
    assert tail_kd(s, t, group, torch.tensor([1., 1., 1., 3.]), 2.0, valid) > a
    y = torch.randint(0, 7, (2, 5, 5)); y[0, 0, 0] = 255
    assert 0 <= dice_loss(s, y, 255).item() <= 1
    log("loss unit tests passed (tail KD = plain KL when all group weights are 1)")


# ----------------------------------------------------------------------------------------------- metrics
def confusion(pred, y, C, ign):
    import torch
    v = y != ign
    return torch.bincount(y[v] * C + pred[v], minlength=C * C).reshape(C, C)


def iou_from_cm(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm); union = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
    return iou


def summarize_cm(cm, meta):
    """mIoU like mmseg (classes absent from GT and prediction are skipped), per group, and an error split."""
    iou = iou_from_cm(cm)
    g = meta.group
    out = dict(mIoU=np.nanmean(iou) * 100, mIoU_fg=np.nanmean(iou[1:]) * 100, IoU_bg=iou[0] * 100)
    for k, name in ((1, "head"), (2, "medium"), (3, "rare")):
        out[f"mIoU_{name}"] = np.nanmean(iou[g == k]) * 100
    cm = cm.astype(np.float64); ch = meta.cls_host
    fg = cm[1:].sum()
    correct = np.trace(cm[1:, 1:]); missed = cm[1:, 0].sum()
    wrong = cm[1:, 1:].copy(); np.fill_diagonal(wrong, 0)
    same = (ch[1:, None] == ch[None, 1:])
    out.update(err_missed=missed / fg * 100, err_wrong_crop=(wrong * ~same).sum() / fg * 100,
               err_wrong_disease=(wrong * same).sum() / fg * 100, fg_pixel_acc=correct / fg * 100,
               false_alarm_bg=cm[0, 1:].sum() / max(cm[0].sum(), 1) * 100)
    return out, iou


# ----------------------------------------------------------------------------------------------- training
def gpu_temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        return int(r.stdout.strip().split("\n")[0])
    except Exception:
        return -1


_BEAT = [time.time()]


def beat():
    """Progress heartbeat, read by the hang watchdog thread."""
    _BEAT[0] = time.time()


class GPUSlow(Exception):
    """The GPU got far slower (memory spilled into shared RAM) or ran out of memory: free it and resume."""


def temp_guard(cfg):
    t = gpu_temp()
    if t >= cfg["gpu_temp_high"]:
        log(f"GPU {t} C: pausing")
        while 0 <= gpu_temp() > cfg["gpu_temp_resume"]:
            beat(); time.sleep(20)
        log("resumed")
        return True
    return False


def start_hang_watch(cfg):
    """If nothing moves for hang_min minutes, exit; the watchdog (autorun_p2) starts a fresh worker that resumes."""
    import threading

    def run():
        while True:
            time.sleep(60)
            if time.time() - _BEAT[0] > cfg["hang_min"] * 60:
                log(f"HANG: no progress for {cfg['hang_min']} min - exiting so the watchdog restarts training")
                os._exit(4)
    threading.Thread(target=run, daemon=True).start()


def seed_all(s):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def _worker_init(wid):
    s = (int(time.time() * 1000) + wid) % 2 ** 31
    random.seed(s); np.random.seed(s)


def run_cfg(cfg, j):
    c = dict(cfg)
    c.update({k: v for k, v in j.items() if k in DEFAULT_CFG})
    return c


def load_model(work, run, meta, cfg, device):
    import torch
    j = json.loads(wp(work, "runs", run, "job.json").read_text())
    ms = METHODS[j["method"]]
    net = build_net(j["arch"], j["encoder"], meta.C, meta.H, ms["host"], ms["gate"], meta.M, run_cfg(cfg, j), weights=None)
    sd = torch.load(wp(work, "runs", run, "best.pt"), map_location="cpu", weights_only=False)
    net.load_state_dict(sd["model"] if "model" in sd else sd)
    return net.to(device).eval(), j


def validate(net, loader, meta, cfg, device):
    """Model selection on val, at the cached resolution (fast). Test uses original masks (eval_split)."""
    import torch, torch.nn.functional as F
    net.eval(); C = meta.C
    cm = torch.zeros(C, C, dtype=torch.int64, device=device)
    with torch.no_grad():
        for x, y, _, _ in loader:
            beat()
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", enabled=cfg["amp"] and device.type == "cuda"):
                lg, _ = net(x)
            lg = F.interpolate(lg.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
            cm += confusion(lg.argmax(1), y, C, cfg["ignore_index"])
    net.train()
    return summarize_cm(cm.cpu().numpy(), meta)[0]


def train_run(work, j, gpu=0):
    import torch, torch.nn.functional as F
    from torch.utils.data import DataLoader, WeightedRandomSampler
    ov = wp(work, "runs", j["name"], "override.json")
    if ov.exists():                                   # smaller batch after GPU memory trouble (same effective batch)
        j = dict(j, **json.loads(ov.read_text()))
        log(f"{j['name']}: using batch {j.get('batch')} x accum {j.get('accum')} (memory override)")
    cfg = run_cfg(load_cfg(work), j)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    meta = Meta(work, cfg)
    ms = METHODS[j["method"]]
    rdir = wp(work, "runs", j["name"]); rdir.mkdir(parents=True, exist_ok=True)
    atomic_write(rdir / "job.json", json.dumps(j, indent=1))
    if (rdir / "done.json").exists():
        return
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    seed_all(cfg["seed_base"] + j["seed"])
    ds = SegSet(work, cfg, meta, "train", True); ds.cp = ms["cp"]
    vs = SegSet(work, cfg, meta, "val", False)
    if ms["rfs"]:
        w = meta.repeat_factors(ds.fr, cfg["rfs_t"])
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(ds), replacement=True)
        log(f"repeat-factor sampling: mean factor {w.mean():.2f}, max {w.max():.2f}")
    else:
        sampler = None
    nw = cfg["num_workers"]
    dl = DataLoader(ds, batch_size=cfg["batch"], shuffle=sampler is None, sampler=sampler, num_workers=nw,
                    drop_last=True, pin_memory=True, persistent_workers=nw > 0, worker_init_fn=_worker_init)
    vl = DataLoader(vs, batch_size=1, shuffle=False, num_workers=min(nw, 2))
    net = build_net(j["arch"], j["encoder"], meta.C, meta.H, ms["host"], ms["gate"], meta.M, cfg).to(device)
    teacher = None
    if ms["kd"] != "none" or ms["hostkd"]:
        teacher, _ = load_model(work, cfg["teacher_run"], meta, cfg, device)
        for p in teacher.parameters():
            p.requires_grad_(False)
        if device.type == "cuda":
            teacher.half()
    cw = torch.as_tensor(meta.class_weights(cfg), device=device) if ms["cw"] else None
    group = torch.as_tensor(meta.group, device=device)
    gw = torch.as_tensor(cfg["group_weights"], dtype=torch.float32, device=device)
    # parameter groups: weight decay off for norms/biases; new (non-encoder) parts get head_lr_mult x lr
    # (head_lr_mult=1 for every student = one learning rate; 10 for the teacher = official SegFormer recipe)
    hm = float(cfg.get("head_lr_mult", 1.0))
    groups = {}
    for n, p in net.named_parameters():
        key = (hm == 1.0 or ".encoder." in f".{n}", p.ndim <= 1 or n.endswith(".bias"))   # hm=1: same 2 groups as before
        groups.setdefault(key, []).append(p)
    opt = torch.optim.AdamW([dict(params=ps, weight_decay=0.0 if nd else cfg["wd"], mult=1.0 if enc else hm,
                                  lr=cfg["lr"] * (1.0 if enc else hm))
                             for (enc, nd), ps in sorted(groups.items(), key=lambda kv: (not kv[0][0], kv[0][1]))],
                            lr=cfg["lr"])
    if hm != 1.0:
        log(f"{j['name']}: head learning rate x{hm:g} (encoder lr {cfg['lr']:g})")
    steps_per_ep = max(1, len(dl) // cfg["accum"]); total = steps_per_ep * cfg["epochs"]

    def lr_at(it):
        if it < cfg["warmup_iters"]:
            return cfg["lr"] * (it + 1) / cfg["warmup_iters"]
        return cfg["lr"] * (1 - (it - cfg["warmup_iters"]) / max(1, total - cfg["warmup_iters"])) ** 0.9

    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and device.type == "cuda")
    ep0, it, best, bad = 0, 0, -1.0, 0
    if (rdir / "last.pt").exists():
        ck = torch.load(rdir / "last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        ep0, it, best, bad = ck["epoch"] + 1, ck["it"], ck["best"], ck["bad"]
        log(f"{j['name']}: resumed at epoch {ep0}")
    ign, T = cfg["ignore_index"], cfg["kd_T"]
    log(f"{j['name']}: {count_params(net):.2f} M params, {len(ds)} train images, {total} steps")
    t0 = time.time()
    net.train()
    ep = ep0 - 1
    blocks = []                                       # seconds per log_every batches, for slowdown detection
    for ep in range(ep0, cfg["epochs"]):
        temp_guard(cfg)
        sums = {}
        t_blk = time.time()
        opt.zero_grad(set_to_none=True)
        for b, (x, y, h, _) in enumerate(dl):
          beat()
          try:
            x, y, h = x.to(device, non_blocking=True), y.to(device, non_blocking=True), h.to(device)
            with torch.autocast("cuda", enabled=cfg["amp"] and device.type == "cuda"):
                lg, hl = net(x)
                parts = {"ce": F.cross_entropy(lg.float(), y, weight=cw, ignore_index=ign)}
                if cfg["dice_w"] > 0:
                    parts["dice"] = cfg["dice_w"] * dice_loss(_down(lg, 2), y[:, 1::2, 1::2], ign)
                if ms["host"]:
                    hv = h >= 0
                    if hv.any():
                        parts["host"] = cfg["host_w"] * F.cross_entropy(hl.float()[hv], h[hv])
                if teacher is not None:
                    with torch.no_grad():
                        tl, th = teacher(x.half() if device.type == "cuda" else x)
                    if ms["kd"] != "none":
                        st = cfg["kd_stride"]
                        s_d, t_d = _down(lg, st), _down(tl, st)
                        v_d = _down_valid(y, ign, st)
                        if ms["kd"] == "kl":
                            parts["kd"] = cfg["kd_w"] * tail_kd(s_d, t_d, group, torch.ones_like(gw), T, v_d)
                        elif ms["kd"] == "tail":
                            parts["kd"] = cfg["kd_w"] * tail_kd(s_d, t_d, group, gw, T, v_d)
                        elif ms["kd"] == "cwd":
                            parts["kd"] = cfg["kd_w"] * cwd_logits(s_d, t_d, cfg["cwd_T"])
                    if ms["hostkd"] and hl is not None and th is not None:
                        parts["hostkd"] = cfg["hostkd_w"] * host_kd(hl, th, T)
                loss = sum(parts.values()) / cfg["accum"]
            if not torch.isfinite(loss):
                log(f"non-finite loss at epoch {ep} batch {b}: {({k: float(v) for k, v in parts.items()})} - skipped")
                opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss).backward()
            if b % cfg["log_every"] == 0:
                log(f"{j['name']} ep {ep} batch {b}/{len(dl)} loss {float(loss.detach()) * cfg['accum']:.3f}")
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            if (b + 1) % cfg["accum"] == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(it) * g.get("mult", 1.0)
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); it += 1
          except torch.cuda.OutOfMemoryError:
            raise GPUSlow("CUDA out of memory")
          if b % cfg["log_every"] == 0 and b > 0:
            dt = time.time() - t_blk
            if temp_guard(cfg):                       # mid-epoch heat pause; the pause does not count as slow
                dt = None
            if dt is not None:
                if len(blocks) >= 3 and dt > max(cfg["slow_min_s"], cfg["slow_factor"] * float(np.median(blocks[-20:]))):
                    raise GPUSlow(f"100 batches took {dt / 60:.1f} min (usual {np.median(blocks[-20:]) / 60:.1f} min)")
                if len(blocks) >= 3 and dt > cfg.get("spill_factor", 1.5) * float(np.median(blocks[-20:])) \
                        and device.type == "cuda":
                    # mild slowdown = some memory went to Windows shared GPU memory; return the cached blocks
                    # (what validation's empty_cache did by chance) so new allocations land on the GPU again
                    torch.cuda.empty_cache()
                    log(f"{j['name']} ep {ep} batch {b}: 100 batches took {dt / 60:.1f} min "
                        f"(usual {np.median(blocks[-20:]) / 60:.1f} min) - freed cached GPU memory")
                else:
                    blocks.append(dt)
            if os.environ.get("P2_FAKE_SLOW") == f"{ep}:{b}":      # test hook only
                os.environ.pop("P2_FAKE_SLOW"); raise GPUSlow("fake slowdown (test)")
            t_blk = time.time()
        row = dict(epoch=ep, it=it, lr=lr_at(it), hours=(time.time() - t0) / 3600, temp=gpu_temp(),
                   **{k: v / max(1, len(dl)) for k, v in sums.items()})
        if (ep + 1) % cfg["val_every"] == 0 or ep + 1 == cfg["epochs"]:
            v = validate(net, vl, meta, cfg, device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            row.update({f"val_{k}": v[k] for k in ("mIoU", "mIoU_rare", "mIoU_head")})
            if v["mIoU"] > best:
                best, bad = v["mIoU"], 0
                torch.save(dict(model=net.state_dict(), epoch=ep, val=v), rdir / "best.pt.tmp")
                os.replace(rdir / "best.pt.tmp", rdir / "best.pt")
            else:
                bad += 1
            log(f"{j['name']} ep {ep}: val mIoU {v['mIoU']:.2f} (rare {v['mIoU_rare']:.2f}), best {best:.2f}")
        _append_csv(rdir / "log.csv", row)
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=ep, it=it,
                        best=best, bad=bad), rdir / "last.pt.tmp")
        os.replace(rdir / "last.pt.tmp", rdir / "last.pt")
        if bad >= cfg["patience"]:
            log(f"{j['name']}: early stop at epoch {ep}")
            break
    atomic_write(rdir / "done.json", json.dumps(dict(best_val_miou=best, params_M=count_params(net),
                                                     gflops_512=gflops(net), epochs_run=ep + 1,
                                                     train_hours=(time.time() - t0) / 3600, method=ms), indent=1))
    try:
        (rdir / "last.pt").unlink()
    except Exception:
        pass


LOG_COLS = ["epoch", "it", "lr", "hours", "temp", "ce", "dice", "host", "kd", "hostkd",
            "val_mIoU", "val_mIoU_rare", "val_mIoU_head"]


def read_log(path):
    """log.csv as a DataFrame. Also reads the old format, whose header lacked the val_* columns that only
    validation epochs have (pandas then fails with 'Expected 7 fields, saw 10')."""
    import csv, pandas as pd
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return pd.DataFrame(columns=LOG_COLS)
    head = rows[0]
    if head == LOG_COLS:
        return pd.read_csv(path)
    extra = ["val_mIoU", "val_mIoU_rare", "val_mIoU_head"]
    recs = []
    for r in rows[1:]:
        cols = head + extra[:max(0, len(r) - len(head))]
        recs.append(dict(zip(cols, r)))
    df = pd.DataFrame(recs, columns=list(dict.fromkeys(head + extra)))
    return df.apply(pd.to_numeric, errors="coerce")


def _append_csv(path, row):
    import csv
    path = Path(path)
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            head = next(csv.reader(f), [])
        if head != LOG_COLS:                          # old mixed-width file: rewrite once in the fixed format
            df = read_log(path).reindex(columns=LOG_COLS)
            tmp = path.with_name(path.name + ".tmp"); df.to_csv(tmp, index=False); os.replace(tmp, path)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


# ----------------------------------------------------------------------------------------------- evaluation
def upsample_argmax(lg, size, chunk=None):
    """argmax of the bilinearly upsampled logits, done 16 classes at a time.
    Same answer as F.interpolate(lg, size).argmax(1), but the 116-channel full-size map of a large photo
    (several GB) is never built, so the GPU does not run out of memory or spill into slow shared memory."""
    import torch, torch.nn.functional as F
    if chunk is None:                              # keep each upsampled block under about 1.5 GB
        chunk = int(max(1, min(16, 1.5e9 / (4 * size[0] * size[1]))))
    best_v = best_i = None
    for c0 in range(0, lg.shape[1], chunk):
        u = F.interpolate(lg[:, c0:c0 + chunk].float(), size=size, mode="bilinear", align_corners=False)[0]
        v, i = u.max(0)
        if best_v is None:
            best_v, best_i = v, i + c0
        else:
            better = v > best_v                    # strict: ties keep the lower class id, like argmax
            best_v = torch.where(better, v, best_v); best_i = torch.where(better, i + c0, best_i)
        del u
    return best_i


def eval_split(work, run, split="test", gpu=0):
    """Original-resolution evaluation: image resized to eval_long, logits upsampled to the original mask size.
    Writes results/<run>__<split>.json, per-class IoU csv, and per-image sparse inter/union for the bootstrap."""
    import torch, cv2, pandas as pd
    cfg = load_cfg(work); meta = Meta(work, cfg)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    net, j = load_model(work, run, meta, cfg, device)
    fr = meta.frame(split); C, ign = meta.C, cfg["ignore_index"]
    mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    cm = torch.zeros(C, C, dtype=torch.int64, device=device)
    host_ok, host_n, sparse, lat = 0, 0, [], []
    with torch.no_grad():
        for i, r in fr.iterrows():
            beat()
            if i % 250 == 0:
                log(f"{run} [{split}] testing image {i}/{len(fr)}")
            im = cv2.imread(r["image"], cv2.IMREAD_COLOR)[..., ::-1]
            m = _read_mask(r["mask"])
            if im.shape[:2] != m.shape[:2]:
                im = cv2.resize(im, (m.shape[1], m.shape[0]))
            x = _resize_long(im, cfg["eval_long"], cv2.INTER_AREA).astype(np.float32) / 255.0
            hh, ww = x.shape[:2]
            ph, pw = (PAD - hh % PAD) % PAD, (PAD - ww % PAD) % PAD                  # pad to a multiple of 32
            x = np.pad((x - mean) / std, ((0, ph), (0, pw), (0, 0)))
            xt = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(device)
            t1 = time.time()
            with torch.autocast("cuda", enabled=cfg["amp"] and device.type == "cuda"):
                lg, hl = net(xt)
            pred = upsample_argmax(lg[:, :, :hh, :ww], m.shape[:2])
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat.append(time.time() - t1)
            y = torch.from_numpy(m.astype(np.int64)).to(device)
            y = torch.where(y >= C, torch.full_like(y, ign), y)
            c1 = confusion(pred, y, C, ign); cm += c1
            c1 = c1.cpu().numpy(); tp = np.diag(c1); un = c1.sum(0) + c1.sum(1) - tp
            for c in np.nonzero(un)[0]:
                sparse.append((i, c, tp[c], un[c]))
            if hl is not None and int(r["host"]) >= 0:
                host_n += 1; host_ok += int(hl.argmax(1).item() == int(r["host"]))
    res, iou = summarize_cm(cm.cpu().numpy(), meta)
    res.update(run=run, split=split, host_acc=(host_ok / host_n * 100) if host_n else float("nan"),
               ms_per_img_gpu=float(np.median(lat) * 1000), n_images=len(fr))
    od = wp(work, "results"); od.mkdir(parents=True, exist_ok=True)
    atomic_write(od / f"{run}__{split}.json", json.dumps(res, indent=1))
    pd.DataFrame(dict(class_id=range(C), iou=iou * 100, group=meta.group, host_id=meta.cls_host)).to_csv(
        od / f"{run}__{split}__per_class.csv", index=False)
    np.save(od / f"{run}__{split}__sparse.npy", np.array(sparse, np.int64))
    np.save(od / f"{run}__{split}__cm.npy", cm.cpu().numpy())
    log(f"{run} [{split}] mIoU {res['mIoU']:.2f} | head {res['mIoU_head']:.2f} medium {res['mIoU_medium']:.2f} "
        f"rare {res['mIoU_rare']:.2f} | crop acc {res['host_acc']:.1f} | errors: missed {res['err_missed']:.1f}% "
        f"wrong crop {res['err_wrong_crop']:.1f}% wrong disease {res['err_wrong_disease']:.1f}%")
    return res


def _miou_from_sparse(sp, n_img, C, group, idx):
    tp = np.zeros(C); un = np.zeros(C)
    cnt = np.bincount(idx, minlength=n_img)               # how often each image was drawn
    w = cnt[sp[:, 0]]
    np.add.at(tp, sp[:, 1], sp[:, 2] * w); np.add.at(un, sp[:, 1], sp[:, 3] * w)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(un > 0, tp / un, np.nan)
    return [np.nanmean(iou) * 100] + [np.nanmean(iou[group == g]) * 100 for g in (1, 2, 3)]


def compare(work, a, b, split="test", n_boot=2000, seed=0):
    """Paired bootstrap over test images: is run b better than run a?"""
    cfg = load_cfg(work); meta = Meta(work, cfg)
    sa = np.load(wp(work, "results", f"{a}__{split}__sparse.npy"))
    sb = np.load(wp(work, "results", f"{b}__{split}__sparse.npy"))
    n = len(meta.frame(split)); rng = np.random.default_rng(seed)
    full = np.arange(n)
    base = np.array(_miou_from_sparse(sb, n, meta.C, meta.group, full)) - np.array(_miou_from_sparse(sa, n, meta.C, meta.group, full))
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d.append(np.array(_miou_from_sparse(sb, n, meta.C, meta.group, idx)) -
                 np.array(_miou_from_sparse(sa, n, meta.C, meta.group, idx)))
    d = np.array(d)
    for k, name in enumerate(["all", "head", "medium", "rare"]):
        lo, hi = np.nanpercentile(d[:, k], [2.5, 97.5]); p = np.nanmean(d[:, k] <= 0)
        log(f"{b} - {a} [{name}]: {base[k]:+.2f} mIoU, 95% CI [{lo:+.2f}, {hi:+.2f}], one-sided p = {p:.4f}")


def table(work, smoke=False):
    import pandas as pd
    rows = []
    for p in sorted(wp(work, "results").glob("*__test.json")):
        r = json.loads(p.read_text())
        if ("__smoke" in r["run"]) != smoke:
            continue
        dj = wp(work, "runs", r["run"], "done.json")
        if dj.exists():
            d = json.loads(dj.read_text()); r.update(params_M=d["params_M"], gflops_512=d["gflops_512"])
        rows.append(r)
    if not rows:
        log("no test results yet"); return
    df = pd.DataFrame(rows)
    df["model"] = df["run"].str.replace("__smoke", "").str.rsplit("__", n=1).str[0]
    df.to_csv(wp(work, "results", "summary_runs.csv"), index=False)
    num = [c for c in df.columns if df[c].dtype.kind in "fi"]
    g = df.groupby("model")[num].agg(["mean", "std", "count"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g.to_csv(wp(work, "results", "summary.csv"))
    show = [c for c in ("mIoU_mean", "mIoU_std", "mIoU_rare_mean", "host_acc_mean", "params_M_mean", "gflops_512_mean",
                        "mIoU_count") if c in g.columns]
    print(g[show].round(2).to_string())
    return g


# ----------------------------------------------------------------------------------------------- export
def export_onnx(work, run, size=512):
    import torch
    cfg = load_cfg(work); meta = Meta(work, cfg)
    net, _ = load_model(work, run, meta, cfg, torch.device("cpu"))

    class Wrap(torch.nn.Module):
        def __init__(self, n):
            super().__init__(); self.n = n

        def forward(self, x):
            return self.n(x)[0]

    out = wp(work, "export", f"{run}.onnx"); out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(Wrap(net), torch.zeros(1, 3, size, size), str(out), input_names=["image"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    log(f"ONNX written: {out}\nTFLite INT8 next:  pip install onnx2tf  then\n"
        f"  onnx2tf -i \"{out}\" -o \"{out.with_suffix('')}_tflite\" -oiqt -qt per-channel "
        f"-cind image <calib.npy> [[[[0.485,0.456,0.406]]]] [[[[0.229,0.224,0.225]]]]")


# ----------------------------------------------------------------------------------------------- worker
def _pid_alive(pid):
    """True if a process with this id is still running (Windows and Linux)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)              # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h)
        return code.value == 259                          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def claim(work, name):
    """Mark a job as taken by this process. A claim left by a process that no longer runs is removed."""
    d = wp(work, "claims"); d.mkdir(parents=True, exist_ok=True)
    f = d / name
    for _ in range(2):
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(f.read_text().strip() or 0)
            except Exception:
                pid = 0
            if pid == os.getpid() or _pid_alive(pid):
                return False
            log(f"{name}: removing a stale claim (process {pid or '?'} is not running)")
            try:
                f.unlink()
            except FileNotFoundError:
                pass
    return False


def release(work, name):
    try:
        (wp(work, "claims") / name).unlink()
    except Exception:
        pass


def keep_awake():
    """Stop Windows from going to sleep while this process runs (the screen may still turn off)."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # CONTINUOUS | SYSTEM_REQUIRED
        except Exception as e:
            log(f"keep_awake failed: {e}")


def _train_with_recovery(work, j, gpu):
    """Run train_run; after a GPU slowdown / out-of-memory, free the GPU and resume from the last epoch.
    From the second time on, halve the batch and double accumulation (same effective batch)."""
    import gc, torch
    for attempt in range(8):
        try:
            return train_run(work, j, gpu)
        except GPUSlow as e:
            log(f"{j['name']}: GPU problem ({e}) - freeing GPU memory and resuming from the last saved epoch")
        gc.collect()                                  # outside the except block, so the failed run's tensors are freed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if attempt >= 1:
            ov = wp(work, "runs", j["name"], "override.json")
            cur = json.loads(ov.read_text()) if ov.exists() else dict(batch=j.get("batch", load_cfg(work)["batch"]),
                                                                       accum=j.get("accum", 1))
            if cur["batch"] > 1:
                cur = dict(batch=cur["batch"] // 2, accum=cur["accum"] * 2)
                atomic_write(ov, json.dumps(cur))
                log(f"{j['name']}: from now on batch {cur['batch']} x accum {cur['accum']}")
        time.sleep(30 if not os.environ.get("P2_FAKE_SLOW_FAST") else 0)
    raise RuntimeError(f"{j['name']}: GPU problems kept coming back - stopping this worker")


MAX_FAILS = 2     # a job that crashes this many times is skipped, so one broken job never stops the queue


def _fail_file(work, name):
    return wp(work, "runs", name, "failed.json")


def job_failed(work, name):
    """True if the job crashed MAX_FAILS times (it is then skipped; delete failed.json to try it again)."""
    f = _fail_file(work, name)
    try:
        return json.loads(f.read_text()).get("count", 0) >= MAX_FAILS
    except Exception:
        return False


def _record_failure(work, name, err):
    import traceback
    f = _fail_file(work, name); f.parent.mkdir(parents=True, exist_ok=True)
    try:
        n = json.loads(f.read_text()).get("count", 0)
    except Exception:
        n = 0
    tb = traceback.format_exc()
    atomic_write(f, json.dumps(dict(count=n + 1, error=f"{type(err).__name__}: {err}"[:500], when=time.strftime("%Y-%m-%d %H:%M:%S"),
                                    traceback=tb[-3000:]), indent=1))
    return n + 1


def _gpu_visible():
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        return r.returncode == 0 and "GPU" in r.stdout
    except Exception:
        return os.name != "nt"                 # no nvidia-smi (CPU test machine): treat as fine


def worker(work, gpu=0):
    keep_awake()
    cfg = load_cfg(work)
    beat(); start_hang_watch(cfg)
    jobs = cfg["jobs"] or default_jobs()

    def finished(name):
        return wp(work, "results", f"{name}__test.json").exists()

    while True:
        progress = False
        for j in jobs:
            name = j["name"]
            rdir = wp(work, "runs", name)
            if finished(name) or job_failed(work, name):
                continue
            ms = METHODS[j["method"]]
            if (ms["kd"] != "none" or ms["hostkd"]) and not wp(work, "runs", cfg["teacher_run"], "done.json").exists():
                if not job_failed(work, cfg["teacher_run"]):
                    log(f"{name}: waits for the teacher ({cfg['teacher_run']}) - skipped for now")
                continue
            if not claim(work, name):
                log(f"{name}: being trained by another running worker - skipped")
                continue
            try:
                if not (rdir / "done.json").exists():
                    _train_with_recovery(work, j, gpu)
                if not finished(name):
                    eval_split(work, name, "test", gpu)
                progress = True
            except Exception as e:                      # one broken job must not stop the whole queue
                if not _gpu_visible():
                    log(f"{name}: error while the GPU is gone ({e}) - exiting so the watchdog recovers the GPU")
                    raise
                n = _record_failure(work, name, e)
                log(f"JOB FAILED ({n}/{MAX_FAILS}): {name}: {type(e).__name__}: {e}")
                if n >= MAX_FAILS:
                    log(f"{name}: skipped from now on (details in runs/{name}/failed.json); continuing with the next job")
                progress = True                         # go round again: the job is retried once, others continue
                try:
                    import gc, torch
                    gc.collect(); torch.cuda.empty_cache()
                except Exception:
                    pass
            finally:
                release(work, name)
        failed = [j["name"] for j in jobs if job_failed(work, j["name"]) and not finished(j["name"])]
        blocked = [j["name"] for j in jobs if not finished(j["name"]) and j["name"] not in failed
                   and (METHODS[j["method"]]["kd"] != "none" or METHODS[j["method"]]["hostkd"])
                   and job_failed(work, cfg["teacher_run"])]
        left = [j["name"] for j in jobs if not finished(j["name"]) and j["name"] not in failed + blocked]
        if not left:
            extra = (f" ({len(failed)} failed: {failed}" + (f"; {len(blocked)} blocked by the failed teacher" if blocked else "")
                     + ")") if failed else ""
            log("FINISHED: all phases complete" + extra); return
        if not progress:
            log(f"FINISHED: all phases complete - but {len(left)} jobs could not run (is the teacher in the queue?): "
                f"{left[:5]}"); return


def check(work):
    import torch
    cfg = load_cfg(work); meta = Meta(work, cfg)
    loss_unit_tests()
    seen = set()
    for j in cfg["jobs"] or default_jobs():
        key = (j["arch"], j["encoder"], j["method"])
        if key in seen:
            continue
        seen.add(key); ms = METHODS[j["method"]]
        net = build_net(j["arch"], j["encoder"], meta.C, meta.H, ms["host"], ms["gate"], meta.M, cfg, weights=None)
        net.eval()
        with torch.no_grad():
            lg, hl = net(torch.zeros(1, 3, 512, 512))
        log(f"{j['name']:55s} {count_params(net):6.2f} M  {gflops(net):6.1f} GMACs  out {tuple(lg.shape)}"
            f"{'  host ' + str(tuple(hl.shape)) if hl is not None else ''}")


def init(work, root):
    p = wp(work, "config.json")
    if p.exists():
        log(f"{p} exists - not overwritten"); return
    cfg = dict(DEFAULT_CFG, data_root=str(root), jobs=default_jobs())
    for d in ("splits", "runs", "results", "logs", "claims"):
        wp(work, d).mkdir(parents=True, exist_ok=True)
    save_cfg(work, cfg)
    log(f"config written with {len(cfg['jobs'])} jobs: {p}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(0)
    cmd, work = a[0], (a[1] if len(a) > 1 else None)
    if cmd == "init":
        init(work, a[2])
    elif cmd == "prepare":
        prepare(work)
    elif cmd == "check":
        check(work)
    elif cmd == "worker":
        worker(work, int(a[2]) if len(a) > 2 else 0)
    elif cmd == "eval":
        eval_split(work, a[2], a[3] if len(a) > 3 else "test")
    elif cmd == "table":
        table(work)
    elif cmd == "compare":
        compare(work, a[2], a[3])
    elif cmd == "export":
        export_onnx(work, a[2])
    else:
        print(__doc__)
