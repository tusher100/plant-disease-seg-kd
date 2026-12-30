r"""Qualitative figure for Paper 2 (Fig. qual). Run on the lab PC, from the repository root:
    python make_qualitative.py
Writes $P2_WORK\figures\fig4_qualitative.png (image | ground truth | class-weighted | HoGTail-Seg | teacher).
Safe to run while training: it uses the GPU only briefly (or pass --cpu).
"""
import os
import sys, numpy as np, cv2, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib as L

WORK = os.environ.get("P2_WORK", "work")
ROOT = os.environ.get("PLANTSEG_ROOT", "data/plantsegv3")
RUNS = [("Class-weighted", "fpn_efficientvit_b1__bal__s0"),
        ("HoGTail-Seg", "fpn_efficientvit_b1__gate_tkd__s0"),
        ("Teacher", "teacher-segformer_mit_b5__teacher__s0")]
IMGS = ["wheat_head_scab_Baidu_0137", "corn_smut_google_0013", "apple_mosaic_virus_43",
        "maple_tar_spot_google_0033", "banana_cigar_end_rot_Bing_0007", "raspberry_gray_mold_Bing_0039"]

dev = torch.device("cpu" if "--cpu" in sys.argv or not torch.cuda.is_available() else "cuda")
cfg = L.load_cfg(WORK); meta = L.Meta(WORK, cfg)
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
rng = np.random.default_rng(0); pal = rng.integers(40, 255, (256, 3)).astype(np.uint8); pal[0] = 0; pal[255] = 255


def predict(net, im, shape):
    x = L._resize_long(im, cfg["eval_long"], cv2.INTER_AREA).astype(np.float32) / 255.0
    hh, ww = x.shape[:2]; ph, pw = (32 - hh % 32) % 32, (32 - ww % 32) % 32
    x = np.pad((x - mean) / std, ((0, ph), (0, pw), (0, 0)))
    with torch.no_grad():
        lg, _ = net(torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(dev))
    return L.upsample_argmax(lg[:, :, :hh, :ww].float(), shape).cpu().numpy()


def show(im, m):
    o = im.copy(); fg = (m > 0) & (m < 255)
    o[fg] = (0.45 * o[fg] + 0.55 * pal[m[fg]]).astype(np.uint8)
    return o


preds = {}
for name, run in RUNS:
    net, _ = L.load_model(WORK, run, meta, cfg, dev)
    for s in IMGS:
        im = cv2.imread(fr"{ROOT}\images\test\{s}.jpg")[..., ::-1].copy()
        m = L._read_mask(fr"{ROOT}\annotations\test\{s}.png")
        if im.shape[:2] != m.shape: im = cv2.resize(im, (m.shape[1], m.shape[0]))
        preds[(run, s)] = predict(net, im, m.shape)
    del net; torch.cuda.empty_cache()

cols = ["Image", "Ground truth"] + [n for n, _ in RUNS]
fig, axs = plt.subplots(len(IMGS), len(cols), figsize=(6.5, 1.25 * len(IMGS)), gridspec_kw=dict(wspace=0.03, hspace=0.03))
for i, s in enumerate(IMGS):
    im = cv2.imread(fr"{ROOT}\images\test\{s}.jpg")[..., ::-1].copy()
    m = L._read_mask(fr"{ROOT}\annotations\test\{s}.png")
    if im.shape[:2] != m.shape: im = cv2.resize(im, (m.shape[1], m.shape[0]))
    panels = [im, show(im, m)] + [show(im, preds[(r, s)].astype(np.int64)) for _, r in RUNS]
    for j, p in enumerate(panels):
        axs[i, j].imshow(p); axs[i, j].axis("off")
        if i == 0: axs[i, j].set_title(cols[j], fontsize=8)
out = fr"{WORK}\p2_extras\fig4_qualitative.png"
fig.savefig(out, dpi=250, bbox_inches="tight"); print("saved", out)
