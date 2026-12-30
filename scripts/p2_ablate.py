r"""Extra ablations for Paper 2 (seed 0 each, same pipeline as the paper). In order of importance:
  1. hgate_kl    : hard gate + plain pixel KL (all group weights 1) + host KD  -> isolates the tail weighting
  2. gate_tkd_nh : HoGTail-Seg without host KD                                 -> is host KD needed?
  3. gate_tkd_w4 : HoGTail-Seg with stronger rare weights (1, 1, 2, 4)         -> weight sensitivity
Each run takes about 1.5 days on the GTX 1080 Ti; the script resumes after a crash or restart (run the .bat again).
After each run it tests it and writes a paired bootstrap against HoGTail-Seg seed 0 to p2_extras\ablate_log.txt."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib as L

WORK = os.environ.get("P2_WORK", "work")
B = getattr(L, "_BASE", dict(cw=False, host=False, gate="none", kd="none", hostkd=False, rfs=False, cp=False))
L.METHODS.update({
    "hgate_kl":    dict(B, cw=True, host=True, gate="hard", kd="kl", hostkd=True),
    "gate_tkd_nh": dict(B, cw=True, host=True, gate="hard", kd="tail", hostkd=False),
    "gate_tkd_w4": dict(B, cw=True, host=True, gate="hard", kd="tail", hostkd=True),
})
ENC = ("fpn", "tu-efficientvit_b1")
JOBS = [L.job(*ENC, "hgate_kl", 0), L.job(*ENC, "gate_tkd_nh", 0),
        L.job(*ENC, "gate_tkd_w4", 0, group_weights=[1.0, 1.0, 2.0, 4.0])]
REF = "fpn_efficientvit_b1__gate_tkd__s0"

def main():
    for j in JOBS:
        name = j["name"]
        if not L.wp(WORK, "results", f"{name}__test.json").exists():
            L.log(f"=== {name}")
            L.train_run(WORK, j, 0)
            L.eval_split(WORK, name, "test", 0)
        L.compare(WORK, name, REF)          # positive = HoGTail-Seg better than this variant
    L.log("ALL ABLATIONS DONE")


if __name__ == "__main__":
    main()
