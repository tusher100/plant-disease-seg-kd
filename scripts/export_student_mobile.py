r"""Re-export HoGTail-Seg to ONNX for TFLite: the FPN merge (stack + sum) is replaced by plain additions
(identical result, verified below), because onnx2tf mis-handles the stacked tensor's layout."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib as L
WORK = os.environ.get("P2_WORK", "work"); OUT = os.path.join(WORK, "p2_extras", "student_mobile.onnx")
cfg = L.load_cfg(WORK); meta = L.Meta(WORK, cfg)
net, _ = L.load_model(WORK, "fpn_efficientvit_b1__gate_tkd__s0", meta, cfg, torch.device("cpu")); net.eval()
x = torch.randn(1, 3, 512, 512)
with torch.no_grad(): ref = net(x)[0]
n = 0
for m in net.modules():
    if type(m).__name__ == "MergeBlock":
        def fwd(self, xs):
            out = xs[0]
            for t in xs[1:]: out = out + t
            return out
        m.forward = fwd.__get__(m); n += 1
with torch.no_grad(): new = net(x)[0]
print("patched merge blocks:", n, "max abs diff:", float((ref - new).abs().max()), flush=True)
class Wrap(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, x): return s.n(x)[0]
torch.onnx.export(Wrap(net), x, OUT, input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False)
print("saved", OUT, flush=True)
