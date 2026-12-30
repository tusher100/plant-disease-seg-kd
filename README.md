# HoGTail-Seg: host-gated distillation for compact 115-class plant disease segmentation

Code for the paper *"Host-gated distillation for compact 115-class plant disease segmentation: the crop prior matters, rare-class weighting does not"* (Tusher, Nabi, Abdul Karim, Mansor, Al Farid; Multimedia University).

A 6.4 M-parameter student (EfficientViT-B1 + FPN) is trained on PlantSeg (115 diseases, 34 crops) from a SegFormer-B5 teacher with:
- a **hard host gate**: a crop head predicts the crop, and a crop-to-disease table masks diseases impossible on that crop;
- **distillation of the teacher's pixel distribution** (written as an exact group decomposition of KL, "tail-aware KD"; group weights are a single knob, and plain KL works equally well);
- **distillation of the teacher's crop prediction** (host KD), which the ablations show is essential.

## Setup
```bash
conda create -n hogtail python=3.10 -y && conda activate hogtail
pip install -r requirements.txt
```
Tested on Windows 10 with one GTX 1080 Ti (11 GB) and PyTorch with CUDA.

## Data
| Dataset | Use | Where to get it |
|---|---|---|
| PlantSeg (official split) | training and test | the PlantSeg release (Wei et al.); expects `images/{train,val,test}` and `annotations/{train,val,test}` |
| PlantDoc | independent in-the-wild test | https://github.com/pratikkayal/PlantDoc-Dataset |
| Maize NLB tiles (Wiesner-Hanks et al., 2018) | cross-dataset test | from the authors' release |

Paths are set by environment variables (defaults in brackets):
```bash
export P2_WORK=work                       # runs, caches, results [work]
export PLANTSEG_ROOT=data/plantsegv3      # [data/plantsegv3]
export PLANTDOC_ROOT=data/PlantDoc-Dataset
export NLB_ROOT=data/nlbseg_wacv_tiles
```
On Windows use `set P2_WORK=...`.

## Training and evaluation (`p2lib.py`)
```bash
python p2lib.py init    $P2_WORK $PLANTSEG_ROOT   # config.json with the full job queue
python p2lib.py prepare $P2_WORK                  # index split, cache images, class stats, crop-to-disease table
python p2lib.py check   $P2_WORK                  # build all models, print params/GMACs, loss unit tests
python p2lib.py worker  $P2_WORK 0                # train + test every job (teacher, benchmark, ablations, 3 seeds); resumes after a crash
python p2lib.py table   $P2_WORK                  # results/summary.csv
python p2lib.py compare $P2_WORK <runA> <runB>    # paired bootstrap of mIoU (all/head/medium/rare)
```
Method names in the job queue: `bal` (class-weighted CE), `host`, `gate` (soft gate), `hgate` (hard gate), `kd`, `cwd`, `tkd`, `gate_tkd` (**HoGTail-Seg**: hard gate + tail-aware KD + host KD), `gate_tkd_rfs`, `full`, `teacher`.

## Scripts (`scripts/`), run from the repository root
| Script | Paper result |
|---|---|
| `p2_ablate.py` | which parts matter: plain KL, rare weights (1,1,2,4), no host KD |
| `eval_topk_gate.py` | top-k host gate applied after training |
| `eval_plantdoc.py` | independent PlantDoc test (near-duplicates of PlantSeg removed by dHash) |
| `eval_nlb.py` | maize NLB cross-dataset test |
| `make_paper_assets.py`, `make_qualitative.py` | per-image analysis and qualitative figure |
| `bench_latency.py` | CPU/GPU latency |
| `export_student_mobile.py`, `conv_tflite.py`, `eval_int8.py`, `phone_bench.py` | ONNX/TFLite export, INT8 check, Android benchmark (needs `adb` and a TFLite conversion env set in `TFLITE_ENV`) |

## Main results (PlantSeg test, 3 seeds)
| Model | Params | mIoU | Rare mIoU |
|---|---|---|---|
| Class-balanced student | 6.4 M | 38.09 | 32.15 |
| **HoGTail-Seg** | 6.4 M | **40.88 ± 0.30** | **36.12** |
| SegFormer-B5 teacher | 82.0 M | 41.56 | 36.68 |

## Citation
If you use this code, please cite the paper (details will be added on publication).

## License
MIT (see `LICENSE`).
"# plant-disease-seg-kd" 
