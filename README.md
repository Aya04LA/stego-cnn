# Image steganography & steganalysis: CNN track

Part of a two-person DL + CV project. This repository holds **Aya's half** (CNN track):
the shared LSB encoder/decoder, spatial CV analysis, a classical residual-histogram
detector, CNN detectors A0 → A1 → A2, and an optional localization model adapted from
the encoder-decoder (Fals-Unet) idea of El Biach et al. (2021). The RNN track
(chi-square, block features, LSTM/GRU, robustness) lives in Kaoutar's repository.

**Live demos:** [CNN track](https://stego-cnn.streamlit.app) · [RNN track](https://appapppy-fzye79rncrk8qugws945nx.streamlit.app)  
**Train on Colab:** [notebooks/train_colab.ipynb](https://colab.research.google.com/github/Aya04LA/stego-cnn/blob/main/notebooks/train_colab.ipynb)

| Research question | Answered here by |
|---|---|
| Q1. Detection at 100 / 50 / 10 % payload | `src/train_cnn.py`, `src/cv/classical.py` |
| Q2. Do high-pass inputs help a CNN? | A0 (pixels) vs A1 (KV) vs A2 (SRM bank + residual blocks) |
| Q4. Do deep models beat classical steganalysis? | residual histograms + logistic regression vs CNNs |
| **The duel:** can a hider use what the detector looks for? | `src/adaptive.py`, `src/duel.py`, [PREDICTIONS.md](PREDICTIONS.md) |
| Content analysis | accuracy on smooth vs textured images (`src/analysis.py errors`) |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
python -m pytest -q
```

Pipeline without BOSSbase (synthetic images, a few minutes on a CPU):

```bash
python -m src.build_dataset --config configs/smoke.yaml --synthetic 40
python -m src.train_cnn --config configs/cnn_smoke.yaml --overfit 8
python -m src.train_cnn --config configs/cnn_smoke.yaml --test
python -m src.cv.classical --config configs/classical_smoke.yaml
```

Real run (put BOSSbase 1.01 PGMs in `data/raw/`; check its terms of use first):

```bash
python -m src.build_dataset --config configs/dataset.yaml
python -m src.cv.classical  --config configs/classical.yaml
python -m src.train_cnn     --config configs/cnn_a0.yaml --test      # then cnn_a1, cnn_a2
python -m src.adaptive                                              # texture-adaptive twins
python -m src.duel --config configs/duel.yaml
python -m src.analysis table  --runs results/*_s* --out results/main_table.csv
python -m src.analysis errors --runs results/cnn_a1_s0 results/cnn_a2_s0
python -m src.analysis figures --splits data/splits.csv
python -m src.localize --config configs/localize_falsunet.yaml --test   # optional (6b)
streamlit run app/streamlit_app.py
```

No GPU: run the same commands from a Colab/Kaggle notebook (`!python -m src.train_cnn ...`).
The code stays in `.py` files and notebooks only call it.

## Architecture

```
src/
  stego.py          shared: LSB replacement encode/decode (frozen spec)          [Aya]
  filters.py        shared: KV + SRM high-pass bank                              [Aya]
  build_dataset.py  shared: crop, PNG, split by source, stego at 10/50/100 %     [Kaoutar]
  metrics.py        shared: AUC, TPR@5%FPR, threshold on val; pixel F1/MCC/IoU   [Kaoutar]
  utils.py          shared: config, seeds, run folders
  adaptive.py       shared: texture-adaptive placement (extension, same bit format)
  duel.py           residual hunter against adaptive hiding, four rounds + control
  cv/spatial.py     bit planes, amplified diff, residuals, texture split, PSNR/SSIM
  cv/classical.py   residual histograms + co-occurrences -> logistic regression / SVM
  models/cnn.py     A0 PlainCNN, A1 StegoCNN (KV), A2 SRMResNet
  models/localizer.py  DilatedLocalizer, FalsUNetLite (+ weighted BCE)
  train_cnn.py      pair batches, curriculum, early stopping on val AUC, error logs
  localize.py       region embedding with known masks, localization training/eval
  gradcam.py        Grad-CAM on the full-resolution first layer
  analysis.py       figures, accuracy by payload x texture, mean +- std table
app/streamlit_app.py  Hide / Reveal / Analyze (CNN score + Grad-CAM)
configs/              one YAML per experiment
tests/                pytest: stego round-trips, split leakage, metrics, model shapes, overfit
```

The files marked *shared* are identical in both repositories so each runs on its own.

### Embedding spec (agreed, frozen)
`MAGIC "STG1" (4 B) | LENGTH (4 B) | MESSAGE | CRC32 (4 B)`, one bit per pixel, payload
= used pixels / total pixels including the header. Placement `random` (permutation from
the key) or `sequential`. `decode` returns `None` when nothing valid is found and `b""`
for an empty message. The key is not encryption. Pin NumPy so a seed keeps its order.

### The duel
The hider fills the most textured quarter of the image first, in an order drawn from the key.
The texture map comes from `pixel >> 1`, which embedding never changes, so the receiver can
rebuild it. The hunter then answers: not retrained, retrained, and finally with the map. A
control gives the same extra features to a hunter of random hiding: if it gains as much as
round 4 does over round 3, the gain is not specific to adaptive hiding. Optional CNN hunter:
`python -m src.train_cnn --config configs/cnn_a2_adaptive.yaml --test`.

Our predictions were written before the first BOSSbase run of the duel. Adaptive embedding
(HUGO, WOW) and detectors that know where changes are likely are both known ideas; this is a
simple version of our own, tested against our own detectors.

### CNN design choices
* Pixels stay in 0..255 before the high-pass filter; filters are fixed buffers, not trained.
* No resizing, blur or color jitter: only flips and 90° rotations, applied identically to
  both images of a cover/stego pair. Each batch has 16 pairs from the same sources.
* No pooling in the first layers (the signal is ±1 and pooling averages it away).
* Curriculum 100 % → 50 % → 10 %, early stopping on validation AUC, threshold chosen on
  validation and frozen before the test set is read.
* A2 changes only what the plan allows compared with A1: SRM bank (7 filters) with a TLU
  clamp at ±3, residual blocks, no pooling in the first two. Same data and recipe.

### Localization, and what we borrowed from El Biach et al. (2021)
`FalsUNetLite` keeps the paper's structure: residual bottleneck encoder (1×1-3×3-1×1)
with four stages, decoder blocks of upsample + 3×3 conv + BN + ReLU concatenated with
the symmetric encoder stage, pixel-wise classification, and the class-weighted
cross-entropy of their eq. (1) with weights from the training masks; and their metrics
(pixel F1, MCC, IoU). We deliberately **drop** the ImageNet-pretrained ResNet50 and the
7×7 stride-2 stem + max-pool: they solve a different task (splicing / copy-move) where
content matters, while an LSB payload is a ±1 noise-level change that early
downsampling destroys. We start from fixed SRM residuals at full resolution instead.
The plan's `DilatedLocalizer` (no downsampling) is the baseline to compare against.

## Tradeoffs and limitations
* The CNN sees pixels; Kaoutar's RNN sees hand-made block features. The comparison is
  between two *pipelines*, not only two architectures.
* LSB replacement only. LSB matching is much harder and is listed as an
  extension. Our adaptive placement is still LSB replacement, only at chosen positions.
* Synthetic images in CI only check that the code runs end to end; they say nothing
  about detection accuracy on real photographs.
* The smooth/textured threshold is the median texture score of validation covers.

## Results

Fill from `results/` after the real BOSSbase runs (3 seeds, mean ± std). Nothing below
is filled in until it has been measured.

| Model | 100 % | 50 % | 10 % |
|---|---|---|---|
| Residual histograms + logistic regression | | | |
| CNN A0 | | | |
| CNN A1 | | | |
| CNN A2 | | | |

## Deploying the demo
Live at https://stego-cnn.streamlit.app. Streamlit Community Cloud (free): new app → this repository → `app/streamlit_app.py`.
`requirements.txt` installs CPU torch. To show a CNN score, commit a small checkpoint
and set the `STEGO_CNN_CKPT` secret/env var to its path.

## Credits
* El Biach, Iala, Laanaya, Minaoui (2021), *Encoder-decoder based convolutional neural
  networks for image forgery detection*, Multimedia Tools and Applications,
  https://doi.org/10.1007/s11042-020-10158-3
* Westfeld & Pfitzmann (1999); Fridrich & Kodovsky (2012, SRM); Ye, Ni & Yi (2017);
  Boroumand, Chen & Fridrich (2019, SRNet). Check each reference before citing.
* Dataset: BOSSbase 1.01 (not redistributed here).
