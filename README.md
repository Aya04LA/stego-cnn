# Hidden in Pixels: finding data hidden in photos

You can hide data in the last bit of each pixel, and nobody sees a difference. This project asks
what a detector must look at to notice it.

**Main result:** a formula from 2003 beats everything we trained. When 10 % of the pixels are used, Sample
Pairs Analysis reaches a test AUC of 0.953. Our best trained detector reaches 0.788, and it is a simple
model, not a CNN. The CNNs had only short runs (one seed, at most 3 epochs per stage), so their scores
are preliminary.

![Data hidden in one square of a photo, and where two methods think it is](docs/where-is-it.png)

**[Live demo](https://stego-cnn.streamlit.app/?lang=en)** (English and French) · [Kaoutar's demo](https://stego-rnn.streamlit.app) · [Train on Colab](https://colab.research.google.com/github/Aya04LA/stego-cnn/blob/main/notebooks/train_colab.ipynb)

This is one half of a two-person project.

* **Aya (this repository):** the residual-noise detector, three CNNs (A0, A1, A2), a network that maps
  where data is hidden, and [the duel](#the-duel), where the hider adapts to the detector.
* **Kaoutar ([stego-rnn](https://github.com/K40ut4r/stego-rnn)):** Sample Pairs Analysis, chi-square, and
  recurrent networks (LSTM, GRU).

## Results

Test AUC on 300 BOSSbase images and their stego versions, random placement.

| Model | 100 % | 50 % | 10 % | Status |
|---|---|---|---|---|
| **Sample Pairs Analysis (2003), no training** | **1.000** | **1.000** | **0.953** | no training |
| Residual histograms + logistic regression | 0.9999 | 0.992 | 0.788 | no training seed, so no spread |
| CNN A0 | 0.507 | 0.529 | 0.518 | **preliminary** |
| CNN A1 | 0.957 | 0.895 | 0.639 | **preliminary** |
| CNN A2 | 0.993 | 0.976 | 0.772 | **preliminary** |

*Preliminary* = one seed, at most 3 epochs per stage. In these short runs the simple baseline is
ahead of every CNN, though only just at 10 % (0.788 against 0.772). Full runs with 3 seeds have not been done, so these rows do not show the limit of the CNNs.

**The strongest detector is not one of our networks.** Sample Pairs Analysis (Dumitrescu et al., 2003)
is a formula made for LSB replacement. It needs no training and reaches 0.953 [0.935, 0.971] at 10 %,
far above everything we trained (best: 0.788). Kaoutar implemented it, after the other results were
known. When the hiding rule is known, the right statistic beats learning here. It says nothing
about other rules, such as LSB matching, that this formula was not made for.

### Finding where the data is

Test photos with random bits in one rectangle (a quarter of the photos stay clean). Threshold and
window were chosen on validation.

| Method | Pixel F1 | MCC | Pixels marked in photos with nothing hidden | Status |
|---|---|---|---|---|
| Sample Pairs Analysis in a sliding window (Kaoutar's) | **0.833** | 0.793 | 1.6 % | no training |
| FalsUNetLite | 0.604 | 0.504 | 16.4 % | **preliminary**, 3 epochs |
| DilatedLocalizer | 0.494 | 0.360 | 27.5 % | **preliminary**, 3 epochs |

Marking every pixel would give an F1 of about 0.32. The fourth column covers only the untouched photos.
Marks just outside the rectangle are more common, and count against F1 and MCC. On the demo's photographer,
Sample Pairs Analysis marks 4 % of the clean photo, and 8 % of the pixels around a medium square.

### Results of the duel, residual hunter at 10 % payload

| Round | Test AUC |
|---|---|
| 1. Random hiding | 0.788 |
| 2. Hiding in texture, hunter not retrained | 0.517 |
| 3. Hunter retrained | 0.551 |
| 4. Hunter that also knows the texture map | 0.726 |
| Control: round 4 hunter on random hiding | 0.765 |

The hider puts the data in textured places; the hunter then adapts ([how it works](#the-duel)). We wrote our
predictions [before the run](https://github.com/Aya04LA/stego-cnn/commit/c911805) and filled in the
[results after it](https://github.com/Aya04LA/stego-cnn/commit/0796ddb). P1, P2 and P3 are confirmed
(intervals in [PREDICTIONS.md](PREDICTIONS.md)).

* **The planned "who wins" test:** for the informed hunter, texture hiding is slightly harder to
  find than random hiding: -0.039 [-0.077, -0.001]. The interval almost touches 0.
* **Exploratory, added after the results:** our best hunter of texture hiding (0.726) against our
  best hunter of random hiding (0.788) gives -0.062 [-0.101, -0.023]. So for this hider, at this
  payload and against our detectors, texture is still the safer place, but far less safe than
  round 2 suggests.

### The duel again, with Sample Pairs Analysis (exploratory, run after the predictions)

| Hunter at 10 % payload | Random hiding | Hiding in texture |
|---|---|---|
| Whole image | 0.953 | 0.815 |
| Textured quarter only | 0.658 | 0.910 |

The story survives a much stronger hunter: texture hides the message (-0.138 [-0.156, -0.117]), and
knowing the map recovers most of the loss. Best against best, texture is still a little safer:
-0.044 [-0.069, -0.018].

The test we had planned for "who wins" points the other way here. It compares the informed hunter on both
kinds of hiding (0.910 against 0.658), so by that rule the hider should have stayed random. That hunter
reads only the textured quarter, though, so it never sees most of a randomly hidden message. We therefore
trust best against best more, and it only covers the hunters we tried.

## What each part answers

| Research question | Answered here by |
|---|---|
| Q1. Detection at 100 / 50 / 10 % payload | `src/train_cnn.py`, `src/cv/classical.py` |
| Q2. Do high-pass inputs help a CNN? | A0 (pixels) vs A1 (KV); A2 (SRM bank, residual blocks, larger network) as a package |
| Q4. Do deep models beat classical steganalysis? | residual histograms + logistic regression vs CNNs |
| **The duel:** can a hider use what the detector looks for? | `src/adaptive.py`, `src/duel.py`, [PREDICTIONS.md](PREDICTIONS.md) |
| Where is the hidden data? And was a photo edited, and where? (trained here, shown in [stego-edits](https://github.com/Aya04LA/stego-edits)) | `src/localize.py`, `src/cv/sample_pairs.py`, `src/edits.py` |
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
python -m src.cv.sample_pairs --config configs/sample_pairs.yaml      # then sample_pairs_duel
python -m src.localize --config configs/localize_falsunet.yaml --test   # then localize_sample_pairs
python -m src.localize --config configs/localize_edits_image.yaml --test # edited photos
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
  utils.py          shared: config, seeds, run folders, checks against mixed runs
  demo.py           shared: random-data examples for the demo
  adaptive.py       shared: texture-adaptive placement (extension, same bit format)
  duel.py           residual hunter against adaptive hiding, four rounds + control
  cv/spatial.py     bit planes, amplified diff, residuals, texture split, PSNR/SSIM
  cv/sample_pairs.py  shared: Sample Pairs Analysis and its map of the hidden data  [Kaoutar]
  cv/chisquare.py   shared: chi-square attack and block map                     [Kaoutar]
  cv/figures.py     figures for the vision report
  cv/classical.py   residual histograms + co-occurrences -> logistic regression / SVM
  models/cnn.py     A0 PlainCNN, A1 StegoCNN (KV), A2 SRMResNet
  models/localizer.py  DilatedLocalizer, FalsUNetLite (+ weighted BCE)
  train_cnn.py      pair batches, curriculum, early stopping on val AUC, error logs
  localize.py       region embedding with known masks, localization training/eval
  edits.py          photos with a pasted, copied or erased region and its mask
  gradcam.py        Grad-CAM on the full-resolution first layer
  analysis.py       figures, accuracy by payload x texture, mean +- std table
app/                  demo site: examples, maps, hide, reveal, analyze, live explainer, short report
  i18n.py             French and English texts of the site
  texts.py            French texts used only on this site
  results.json        the numbers shown on the site (a test compares the detector scores with this README)
models/               checkpoints used by the demo and their facts (*.json)
configs/              one YAML per experiment
tests/                pytest: stego round-trips, split leakage, metrics, model shapes, overfit
```

The files marked *shared* are identical in both repositories so each runs on its own.

### Embedding spec (agreed, frozen)
`MAGIC "STG1" (4 B) | LENGTH (4 B) | MESSAGE | CRC32 (4 B)`, one bit per pixel, payload
= used pixels / total pixels including the header. Placement `random` (permutation from
the key) or `sequential`. `decode` returns `None` when nothing valid is found and `b""`
for an empty message. The key is not encryption. A test checks that NumPy still gives the same
order for a key.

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
* A2 changes several things at once compared with A1: 7 filters, clipping at ±3, residual
  blocks, and a wider and deeper network (2.4 M parameters against 0.25 M). We cannot say which
  one helps. Data and recipe are the same.
* A0 to A1 is close to a test of the high-pass filter, but not a pure one: A1 also takes an
  absolute value, and A0 scales pixels to [0, 1].

### Localization, and what we borrowed from El Biach et al. (2021)
`FalsUNetLite` keeps the paper's structure, with three decoder blocks instead of four: residual bottleneck encoder (1×1-3×3-1×1)
with four stages, decoder blocks of upsample + 3×3 conv + BN + ReLU concatenated with
the symmetric encoder stage, pixel-wise classification, and the class-weighted
cross-entropy of their eq. (1) with weights from the training masks; and their metrics
(pixel F1, MCC, IoU). We deliberately **drop** the ImageNet-pretrained ResNet50 and the
7×7 stride-2 stem + max-pool, and start from fixed SRM residuals at full resolution. The
paper reports that pretraining helps for forgeries. We expect it, and early downsampling, to
suit a ±1 change less well, but we did not test this.
`DilatedLocalizer` (no downsampling) is the baseline to compare against.

## Tradeoffs and limitations
* The CNN sees pixels; Kaoutar's RNN sees hand-made block features. The comparison is
  between two *pipelines*, not only two architectures.
* LSB replacement only. LSB matching is much harder and is listed as an
  extension. Our adaptive placement is still LSB replacement, only at chosen positions.
* Synthetic images in CI only check that the code runs end to end; they say nothing
  about detection accuracy on real photographs.
* The data are the first 2,000 BOSSbase files in name order, not a random sample, and
  neighbouring files can fall in train and test. We did not check for similar shots.
* The test images were already scored by short check runs. No design choice may be made from
  those scores.
* Sample Pairs Analysis beats all our trained detectors. It is made for LSB replacement and is not
  reliable on very textured photos. RS analysis, from the same family, was not tested.
* Grad-CAM shows which regions influenced the score, not where the message is.
* The smooth/textured threshold is the median texture score of validation covers.

## Deploying the demo
Live at https://stego-cnn.streamlit.app (French first, `?lang=en` for English). Streamlit Community Cloud (free): new app → this repository → `app/streamlit_app.py`.
`requirements.txt` installs CPU torch. The score comes from `models/cnn.pt`, a **preliminary** A2
described in `models/card.json`; set `STEGO_CNN_CKPT` to try another checkpoint. The photos in
`app/examples/` are CC0 crops from scikit-image, not BOSSbase images.

## Credits
* El Biach, Iala, Laanaya, Minaoui (2021), *Encoder-decoder based convolutional neural
  networks for image forgery detection*, Multimedia Tools and Applications,
  https://doi.org/10.1007/s11042-020-10158-3
* Pevný, Filler & Bas (2010, HUGO); Holub & Fridrich (2012, WOW): hiding in texture.
  Tang et al. (2014); Denemark et al. (2014): detectors that know the likely positions.
* Dumitrescu, Wu & Wang (2003), *Detection of LSB steganography via sample pair analysis*.
* Westfeld & Pfitzmann (1999); Fridrich & Kodovsky (2012, SRM); Ye, Ni & Yi (2017);
  Boroumand, Chen & Fridrich (2019, SRNet).
* Dataset: BOSSbase 1.01 (not redistributed here).
