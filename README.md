---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.3
  kernelspec:
    display_name: Python [conda env:base] *
    language: python
    name: conda-base-py
---

# Compress and Measure

Post-training quantization and knowledge distillation of a 64-1024-1024-10 MLP on 8x8 digits, with accuracy, size, memory and latency measured on my own hardware.

## Setup

`python -m venv .venv`  
`source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)  
`pip install -r requirements.txt`

## Run

Run `RipanDeepKour_N01454601_LAB10.ipynb` in Jupyter (with `lab10_starter.py` and `models.py` in the same folder) to execute all five pieces, experiments, and figures:

* **Cell 1:** environment & library check (Python `3.13.9`, PyTorch `2.12.1+cpu`, NumPy `2.5.4`, scikit-learn `1.7.2`, matplotlib `3.10.6`, psutil `7.0.0`, Windows 11, 23.78 GB RAM)
* **Cell 2:** cross-entropy training helper (`train_ce`, 60 epochs, Adam, lr `0.003`, batch `64`)
* **Cell 3:** piece 1 (`64-1024-1024-10` baseline across seeds `0, 1, 2`, plus two repeated cost runs on seed `0`)
* **Cell 4:** piece 2 (dynamic INT8 quantization on `nn.Linear` layers, 3 seeds, two cost runs on seed `0`, per-class accuracy vs. seed spread)
* **Cell 5:** piece 3 (`64-128-128-10` student distilled with `T = 3.0`, `alpha = 0.7` vs. CE-only student across seeds `0, 1, 2`)
* **Cell 6:** piece 4 (distilled + quantized INT8 model, full comparison table, `tradeoff_latency_b1.png`)
* **Cell 7:** piece 5 (per-class accuracy for baseline vs. most compressed model, `per_class_accuracy.png`)

## Hardware

CPU (`torch.device("cpu")`, Windows 11, 23.78 GB RAM, Python `3.13.9`, PyTorch `2.12.1+cpu`, NumPy `2.5.4`, scikit-learn `1.7.2`, matplotlib `3.10.6`, psutil `7.0.0`). Other programs running: Jupyter Notebook, browser, standard Windows background processes. Total time across the measured runs is ~25–40 seconds on CPU.

## Prediction (written before piece 3 was measured)

* **Accuracy:** I expect the `128-128` distilled student to drop slightly from the `1024-1024` baseline (`~0.5%–1.5%`) due to 8x narrower hidden layers, while beating a same-sized `128-128` student trained with cross-entropy alone because soft teacher probabilities (`T = 3.0`, `alpha = 0.7`) pass class similarity information.
* **Size:** I expect disk size to drop sharply (roughly `35x–45x` from `~4,404 KB` down to `~106 KB`) because parameter count scales with hidden width squared (`1024^2` vs. `128^2`).
* **Latency:** I expect single-thread median latency (`p50`) to be noticeably faster than the `1024-1024` baseline (around `3x–6x` faster), though smaller than the parameter-count ratio due to fixed Python/PyTorch call overhead.

## Decision rule (written before the table)

* **Accuracy:** Two configurations differ only if their 3-seed accuracy ranges do not overlap and the difference exceeds the baseline seed-to-seed spread (`0.0028`).
* **Latency:** Two configurations differ only if the median (`p50`) latency gap exceeds the drift between repeated measurements on the same model (`0.036 ms` at batch 1; `0.514 ms` at batch 32 on baseline), with `p95` checked for tail spikes.
* **Memory & Size:** Extra resident memory differences under `1.0 MB` are treated as noise (per `lab10_starter.py`); disk size differences above `1.0 KB` are treated as real.

## Results

| Configuration | Seed 0 | Seed 1 | Seed 2 | KB | MB | p50_b1 (ms) | p95_b1 (ms) | p50_b32 (ms) | p95_b32 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (run 1) | 0.9861 | 0.9833 | 0.9833 | 4404.4 | 9.30 | 0.771 | 1.055 | 4.289 | 5.004 |
| Baseline (run 2) | 0.9861 | 0.9833 | 0.9833 | 4404.4 | 9.29 | 0.807 | 1.155 | 3.775 | 5.078 |
| Quantized INT8 | 0.9861 | 0.9833 | 0.9833 | 1111.3 | 10.97 | 2.075 | 3.417 | 2.362 | 3.491 |
| CE Student (128-128) | 0.9777 | 0.9749 | 0.9777 | 106.5 | 1.70 | 0.219 | 0.560 | 0.306 | 0.885 |
| Distilled (128-128) | 0.9805 | 0.9749 | 0.9833 | 106.5 | 1.69 | 0.114 | 3.252 | 0.182 | 3.627 |
| Distilled + Quantized | 0.9805 | 0.9749 | 0.9833 | 31.8 | 5.71 | 1.311 | 2.184 | 1.330 | 2.416 |

* **Dynamic INT8 quantization breakdown:** `int8` weights on `nn.Linear` layers; integer (`quint8` x `int8`) matmul inside quantized linear kernels; float32 inputs, `ReLU` activations, biases/dequantized outputs, and logits. No class changed by more than the `0.0028` seed spread (`0.000` diff across all 10 classes).
* **Rule checks:** Quantized INT8 keeps exact accuracy and cuts disk size `3.96x` (`4404.4 -> 1111.3 KB`), but slows batch-1 `p50` (`0.771 -> 2.075 ms`) while speeding up batch-32 `p50` (`4.289 -> 2.362 ms`). Distilled (`128-128`) cuts disk size `41.4x` (`106.5 KB`), extra memory to `1.69 MB`, and batch-1 `p50` to `0.114 ms`, while seed ranges with baseline still touch at `0.9833` (and distilled vs. CE student touch at `0.9749`). Distilled + Quantized shrinks disk size to `31.8 KB` (`138.5x` smaller than baseline) with unchanged accuracy, but increases batch-1 `p50` to `1.311 ms` and extra memory to `5.71 MB`.
* **Per-class slices (Seed 0, Baseline vs. Distilled + Quantized):** Headline accuracy moved from `0.9861` to `0.9805` (`-0.0056`), while the worst class shifted from **Class 1 (`0.9714`)** to **Class 8 (`0.9474`, delta `-0.0263`)**, with **Class 7** dropping `-0.0256` (`1.0000 -> 0.9744`). Figures saved: `tradeoff_latency_b1.png` and `per_class_accuracy.png`.

## Model card

* **Intended use & data:** Compression benchmarking on `sklearn.datasets.load_digits` (`8x8` grayscale digits, `1,438` train / `359` test from `load_digits_split(0)`). Not for real-world OCR, `28x28` handwriting, or safety-critical numeric tasks.
* **Metrics & unknowns:** Seed-0 accuracy `0.9805` (`0.9749` seed 1, `0.9833` seed 2), worst slice Class 8 (`0.9474`), size `31.8 KB`, extra memory `5.71 MB`, batch-1 latency `p50 = 1.311 ms` (`p95 = 2.184 ms`), batch-32 latency `p50 = 1.330 ms` (`p95 = 2.416 ms`). Unexplored on unseen handwriting styles, rotated/noisy inputs, multi-thread execution, or static quantization.
* **Do not deploy when:** Low-latency single-sample (`batch=1`) CPU inference is required or errors on **Digit 8** are costly—use the float32 `Distilled (128-128)` model (`0.114 ms` median batch-1 latency, `1.69 MB` extra RAM) instead.

## Conclusion

Distillation (`128-128`) gave the best speed, size, and memory reduction (`106.5 KB`, `1.69 MB`, `0.114 ms` batch-1 `p50`) with minimal accuracy loss, whereas dynamic INT8 quantization shrank disk size (`31.8 KB`) without hurting accuracy but **slowed batch-1 inference** and increased extra RSS—showing that smaller is not faster at batch 1 and that headline accuracy can hide class-level drops on digits `7` and `8`.

## Known limitations

Tested only on a small 64-feature digits dataset across 3 seeds, on a single thread on one Windows 11 CPU, with fixed (`T=3.0`, `alpha=0.7`, `(128, 128)`) compression settings and occasional OS `p95` timing jitter.

```python

```
