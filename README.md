# Grounded on Nothing: The Video-Blind Floor of Grounded VideoQA Metrics

Annotation-only audit of the Acc@GQA composite metric on NExT-GQA.

**Paper:** accepted (oral) at BEAM 2, the 2nd Workshop on Benchmarking
Evidence-Aligned Multimodal Reasoning, ECCV 2026. Camera-ready in this repo:
[`beam2-accgqa-blind-floor-audit-camera-ready.pdf`](beam2-accgqa-blind-floor-audit-camera-ready.pdf).

Nothing here decodes a video frame. All grounding numbers come from the public
NExT-GQA annotation files; the answer half comes from a text-only LLM.

## Contents
- `qonly_baseline.py`, `qonly_shard.py`: question-only (video-blind) 5-way MC
  answering with a local LLM via ollama (qwen2.5:7b, greedy, 4 tokens).
  Output: `qonly_qwen2.5-7b_{val,test}.jsonl` (per-question predictions).
- `analysis.py`: exact port of the official evaluation
  (`doc-doc/NExT-GQA:code/TempGQA/eval_ground.py`), validated by reproducing
  the paper's whole-video row (mIoP 21.1, IoP@0.5 8.7). Runs the blind
  grounding attacks (fitted point/window/per-type), shrink sweeps, threshold
  sweeps, +/-1s annotation jitter, matching-rule variants, the composite blind
  Acc@GQA floor, dual (IoP-and-IoU) certification, and evidence-coverage
  stratification with the blind rules refit under each cap.
  Output: `results/analysis.json`.
- `gen_macros.py`: writes `paper/macros.tex` so every number in the paper is
  machine-generated from `results/analysis.json`.
- `figures.py`: the three paper figures (plotnine): Acc@GQA dot plot,
  shrink sweep (vary span width at a fixed threshold), and threshold sweep
  (vary the certification threshold with spans held fixed).
- `qonly_qwen2.5-7b_{val,test}.jsonl`: the per-question video-blind answers
  used for every Acc@GQA number in the paper.
- `data/`: NExT-GQA annotation files (from the official repo; not videos).

## Reproduce
```
python analysis.py        # ~20 s on a laptop CPU (needs numpy)
python gen_macros.py && python figures.py
cd paper && tectonic -X compile main.tex
```
The blind answer files are included, so no LLM run is needed to reproduce the
paper's numbers; to regenerate them, serve qwen2.5:7b with ollama and run
`python qonly_baseline.py qwen2.5:7b test`.

## Key results (NExT-GQA test, official scoring)
- Fixed point at 50% of duration: IoP@0.5 = 24.0 (mIoU 0.0)
- Blind LLM (46.0% acc) + per-type window: Acc@GQA = 11.5 (published Random: 1.7)
- +/-1s GT jitter flips 3.7% of IoP@0.5 certifications
- Multi-segment matching rule max/mean/min: IoP@0.5 = 29.9 / 11.8 / 0.0
- Raising the IoP threshold does not help: the fixed point certifies 24.0 at
  every threshold from 0.05 to 0.95 (IoP is 0 or 1 for a zero-length span)
- Requiring IoU >= 0.3 alongside IoP >= 0.5 cuts the blind composite floor
  from 11.5 to 4.4, and kills the fixed point outright (24.0 -> 0.0)
- Capping evidence coverage at 10% of duration (29.8% of test questions kept,
  blind point refit) cuts blind grounding 24.0 -> 10.0 and Acc@GQA 11.4 -> 4.0
