# ATML PA4 — Compression, Attention Memory, and Speculative Decoding

**Course:** EE-5102 / CS-6304, Advanced Topics in Machine Learning, Fall 2026  
**Author:** Muhammad Tayyab Tahir Qureshi (25280024)  
**Report:** [`report/25280024_ATML-PA4.pdf`](report/25280024_ATML-PA4.pdf)

This repository holds the code, run configurations and saved results for Programming Assignment 4. The three tasks are independent experiments on Qwen2.5 checkpoints, all run on a single Tesla T4 (Kaggle) in FP16.

| Path | Task | Report section |
|---|---|---|
| `task1/` | Pruning (magnitude, Wanda, non-uniform Wanda, 2:4) and weight-only quantization (RTN, AWQ-style, mixed precision) of `Qwen/Qwen2.5-1.5B` | §2 |
| `task2/` | Exact tiled attention, MQAR training with restricted attention, and KV-cache eviction/quantization on `Qwen/Qwen2.5-1.5B-Instruct` | §3 |
| `task3/` | Exact speculative sampling with a `Qwen2.5-0.5B-Instruct` draft, and off-/on-policy LoRA distillation of the draft | §4 |
| `shared/` | Seeding, data paths, timing and paired-bootstrap helpers used by all three tasks | |
| `kaggle/` | The Kaggle notebooks that produced the reported results (see below) | |
| `report/` | LaTeX source, figure/table scripts and the compiled PDF | |

Each task folder has its own `README.md` with the design decisions, the stage list and the exact commands. `BRIEF.md` in each folder is the assignment text for that task, and `task2/PREDICTION.md` is the B3 prediction written before evaluation.

## Repository layout

```
taskN/run.py            entry point; one sub-command per stage
taskN/src/              algorithms and evaluation code
taskN/tests/            unit tests (CPU)
taskN/results_export/   machine-readable results of the reported run (per condition and per example)
kaggle/v3/              notebooks for the final Task 1 and Task 3 runs (and their preflight versions)
kaggle/t2_*/            notebooks for the Task 2 runs
report/scripts/         regenerate every figure and table in the report from results_export/
```

Large per-example files in `results_export/` are gzipped (`*.jsonl.gz`, `eval.json.gz`, `baseline.json.gz`). Model weights, LoRA adapters, merged drafts and the raw course data are not committed.

## Setup

Python 3.10+ and a CUDA GPU are needed for the GPU stages; the unit tests and analysis stages run on CPU. The pinned library versions are in `requirements.txt` (`transformers==4.57.1`, `huggingface_hub==0.36.2`); on Kaggle the preinstalled CUDA build of PyTorch is used.

Course data comes from [atml-pa4-datasets](https://github.com/AbDu11aHHH/atml-pa4-datasets) at commit `6a0a9ec9da7ef3d313ee3036cfec493886723644`:

```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets.git external/atml-pa4-datasets
git -C external/atml-pa4-datasets checkout --detach 6a0a9ec9da7ef3d313ee3036cfec493886723644
pip install -r requirements.txt
pip install -r external/atml-pa4-datasets/requirements-public.txt
python external/atml-pa4-datasets/scripts/setup_data.py --public
export PA4_DATA_REPO=external/atml-pa4-datasets
```

The reference seed is `6304` (Task 2 training also uses `6305` and `6306`). Every run records the model revisions, tokenizer, library versions, device, precision and attention backend in its output JSON.

## Reproducing the results

Run the unit tests first:

```bash
python -m unittest discover -s task1/tests -v
python -m unittest discover -s task2/tests -v
python -m unittest discover -s task3/tests -v
python -m unittest shared.test_bootstrap
```

### Task 1 (about 4.2 h on a T4)

```bash
python task1/run.py pipeline-smoke --output runs/task1_smoke   # ~15 min, all stages at tiny size
for s in baseline prune quantize quantize_q3m resources analyze; do
  python task1/run.py $s --output task1/results || break
done
```

### Task 2

```bash
python task2/run.py smoke
python task2/run.py attention   # exactness and timing grid, T = 256 ... 8192
python task2/run.py train       # 42 MQAR runs (14 architectures x 3 seeds), 4,500 updates each
python task2/run.py kv          # 180 retrieval prompts, five compressed caches + FP16 reference
python task2/run.py analyze     # paired bootstrap over saved prompt rows (CPU)
```

### Task 3 (about 7.8 h on a T4)

```bash
for s in prefix_banks smoke baseline distill merge align eval analyze; do
  python task3/run.py --smoke $s || break        # ~20 min check at reduced sizes
done
for s in prefix_banks smoke baseline distill merge align eval analyze; do
  python task3/run.py $s || break
done
```

`prefix_banks` rebuilds the course prefix-bank file because the course command `setup_data.py --prefix-banks` fails under `transformers==4.57.1`; `task3/README.md` explains the replacement and its equivalence check.

### On Kaggle

The reported Task 1 and Task 3 numbers come from `kaggle/v3/atml-pa4-t1-v3` and `kaggle/v3/atml-pa4-t3-v3`. Each notebook clones this repository at a pinned commit (`3adc0af` for Task 1, `c736b4a` for Task 3, both on `main`), rebuilds the data layout from the attached course dataset, runs the unit tests, then runs the stages above and saves `results/` as notebook output. The `-preflight` notebooks are the same code with `SMOKE = True`; they were run before each full run. `source_cell.py` beside each notebook is the notebook's code as a plain file. Task 2 was run with `kaggle/t2_attn_kv` and `kaggle/t2_train`.

### Rebuilding the report

```bash
python report/scripts/task1_figures.py
python report/scripts/task2_figures.py
python report/scripts/task3_figures.py
cd report && pdflatex main && pdflatex main && pdflatex main   # bibliography is inline, no bibtex
cp main.pdf 25280024_ATML-PA4.pdf   # submitted file name
```

The scripts read `taskN/results_export/` by default; set `PA4_T1_RESULTS`, `PA4_T2_RESULTS` or `PA4_T3_RESULTS` to point them at a fresh run instead.

## Attribution

No external code was copied into this repository. All algorithms were written for this assignment, following these papers (full references in the report):

- Wanda pruning: Sun et al., *A Simple and Effective Pruning Approach for LLMs* (2024). Setting a different sparsity per projection (P3) follows the idea of OWL's layer-wise allocation (Yin et al., 2024), but with our own sensitivity measure.
- AWQ-style scaling: Lin et al., *AWQ* (2024). Only the per-channel scale search and folding are reproduced, not the AWQ inference kernels.
- KV-cache compression: the question-aware eviction is a simplified fixed policy inspired by SnapKV (Li et al., 2024), not the full head-specific algorithm. Sink+recent follows StreamingLLM (Xiao et al., 2024), and channel-wise keys follow KIVI (Liu et al., 2024).
- Online-softmax tiled attention: Milakov & Gimelshein (2018) and FlashAttention (Dao et al., 2022). MQAR follows Zoology (Arora et al., 2024).
- Speculative sampling: Leviathan et al. (2023) and Chen et al. (2023). Draft distillation follows DistillSpec (Zhou et al., 2024) and GKD (Agarwal et al., 2024).

Other sources:

- **Course material:** the course dataset repository (`atml-pa4-datasets`) supplies the locked data, splits and the data setup script. `task3/src/prefix_banks.py` re-implements the course prefix-bank procedure (same prompts, seeds and record format) with an explicit sampling loop.
- **Report template:** `report/neurips_2026.sty` is the NeurIPS style file.
- **Libraries:** PyTorch, Hugging Face Transformers, PEFT (LoRA), Datasets, Accelerate, NumPy and Matplotlib.
- **AI assistance:** as the course policy allows, LLM coding assistance (Claude) was used while writing code and the report. I reviewed, tested and understand all submitted code.
