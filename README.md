<div align="center">

# LaBraM at Scale

### Scaling Data and Models for EEG Pretraining

Jun-Yu Pan · Ruicheng Yin · Bao-Liang Lu · Dongsheng Li · Wei-Long Zheng · Yansen Wang

<p>
  <a href="https://arxiv.org/abs/2611.03165"><img src="docs/assets/links/arxiv-paper.svg" height="36" alt="arXiv · Paper"></a>
  &nbsp;
  <a href="https://albertmentat.github.io/LaBraM-at-Scale/"><img src="docs/assets/links/project-page.svg" height="36" alt="Project Page"></a>
  &nbsp;
  <a href="https://huggingface.co/Pan-Junyu/LaBraM-at-Scale"><img src="docs/assets/links/hf-weights.svg" height="36" alt="Hugging Face · Weights"></a>
</p>

[Paper on arXiv](https://arxiv.org/abs/2611.03165) · [PDF](https://arxiv.org/pdf/2611.03165) · [Project page](https://albertmentat.github.io/LaBraM-at-Scale/) · [Installation](docs/INSTALLATION.md) · [Usage](docs/USAGE.md)

</div>

> **Update (v2 Technical Report):** Expanded with Chinchilla-form pretraining scaling laws, within-run optimization–transfer diagnostics, layer-depth and readout geometry probes, strict overlap-free subset analyses, and redesigned figures.

Holding LaBraM's Transformer encoder and masked neural-token pretraining objective fixed, we train **10 encoders** (**5.8M–1.97B parameters**) across three progressively broader EEG corpora (**25,067–79,910 hours**, over **500 datasets**) and evaluate them across **23 downstream tasks** against **16 pretrained baselines** and **3 supervised models** under full fine-tuning, linear probing, and unified EEG–Qwen3 classification.

<p align="center"><img src="docs/assets/overview.png" width="860" alt="Overview of LaBraM at Scale: pretraining corpora, fixed architecture scaling from 5.8M to 1.97B, and headline 23-task results."></p>

### Key findings

- **Strongest overall & broad seven-domain transfer:** At fair last checkpoints, **Molecule-H** leads Full-FT at **58.02%** (**+2.58 pp** over REVE Large; **Atom-L\*** reaches **59.05%**, **+3.61 pp** along its trajectory), and **Quark-G** leads linear probing at **54.33%** (**+1.24 pp** over CodeBrain), maintaining **91%–100%** (Full-FT) and **92%–100%** (LP) of domain-best performance across all seven EEG domains.
- **Wider margins on overlap-free benchmarks:** Excluding known overlapping pretraining sources widens the lead to **+3.15 pp** on strict **FT-9** (Molecule-H, **61.03%**) and **+3.56 pp** on **LP-9** (Quark-G, **59.05%**), with all six Large/Huge/Giant models outperforming every external baseline (`≥ +0.77 pp` FT-9, `≥ +1.77 pp` LP-9).
- **Macro scaling law vs. within-run decoupling:** Same-tokenizer Atom pretraining loss follows a Chinchilla-form power law ($R^2 = 0.994$) and closely predicts cross-model Full-FT gains ($R^2 = 0.914$, $\rho = -0.975$). Within a single run, however, continuing to reduce masked-token loss often degrades downstream transfer and specializes the final layer away from intermediate representations.
- **Breadth, capacity–data matching, and readout geometry:** Broadening across 500+ datasets outweighs raw recording duration alone, optimal Full-FT duration scales with capacity ($H_* \propto P^{0.292}$), and preserving patch positions (No-pool) adds **+4.87 pp** to LP across 26 models while intermediate layers reveal **7.5×** larger Base-to-Large gains than the final layer.
- **Shared EEG–Qwen3 decoding (0.6B–32B):** **Molecule-H + Qwen3-8B** reaches **50.50 ± 2.17%** across all 23 tasks; scaling and preserving EEG representations outweighs enlarging the language backbone.

## Models and results

| Model | Parameters | Datasets | Pretraining hours | FT-23 (%) | LP-23 (%) | FT-9 (%) | LP-9 (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Quark-B | 5.8M | 9 | 25,067 | 52.91 | 52.83 | 58.53 | 55.85 |
| Quark-L | 46.3M | 9 | 25,067 | 53.50 | 53.98 | 58.65 | 58.00 |
| Quark-H | 369M | 9 | 25,067 | 54.51 | 52.37 | 57.22 | 57.44 |
| Quark-G | 1.97B | 9 | 25,067 | 57.22 | **54.33** | 59.22 | **59.05** |
| Atom-B | 5.8M | 521 | 49,628 | 54.74 | 52.71 | 57.69 | 55.35 |
| Atom-L | 46.3M | 521 | 49,628 | 57.07 | 53.53 | 60.36 | 57.26 |
| Atom-H | 369M | 521 | 49,628 | 57.37 | 53.54 | 59.79 | 57.34 |
| Molecule-B | 5.8M | 505 | 79,910 | 55.34 | 51.71 | 58.46 | 55.47 |
| Molecule-L | 46.3M | 505 | 79,910 | 56.70 | 53.30 | 59.53 | 57.35 |
| Molecule-H | 369M | 505 | 79,910 | **58.02** | 53.88 | **61.03** | 57.44 |
| *Atom-B\** | 5.8M | 521 | 49,628 | 55.11 | 53.35 | — | — |
| *Atom-L\** | 46.3M | 521 | 49,628 | *59.05* | 54.09 | — | — |
| *Atom-H\** | 369M | 521 | 49,628 | 58.86 | 54.25 | — | — |

Bold marks the strongest fair last-checkpoint result in each column; *italics* denote trajectory-peak references. Parameters refer to the EEG encoder; FT-9 and LP-9 report the strict overlap-free 9-task subset at last checkpoints. Complete [FT](site/assets/results_ft.csv) and [LP](site/assets/results_lp.csv) matrices and [seed-level results](site/assets/results_per_task.csv) are included in `site/assets/`.

<details>
<summary><strong>Evaluation and model selection</strong></summary>

Results are three-seed mean balanced accuracy across 23 tasks (seeds 42, 10, and 5), following OmniEEG-Bench. All downstream settings use at most **40 training windows per subject–class pair**; validation and test splits retain all available windows. Within each downstream fit, validation balanced accuracy selects the epoch. Hyperparameters and LP readouts are selected based on performance with seed 42 and reused unchanged for seeds 10 and 5 (with SleepEDF fixed to Pooled).

Unstarred results use the last evaluated full-data pretraining checkpoint. **Atom-B\*, Atom-L\*, and Atom-H\*** select one trajectory-best checkpoint per encoder by evaluated 23-task Full-FT mean and apply that same checkpoint to FT and LP.

</details>

## Get started

Use Linux and Python 3.10. Install the appropriate PyTorch wheel for your hardware; this example uses CUDA 12.8:

```bash
git clone https://github.com/AlbertMentat/LaBraM-at-Scale.git
cd LaBraM-at-Scale
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check

python scripts/download_checkpoint.py --model molecule-base
```

The downloader reads the [model configuration](https://huggingface.co/Pan-Junyu/LaBraM-at-Scale/blob/main/config.json) and verifies the weight SHA-256. Add `--variant best-full-ft` to obtain a model selected by its best evaluated Full-FT mean. Use `--tokenizer quark`, `--tokenizer atom` or `--tokenizer molecule` to download the matching original tokenizer. The [Hugging Face model card](https://huggingface.co/Pan-Junyu/LaBraM-at-Scale) describes both sets, containing ten weight files each.

### Fine-tune or probe

Prepare `<task>/{train,val,test}/*.pkl` and `<task>/label_map.json`. Each sample contains `X` as float32 `[channels, time]` at 200 Hz, an integer `y`, and `ch_names`.

```bash
MODE=ft FAMILY=79k MODEL=labram_base_patch200_200 NPROC=1 \
CHECKPOINT=checkpoints/molecule-base.safetensors DATA_DIR=/data/tasks/TUAB \
OUTPUT_DIR=outputs/tuab_ft LR=3e-4 LAYER_DECAY=0.75 SEED=42 \
bash scripts/run_eval.sh
```

Use `MODE=lp_pool` or `MODE=lp_nopool` for linear probing. Each fit saves the model or probe selected on validation data. Saved probes can be evaluated again with `evaluate_linear_probe.py`. `FAMILY=25k`, `49k` and `79k` select Quark, Atom and Molecule input normalization. Prepare the training splits with the report's 40-window subject–class cap before running evaluation. See [Usage](docs/USAGE.md) for architectures, defaults and the hyperparameter grids.

## Training and implementation

EEG recordings differ in channel layout and duration. We set window lengths by channel count and batch compatible layouts to control sequence length. Sharded data loading supplies distributed training, while FSDP reduces per-GPU memory use for larger encoders. LaBraM's encoder design and pretraining objective are retained.

| Workflow | Guide |
|:---|:---|
| Train a tokenizer or EEG encoder | [Training recipes](configs/recipes/) · [Pretraining pipelines](docs/USAGE.md#pretraining-pipelines) |
| Fine-tune or train a linear probe | [Downstream evaluation](docs/USAGE.md#downstream-evaluation) |
| Train a shared EEG–Qwen3 classifier | [Multitask guide](multitask/README.md) |
| Understand the implementation changes | [Implementation notes](docs/IMPLEMENTATION_VS_OFFICIAL_LABRAM.md) |
| Explore all benchmark results | [Project page](https://albertmentat.github.io/LaBraM-at-Scale/) · [Page maintenance](docs/PROJECT_PAGE.md) |

The loaders use prepared data. Pretraining datasets are listed in the [technical report](site/assets/report.pdf) and the [machine-readable inventory](data_manifests/pretraining/datasets.csv); obtain them from their source providers. [data_manifests/](data_manifests/) contains downstream split snapshots, sample indices and input requirements. Dataset-specific preprocessing and split construction, baseline implementations and task-specific adapters are maintained separately.

## Citation

If you use this work, please cite our [paper](https://arxiv.org/abs/2611.03165).

```bibtex
@misc{pan2026labramscalescalingdata,
  title={LaBraM at Scale: Scaling Data and Models for EEG Pretraining},
  author={Jun-Yu Pan and Ruicheng Yin and Bao-Liang Lu and Dongsheng Li and Wei-Long Zheng and Yansen Wang},
  year={2026},
  eprint={2611.03165},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2611.03165},
}
```

## Acknowledgements and licensing

This work builds on [LaBraM](https://github.com/935963004/LaBraM), introduced in [ICLR 2024](https://openreview.net/forum?id=QzTpTRVtrP). Its MIT copyright and license are preserved in [third_party/LaBraM-LICENSE.txt](third_party/LaBraM-LICENSE.txt). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution. Original code and EEG encoder/tokenizer weights use the [MIT License](LICENSE).
