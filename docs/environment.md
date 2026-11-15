# Environment and runtime

The exact environment the published campaign ran in. Anyone attempting to
reproduce the numbers in the manuscript should match this as closely as they
can — RDKit in particular changes descriptor and stereochemistry behaviour
between releases, and the gates depend on it.

> Everything is recorded below except per-stage runtimes and total disk usage,
> marked `???`. Commands to obtain those are at the bottom.

## Hardware

Single workstation, hostname `hal`.

| | |
| --- | --- |
| CPU | AMD Ryzen Threadripper PRO 5975WX — 32 physical cores, 64 threads |
| RAM | 125 GB |
| GPUs | 2 × NVIDIA GeForce RTX 4090, 24 GB VRAM each |
| NVIDIA driver | 550.163.01 |
| OS | Ubuntu 22.04 LTS, kernel 6.8.0-124-generic |
| Storage for a full 20-round run | ??? GB |

How the hardware is used per round:

- **Sampling** runs on both GPUs in parallel (`--parallel_sampling`,
  `--sampling_gpus 0,1`), with fill rounds on GPU 0
  (`--parallel_fill_gpu 0`).
- **Fine-tuning** runs on a single GPU (`--finetune_gpus 1`).
- **Docking and interaction detection** are CPU-bound: `--workers 40` against
  64 available threads, each worker pinned to one thread
  (`--num_cpu_threads 1`) so Glide and the Schrödinger interaction workers do
  not oversubscribe the machine.

24 GB of VRAM per GPU is comfortable for this model at `--batch_n 50`. A
smaller card will need a lower `--batch_n`, which costs sampling throughput but
does not change the chemistry.


## Software

Taken from `conda list` in the `diffsbdd` environment on the campaign machine.
The environment is reconstructable from
[`../environment.yml`](../environment.yml).

### Installed via conda

| Component | Version | Channel |
| --- | --- | --- |
| Python | 3.10.4 | defaults |
| PyTorch | 2.0.1 (`py3.10_cuda11.8_cudnn8.7.0_0`) | pytorch |
| CUDA (PyTorch build) | 11.8 | pytorch / nvidia |
| cuDNN (PyTorch build) | 8.7.0 | pytorch |
| PyTorch Lightning | 1.8.4 | conda-forge |
| torchmetrics | 1.4.2 | conda-forge |
| pytorch-scatter | 2.1.2 (`py310_torch_2.0.0_cu118`) | pyg |
| Open Babel | 3.1.1 | conda-forge |
| NumPy | 1.26.4 | defaults |
| SciPy | 1.13.1 | defaults |
| pandas | 2.2.2 | defaults |
| Biopython | 1.79 | conda-forge |
| PyYAML | 6.0.3 | defaults |
| NetworkX | 3.3 | defaults |
| wandb | 0.13.1 | conda-forge |
| tensorboardX | 2.2 | defaults |

### Installed via pip

| Component | Version | Note |
| --- | --- | --- |
| RDKit | 2026.3.5 | PyPI wheel, **not** the conda build; supplies `Contrib/SA_Score/sascorer.py` |
| `chembl-gen-check` | 0.1.4 | ChEMBL ring-system precedent and LACAN |
| `molbloom` | 3.2.0 | transitive dependency of `chembl-gen-check` |
| `importlib-resources` | 7.1.0 | transitive dependency of `chembl-gen-check` |

**The RDKit version is the single most important pin here.** Every
pose-independent gate — heavy-atom count, HBD, rotatable bonds, stereocentre
count, TPSA, cLogP, QED, the PAINS/NIH catalogues and the BOILED-Egg
classification — is computed by RDKit. Descriptor implementations and
stereochemistry perception change between RDKit releases, so a different
version can shift pass counts without any change to this code.

### Not from either

| Component | Version |
| --- | --- |
| Schrödinger Suite | **2024-2, Build 139** |
| DiffSBDD clone | commit `5d0d38d16c8932a0339fd2ce3f67ade98bbdff27` |

The DiffSBDD clone is the upstream repository at that commit, unmodified. These
scripts import `lightning_modules` and `utils` from it via `--repo_dir`; nothing
in the clone is patched.


## Runtime

Per round, for `--target_unique 20000`:

| Stage | Wall-clock | Notes |
| --- | --- | --- |
| Sampling | ??? | 2 GPUs in parallel |
| LigPrep | ??? | |
| Pre-docking filter | ??? | |
| Glide SP docking | ??? | dominant cost; 40 workers |
| Controlled interaction | ??? | |
| Selection | ??? | |
| Fine-tuning | ??? | 60 epochs; not applicable to the baseline arm |
| **Total per round** | **???** | |

Full campaign: 20 rounds × 3 arms = ??? total.

## Getting these values

Run these on the machine the campaign used. The package versions above are
already filled in from `conda list`; these cover what is still missing.

```bash
# OS, CPU, RAM
uname -a
lscpu | grep -E 'Model name|^CPU\(s\)|Core\(s\) per socket'
free -g | head -2

# GPUs and driver
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Schrodinger release
echo "$SCHRODINGER"
cat "$SCHRODINGER/version.txt" 2>/dev/null || ls -d "$SCHRODINGER"

# DiffSBDD commit
git -C /path/to/DiffSBDD_model rev-parse HEAD
```

Per-stage runtimes are already recorded in the run outputs — no stopwatch
needed. Each stage writes an `elapsed_seconds` field to its summary JSON:

```bash
cd /path/to/run_dir/round_001
grep -h elapsed_seconds */*summary*.json
```

Total disk usage for a finished campaign:

```bash
du -sh /path/to/run_dir
```

Round totals are in `round_XXX/*_round_summary.json`, and the baseline arm's
`baseline_summary.csv` has one row per round.

## Pinning `requirements.txt`

Once the versions above are known, replace the unpinned names in
[`../requirements.txt`](../requirements.txt) with `package==version` so the
environment is reconstructable. A full `pip freeze` or `conda env export` of
the working environment can also be committed alongside it.
