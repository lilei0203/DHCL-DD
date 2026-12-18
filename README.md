# DHCL-DD

This independent PyTorch implementation follows the manuscript on dynamic hypergraph contrastive learning with dual-level denoising for recommendation. The supplied data are reconstructed benchmark splits (seed 2026). The original experimental partitions were unavailable. The reconstruction does not establish that the reported manuscript results were reproduced.

## Using the nine TXT files

The GitHub checkout includes all nine files in `data/`. For a Zenodo download, extract the code archive and place the nine separate TXT files in `data/` beside the source directories. Keep their filenames unchanged. Each row after the header contains a zero-based user ID and item ID separated by a tab. Each pair denotes an observed positive interaction.

| Dataset | Training | Validation | Test |
|---|---|---|---|
| Douban-Book | 417,543 | 55,336 | 113,142 |
| Yelp2018 | 1,117,356 | 143,637 | 300,413 |
| Amazon-Book | 2,129,799 | 277,332 | 576,977 |

The loader reads the TXT files directly. `docs/splits.json` records dimensions, split counts, exclusions and SHA-256 hashes. The interaction count before splitting includes 35 Douban-Book pairs excluded from validation or test because their items lacked training support. See [implementation notes](docs/IMPLEMENTATION_NOTES.md) for the reconstruction scope and differences from the manuscript. Historical run reports describe a short local experiment. Checkpoints and raw logs are not bundled.

## Environment

Python 3.12 was used. Install in a dedicated virtual environment. For the local NVIDIA driver (CUDA 12.1 compatible), install PyTorch from its official CUDA 12.1 index:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

CPU-only installation is supported with `--index-url https://download.pytorch.org/whl/cpu` in the first pip command. Linux uses `.venv/bin/python` instead. See [official PyTorch installation history](https://pytorch.org/get-started/previous-versions/). A 4GB GPU is adequate only with careful memory use; large datasets and the full paper schedule require substantially more runtime. Layer activation checkpointing and chunked exact contrastive denominators reduce memory without caching stale trainable representations.

## Check the data

```sh
python scripts/check_data.py
```

The check verifies hashes, duplicate pairs, split disjointness, and training coverage. For an optional independent rebuild, run `scripts/download_data.py` and then `scripts/prepare_data.py --seed 2026` in a separate checkout without the nine TXT files. Generated intermediates and caches stay local. Source terms apply to the third-party benchmarks.

| Dataset | Upstream source | Treatment |
|---|---|---|
| Douban-Book | [HIN datasets maintained by librahu](https://github.com/librahu/HIN-Datasets-for-Recommendation-and-Network-Embedding/tree/cc05c484b628b08237f0a876fcebf99d736ccbea/Douban%20Book) | Explicit ratings >=4, deduplication, iterative 5-core |
| Yelp2018 | [LightGCN authors' release](https://github.com/kuandeng/LightGCN/tree/b067ec05f16a24e0e1efe63cd82385f0c469af20/Data/yelp2018) | Already binarized; union upstream train/test, deduplicate, 5-core, new split |
| Amazon-Book | [LightGCN authors' release](https://github.com/kuandeng/LightGCN/tree/b067ec05f16a24e0e1efe63cd82385f0c469af20/Data/amazon-book) | Already binarized; union upstream train/test, deduplicate, 5-core, new split |


## Run one dataset

```powershell
# Manuscript defaults, one seed; validation every 5 epochs, max 500 epochs
.venv\Scripts\python.exe -u train.py --dataset douban-book --config configs/paper.json

# Short full-data local run: 10 warm-up + 2 joint epochs, larger BPR batches
.venv\Scripts\python.exe -u train.py --dataset douban-book --config configs/local_run.json
```

Choose a new output directory with `--run-dir runs/new_name`. Training creates local logs and model checkpoints. Resume using `--resume` with the matching last checkpoint. Checkpoints produced by the earlier binary-data loader use a different split fingerprint.
