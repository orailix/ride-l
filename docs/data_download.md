# Downloading the Released Datasets

Released RIDE-L data assets are hosted on Hugging Face. The repository provides a small downloader that places each asset under the local `data/` directory used by the scripts and notebooks.

Run commands from the repository root.

## Download a Full Release

Download the Silver relational release:

```bash
python -m scripts.dataset.download.download_dataset --target silver
```

This writes to:

```text
data/silver/
```

Download the Gold benchmark release:

```bash
python -m scripts.dataset.download.download_dataset --target gold
```

This writes to:

```text
data/gold/
```

## Download Only One Gold Component

The Gold release contains a shared `core` plus model-specific datasets. You can download only the component you need:

```bash
python -m scripts.dataset.download.download_dataset --target gold_core
python -m scripts.dataset.download.download_dataset --target gold_tabular
python -m scripts.dataset.download.download_dataset --target gold_sequential
python -m scripts.dataset.download.download_dataset --target gold_gnn
python -m scripts.dataset.download.download_dataset --target gold_graph_event
```

Each component is written to `data/gold/<component>/`.

## Choose a Different Output Directory

Each target has a default local path, but you can override it:

```bash
python -m scripts.dataset.download.download_dataset \
  --target gold_tabular \
  --output-dir /path/to/ride-l-gold-tabular
```

[Back to README](../README.md#what-do-you-want-to-do)
