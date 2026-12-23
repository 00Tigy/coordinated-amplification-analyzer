# Coordinated Amplification Analyzer

Searches Telegram forwarding graphs for clusters of ten channels. I used Hill Climbing and Simulated Annealing to maximise internal forwarding activity, then tried Simulated Annealing with a fingerprint score based on how posts spread outside the cluster.

[Project report (PDF)](docs/Coordinated_Amplification_Analyzer.pdf)

## Setup

The script uses Windows-style paths. With Python 3.12, install the dependencies from the repository root.

```powershell
python -m pip install -r requirements.txt
```

## Run the example

In a fresh checkout, create `University of Helsinki/` and copy `examples/forwarding_sample.csv` there as `post_fwd.csv`. The sample uses invented channel and post IDs.

In `main()` in `dataset_check.py`, leave `mode = "generation"` and set `time_limit = 2` for a quick run. Run the script from the repository root.

```powershell
python dataset_check.py
```

The script prints the graph size, the groups found by Hill Climbing and Simulated Annealing, and their fitness scores.

## Run on the research data

### Hill Climbing and Simulated Annealing

Download `post_fwd.csv` from the [Russian and Ukrainian War-related Telegram Channels dataset](https://zenodo.org/records/16949193). Save it as `University of Helsinki/post_fwd.csv`, in place of the synthetic CSV if you used it first.

Set `mode = "generation"` and `time_limit = 120` in `main()`. Run `python dataset_check.py` separately with `limit` set to `500`, `2000` and `10000` to repeat the three comparisons in the report. The limit keeps that many of the highest-weighted directed edges. The budget applies to each algorithm. The searches use random choices, so results can vary between runs.

### Fingerprint matching

Put the four `TGDataset_*.tar.gz` archives from [TGDataset](https://zenodo.org/records/7640712) in `TGDataset/`. Leave them compressed. Once the archives are in place, run the preparation method from the repository root.

```powershell
python -c "from dataset_check import DataInitialisation; DataInitialisation('TGDataset', None).prepare_tgdataset()"
```

This writes `TGDataset/normalized_messages.csv` and appends channel metadata to `TGDataset/channel_metadata.jsonl`. The method replaces the CSV and reads it back into memory, so run it once per set of archives. If you already have the normalised CSV, place it at that path and start with the detection run below. The CSV uses `fwd_from_channel_id`, `fwd_from_channel_post` and `peer_id`. For TGDataset, `fwd_from_channel_post` stores the original message timestamp. The script deduplicates forwarding triples when building the graph.

Set `mode = "detection"` and `limit = None` in `main()` for the full graph. A smaller integer limits the search graph, while loading the CSV still requires enough memory for the full file. Start the search with `python dataset_check.py`.

The five reference fingerprints are in `fingerprints/fingerprints.jsonl`. Detection appends results at or above the configured similarity threshold to `fingerprints/detection_results.jsonl`.

The score measures similarity in forwarding structure. A high-scoring group is a candidate for further review. Confirming coordination requires independent evidence.

## License

[MIT](LICENSE) for the project code and the synthetic example. The source datasets are available from their Zenodo records under their respective terms. The reference fingerprints are aggregate features derived from the Helsinki dataset.
