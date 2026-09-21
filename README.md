# Popularity-debiased recommendation experiments (MF / SASRec / TiSASRec backbones).

## Structure

- `preprocess_*.py` – dataset preprocessing (ML-1M)
- `data/` – datasets (micro_video, kuairand, ml-1m, …)
- `report.sh` – SLURM experiment launchers

## Usage

```bash
# 1. preprocess a dataset
python preprocess_ml1m.py

# 2. train (see module/utils.py for all arguments)
python debiased_seq_rec_weighted.py --dataset micro_video --model-name sasrec --seed 0
```


This research was supported by the National Research Foundation of Korea(NRF) grant funded by the Korea government(MSIT) (NO. RS-2022-NR068754)
