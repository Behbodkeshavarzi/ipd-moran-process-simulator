Target journal: Northeast Journal of Complex Systems (NEJCS).


## Replication package
- `simulation.py`: core results (leaderboards, noise sweep, ecology, equal-frequency Moran).
- `analysis_extended.py`: reviewer-requested analyses (rare-invader Moran across N,
  self-play leaderboard, robustness battery, statistical uncertainty).
- `requirements.txt`: pinned versions (Python 3.12, NumPy 2.4.4, Matplotlib 3.10.8).
- `config.json`: seeds and all sweep grids.
- `references.bib`: BibLaTeX bibliography (58 entries).
- `data/`, `figures/`: generated outputs.

## Regenerate everything
```bash
pip install -r requirements.txt
python simulation.py          # core tables and figures
python analysis_extended.py   # extended tables and figures
```

All results are deterministic given the documented seeds (base seed 2026).
Deposit the replication package in a public repository (Zenodo/OSF) and add the DOI at acceptance.
