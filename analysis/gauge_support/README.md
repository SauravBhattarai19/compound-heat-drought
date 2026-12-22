# Station support of the gauge-based precipitation data

Run every script from the repository root, e.g. `python analysis/gauge_support/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `gauge_support.py` | CRU TS and GPCC station support by decade and AR6 region; the frequency of \|SPEI-1\| ≥ 1 by decade; change on cells with stable support | `gauge_support/*.csv` | Supplementary Table 10; Methods |
