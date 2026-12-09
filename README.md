# DORTS-9K MLIP benchmark

Code and processed results for our benchmark of pretrained machine-learning interatomic potentials on the DORTS-9K reaction dataset. Fifteen checkpoints are compared with the ωB97M-V/def2-TZVP reference on all 909,077 configurations, and seventeen on the CHNO subset.

Interactive versions of the figures and Table 2 are at [austin243.github.io/dorts9k-mlip-benchmark](https://austin243.github.io/dorts9k-mlip-benchmark/). The Figure 5 page shows its reactions in 3D, together with six more CHNO reactions of each reaction class.

## Citation

If you use this code or the processed results, please cite the preprint:

Ellis, A.; Morelock, R.; Bagchi, S.; dos Santos, A. M.; Goswami, M.; Jakowski, J.; Huang, J.; Ganesh, P.; Ivanov, I. Accuracy and Limits of Pretrained Interatomic Potentials Across Molecular Reaction Pathways. *ChemRxiv* 2026. DOI: [10.26434/chemrxiv.15012574/v1](https://doi.org/10.26434/chemrxiv.15012574/v1).

```bibtex
@article{ellis2026accuracy,
  author  = {Ellis, Austin and Morelock, Ryan and Bagchi, Soumendu and {dos Santos}, Antonio M. and Goswami, Monojoy and Jakowski, Jacek and Huang, Jingsong and Ganesh, Panchapakesan and Ivanov, Ilia},
  title   = {Accuracy and Limits of Pretrained Interatomic Potentials Across Molecular Reaction Pathways},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15012574/v1}
}
```

Please also cite the DORTS-9K dataset ([Zenodo](https://doi.org/10.5281/zenodo.17141108)).

## Figures and tables

The scripts in `paper/` rebuild the data figures and tables of the paper from the processed results in `data/`. Run them from the repository root after installing the analysis environment. They write to `results/figures` and `results/tables` and use the Arial font.

```bash
pip install -r environments/analysis.txt
python paper/figure1.py
```

| Script | Output |
| --- | --- |
| `paper/figure1.py` | Figure 1, global error distributions |
| `paper/figure2.py` | Figure 2, accuracy against evaluation time |
| `paper/figure3.py` | Figure 3, median errors across the reaction profile |
| `paper/figure4.py` | Figure 4, transition-state errors by reaction class, and an additional CHNO version (`extra_chno_ecdf`) |
| `paper/figureS1.py` | Figures S1 and S3, the median errors at the five direct anchors as tables |
| `paper/extra_chno_tails.py` | Additional CHNO error tails (`extra_chno_tails`) |
| `paper/tables.py` | Table 2 and Tables S1 to S3, and additional tables with the prefix `extra_` |
| `paper/interactive.py` | The interactive site in `results/site`, which GitHub Pages publishes |

Output names beginning with `extra_` are additional material that is not in the preprint. Figure S2 is not generated here: `data/figureS2_omol25_coverage.png` is the figure as published in the Supporting Information, and the embeddings behind it are not included. The static Figure 5 is built from VESTA renderings of six reactions and is not generated here. The site shows the same reactions in 3D, together with six more CHNO reactions of each reaction class. Every quantity is defined in the [calculation notes](docs/calculations.md).

## Data

| File | Contents |
| --- | --- |
| `ts_errors.csv.gz` | One row per checkpoint and reaction with the TS force RMSE, the absolute total barrier error, the reference endpoint, and the DFT reference barrier |
| `global_statistics.csv` | Force RMSE and relative-energy error statistics pooled over configurations, for the full dataset and the CHNO subset |
| `profile_statistics.csv` | Mean and quartiles of the errors at the five direct anchors, over the reactions that have all five |
| `timing.csv` | Mean evaluation time per configuration of the fifteen full-dataset checkpoints |
| `largest_uma_barrier_errors_signed.csv` | Signed total barrier errors of all seventeen checkpoints on the 38 reactions with the largest UMA-M OMol errors (Table S3) |
| `checkpoints.csv` | Checkpoint files, SHA-256 hashes, heads, precision, and package versions (Table S6) |
| `nep89_checks.csv` | Independent checks of the NEP89 inference (summarized in Table S6) |
| `figure5_reactions.json` | Reactant, transition-state, and product geometries of the six Figure 5 reactions from DORTS-9K, aligned on the transition state, with their changing contacts and errors |
| `class_examples.json` | The same for six CHNO reactions of each reaction class, at the 10th, 50th, 75th, 90th, 95th, and 99th percentiles of the UMA-M OMol total barrier error within the class |
| `figureS2_omol25_coverage.png` | Figure S2, DORTS-9K coverage relative to the OMol25 training subset, as published in the Supporting Information |
| `reaction_manifest.csv` | Reaction identifiers, formulas, templates, and reaction classes |

The per-configuration model predictions are not included. DORTS-9K itself is available from [Zenodo](https://doi.org/10.5281/zenodo.17141108).

## Evaluation

The `dorts9k` package holds the code that produced the predictions. `dorts9k prepare` indexes the DORTS-9K HDF5 file and `dorts9k evaluate` runs one checkpoint in its own environment, as described in the [environment notes](environments/README.md) and the [Slurm example](scripts/evaluate.slurm). `dorts9k summarize` then reduces the saved shards to the files in `data/`. The timing protocol is in the [timing notes](docs/timing.md).

```bash
pip install .
dorts9k models
dorts9k prepare --source DORTS-9K.h5
dorts9k evaluate --model mace_mh1_omol --source DORTS-9K.h5 --checkpoint mace-mh-1.model
dorts9k summarize --runs runs --manifest prepared/manifest.h5
```
