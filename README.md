# Early single-cell lipid responses predict susceptibility in *Candida*

Open notebooks 01–08 to see each quantitative analysis, its plotting code and the saved output. The notebooks read measurements and archived predictions from the supplied tables. Model fitting is a separate, optional step.

Each graph is exported individually to `results/subplots/` as SVG and 432 dpi PNG. Filenames start with the panel ID, for example `Fig1b_AMB.svg`. The dimensions passed to `chart` are the width and height of the plotting area in points. Legends and labels add space outside it. The inline previews group related graphs for comparison and are also saved in `results/panels/`.

Plots use Arial when installed, with Liberation Sans and DejaVu Sans as fallbacks. To use an existing Arial installation outside the system font directories, set `FIGURE_FONT_DIR` to its folder.

| Notebook | Contents |
| --- | --- |
| [00_Examples.ipynb](00_Examples.ipynb) | Representative image crops and time-lapse recordings |
| [01_Lipid_distribution.ipynb](01_Lipid_distribution.ipynb) | Lipid distribution and organelle overlap (Fig. 1 and Extended Data Figs. 1–2) |
| [02_Trajectories.ipynb](02_Trajectories.ipynb) | Single-cell trajectories (Fig. 2 and Extended Data Fig. 3a) |
| [03_Morphology.ipynb](03_Morphology.ipynb) | Cell morphology (Fig. 3 and Extended Data Fig. 3c–f) |
| [04_Concentration.ipynb](04_Concentration.ipynb) | Concentration responses (Fig. 4) |
| [05_Timing.ipynb](05_Timing.ipynb) | Response timing (Fig. 5 and Extended Data Figs. 4–5) |
| [06_Exposure.ipynb](06_Exposure.ipynb) | Drug exposure (Fig. 6b–e and Extended Data Fig. 6b,c) |
| [07_MIC.ipynb](07_MIC.ipynb) | MIC prediction (Fig. 6f and Extended Data Figs. 8–9) |
| [08_Clinical.ipynb](08_Clinical.ipynb) | Clinical summaries and 12 examples (Fig. 7 and Extended Data Fig. 10b,c) |
| [09_Tables.ipynb](09_Tables.ipynb) | Table 1 and Supplementary Tables 1–2 |

## Data

[Data tables](data/tables/) contain measurements after segmentation and archived model outputs. The [index](data/inventory.csv) lists the input files. [Examples](examples/) include image crops and time-lapse movies from four recordings.

Clinical plots use cohort summaries. The [12 example records](data/tables/clinical_examples.csv) cover four species and three drug classes. Individual predictions for the full cohort and the scatter plot in Extended Data Fig. 10a are omitted.

## Run

Use Python 3.12. From the repository folder, run

```sh
python -m pip install -r requirements.txt
python run_notebooks.py
```

Run a single notebook with `python run_notebooks.py 02`. Executed copies are saved in `results/executed/`.
