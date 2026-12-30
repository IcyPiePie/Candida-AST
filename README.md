# Candida-AST

Analysis notebooks and representative data for *Early single-cell lipid responses predict susceptibility in Candida*.

| Notebook | Contents |
| --- | --- |
| [00_Examples.ipynb](00_Examples.ipynb) | Single-stain and co-stain images (Fig. 1b,d) and time-lapse examples |
| [01_Lipid_distribution.ipynb](01_Lipid_distribution.ipynb) | Lipid droplet distribution and organelle overlap (Fig. 1) |
| [02_Trajectories.ipynb](02_Trajectories.ipynb) | Single-cell trajectories and event timing (Fig. 2) |
| [03_Morphology.ipynb](03_Morphology.ipynb) | Cell morphology and growth (Fig. 3) |
| [04_Concentration.ipynb](04_Concentration.ipynb) | Responses across drug concentrations (Fig. 4) |
| [05_Timing.ipynb](05_Timing.ipynb) | Timing of lipid responses, growth inhibition and cell lysis (Fig. 5) |
| [06_Exposure.ipynb](06_Exposure.ipynb) | Classification of drug exposure (Fig. 6b–e) |
| [07_MIC.ipynb](07_MIC.ipynb) | Minimum inhibitory concentration prediction (Fig. 6f) |
| [08_Clinical.ipynb](08_Clinical.ipynb) | Clinical isolate cohort and agreement with reference testing (Fig. 7) |
| [09_Tables.ipynb](09_Tables.ipynb) | Table 1 and Supplementary Tables 1 and 2 |

## Data

- [data/tables/](data/tables/) contains the analysis tables and 12 representative clinical records.
- [examples/](examples/) contains microscopy images (OME-TIFF) and time-lapse videos (MP4).

Each notebook includes its outputs. To rerun it in Jupyter, install the [Python dependencies](requirements.txt) with `python -m pip install -r requirements.txt`.
