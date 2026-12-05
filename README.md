# DockScreen — Automated High-Throughput Virtual Screening & Molecular Docking Platform

A modular, scalable BTech Biotechnology major project built with **Python, RDKit, Meeko, AutoDock Vina, SQLite, Plotly, and Streamlit**.

## Project Structure

```text
DockScreen/
├── app.py                     # Streamlit web interface & dashboard
├── requirements.txt           # Python dependencies
├── src/
│   ├── __init__.py
│   ├── config.py              # Default thresholds, docking & screening settings
│   ├── database.py            # SQLite job management, checkpointing & resume support
│   ├── input_handler.py       # SDF / MOL2 / SMILES / PDB parsers & sample data
│   ├── screening.py           # RDKit descriptors, Lipinski, Tanimoto similarity & 3 modes
│   ├── preparation.py         # Ligand (RDKit/Meeko) & receptor (PDBQT) preparation
│   ├── docking.py             # AutoDock Vina engine, parallel batching & pose saving
│   ├── analysis.py            # Reference comparison, ranking, CSV/Excel/report export
│   └── pipeline.py            # End-to-end automated workflow with checkpointing
├── tests/                     # Module-by-module unit & integration tests
├── sample_data/               # Sample molecular library, reference ligand & protein PDB
└── jobs/                      # Checkpointed job workspaces, poses & outputs
```

## Disclaimer
Molecular docking and virtual screening are computational predictions. Scoring functions (such as AutoDock Vina's kcal/mol score) estimate binding favorability within a simplified model and do **not** establish experimental binding affinity or biological activity. Experimental validation is required before making claims about biological activity.
