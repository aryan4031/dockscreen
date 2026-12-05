"""Module 5B: End-to-end automated virtual screening and docking pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from src.analysis import build_ranked_results_table
from src.config import DockingConfig, ScreeningConfig
from src.database import JobDatabase
from src.docking import dock_single_ligand, resolve_vina_executable, run_batch_docking
from src.input_handler import (
    MoleculeRecord,
    ProteinInfo,
    inspect_protein_pdb,
    iter_molecules_from_file,
)
from src.preparation import PreparedReceptor, prepare_receptor_pdbqt
from src.screening import ScreeningResult, run_screening


@dataclass
class PipelineResult:
    """Complete output of an end-to-end virtual screening & docking workflow."""

    job_id: str
    job_dir: Path
    protein_info: ProteinInfo
    receptor_prep: PreparedReceptor
    ref_id: str | None
    ref_score: float | None
    screening_result: ScreeningResult
    ranked_df: pd.DataFrame
    progress: dict[str, int]


def run_full_screening_pipeline(
    library_path: str | Path,
    protein_path: str | Path,
    reference: MoleculeRecord | None,
    ref_score: float | None,
    screening_config: ScreeningConfig,
    docking_config: DockingConfig,
    jobs_root: str | Path = "jobs",
    db_path: str | Path = "jobs/dockscreen.db",
    job_id: str | None = None,
    progress_callback: Callable[[dict[str, int]], None] | None = None,
) -> PipelineResult:
    """Run input inspection, receptor prep, RDKit screening, reference docking, and batch Vina docking."""
    active_job_id = job_id or f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    job_dir = Path(jobs_root) / active_job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect & prepare receptor
    protein_info = inspect_protein_pdb(protein_path)
    receptor_prep = prepare_receptor_pdbqt(protein_path, job_dir / "receptor")
    if not receptor_prep.success or receptor_prep.pdbqt_path is None:
        raise RuntimeError(f"Receptor preparation failed: {receptor_prep.error_message}")

    if docking_config.auto_box_from_protein:
        docking_config.center_x, docking_config.center_y, docking_config.center_z = protein_info.center
        docking_config.size_x, docking_config.size_y, docking_config.size_z = protein_info.size

    # 2. Stream & screen molecular library
    molecules_iter = iter_molecules_from_file(library_path)
    screening_result = run_screening(molecules_iter, reference, screening_config)

    # Save screening tables for auditability
    if not screening_result.accepted_df.empty:
        screening_result.accepted_df.to_csv(job_dir / "accepted_molecules.csv", index=False)
    if not screening_result.rejected_df.empty:
        screening_result.rejected_df.to_csv(job_dir / "rejected_molecules.csv", index=False)

    # 3. Dock reference molecule if no baseline score was supplied
    vina_exe = resolve_vina_executable(docking_config.vina_executable)
    effective_ref_score = ref_score
    ref_id = reference.mol_id if reference else None

    if reference is not None and effective_ref_score is None:
        ref_dock = dock_single_ligand(
            mol_id=reference.mol_id,
            smiles=reference.smiles,
            receptor_pdbqt=receptor_prep.pdbqt_path,
            output_dir=job_dir / "reference_docking",
            config=docking_config,
            vina_exe=vina_exe,
        )
        if ref_dock.status == "success":
            effective_ref_score = ref_dock.docking_score

    # 4. Register job & pending docking tasks in SQLite
    db = JobDatabase(db_path)
    db.create_job(
        job_id=active_job_id,
        protein_name=protein_info.filename,
        ref_id=ref_id,
        ref_score=effective_ref_score,
        screening_mode=screening_result.summary.mode,
        total_uploaded=screening_result.summary.total_input,
        accepted_count=screening_result.summary.accepted_count,
        rejected_count=screening_result.summary.rejected_count,
        selected_count=screening_result.summary.selected_for_docking_count,
    )
    db.register_docking_tasks(active_job_id, screening_result.selected_df)

    # 5. Execute batch docking
    progress = run_batch_docking(
        job_id=active_job_id,
        db=db,
        receptor_pdbqt=receptor_prep.pdbqt_path,
        output_dir=job_dir,
        config=docking_config,
        progress_callback=progress_callback,
    )

    raw_results = db.get_all_results(active_job_id)
    ranked_df = build_ranked_results_table(raw_results, ref_id=ref_id, ref_score=effective_ref_score)

    return PipelineResult(
        job_id=active_job_id,
        job_dir=job_dir,
        protein_info=protein_info,
        receptor_prep=receptor_prep,
        ref_id=ref_id,
        ref_score=effective_ref_score,
        screening_result=screening_result,
        ranked_df=ranked_df,
        progress=progress,
    )
