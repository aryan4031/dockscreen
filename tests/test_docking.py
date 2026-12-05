"""Unit and integration tests for Module 4: AutoDock Vina docking & SQLite checkpointing."""

from pathlib import Path

from src.config import DockingConfig, ScreeningConfig
from src.database import JobDatabase
from src.docking import dock_single_ligand, resolve_vina_executable, run_batch_docking
from src.input_handler import create_sample_dataset, inspect_protein_pdb, load_molecules_from_file, load_reference_molecule
from src.preparation import prepare_receptor_pdbqt
from src.screening import run_screening


def test_real_vina_docking_and_checkpoint_resume(tmp_path: Path):
    vina_exe = resolve_vina_executable()
    assert Path(vina_exe).exists()

    paths = create_sample_dataset(tmp_path / "sample_data")
    protein_info = inspect_protein_pdb(paths["protein"])
    receptor_res = prepare_receptor_pdbqt(paths["protein"], tmp_path / "receptor")
    assert receptor_res.success and receptor_res.pdbqt_path is not None

    dock_cfg = DockingConfig(
        center_x=protein_info.center[0],
        center_y=protein_info.center[1],
        center_z=protein_info.center[2],
        size_x=protein_info.size[0],
        size_y=protein_info.size[1],
        size_z=protein_info.size[2],
        exhaustiveness=1,  # Fast exhaustiveness for unit test
        num_modes=3,
        max_workers=2,
        vina_executable=vina_exe,
    )

    # 1. Single ligand docking (Reference: Salicylic acid)
    ref_result = dock_single_ligand(
        mol_id="REF_SALICYLIC",
        smiles="O=C(O)c1ccccc1O",
        receptor_pdbqt=receptor_res.pdbqt_path,
        output_dir=tmp_path / "job_1",
        config=dock_cfg,
        vina_exe=vina_exe,
    )
    assert ref_result.status == "success", ref_result.error_message
    assert isinstance(ref_result.docking_score, float)
    assert ref_result.pose_path is not None and Path(ref_result.pose_path).exists()

    # 2. Batch docking with SQLite checkpointing & resume
    molecules = load_molecules_from_file(paths["library"])
    reference = load_reference_molecule(file_path=paths["reference"])
    screen_res = run_screening(
        molecules,
        reference,
        ScreeningConfig(mode="combined", similarity_threshold=0.20, top_n_to_dock=2),
    )

    db = JobDatabase(tmp_path / "dockscreen.db")
    db.create_job(
        job_id="test_job_01",
        protein_name=protein_info.filename,
        ref_id=reference.mol_id,
        ref_score=ref_result.docking_score,
        screening_mode="combined",
        total_uploaded=screen_res.summary.total_input,
        accepted_count=screen_res.summary.accepted_count,
        rejected_count=screen_res.summary.rejected_count,
        selected_count=screen_res.summary.selected_for_docking_count,
    )
    db.register_docking_tasks("test_job_01", screen_res.selected_df)

    progress = run_batch_docking(
        job_id="test_job_01",
        db=db,
        receptor_pdbqt=receptor_res.pdbqt_path,
        output_dir=tmp_path / "job_1",
        config=dock_cfg,
    )
    assert progress["pending"] == 0
    assert progress["success"] == len(screen_res.selected_df)

    # Resuming a completed job should be a safe no-op
    resumed = run_batch_docking(
        job_id="test_job_01",
        db=db,
        receptor_pdbqt=receptor_res.pdbqt_path,
        output_dir=tmp_path / "job_1",
        config=dock_cfg,
    )
    assert resumed["success"] == len(screen_res.selected_df)
