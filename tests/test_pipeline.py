"""End-to-end integration test for Module 5: pipeline, ranking, and exports."""

from pathlib import Path

from src.analysis import (
    export_csv_bytes,
    export_excel_bytes,
    export_poses_zip_bytes,
    generate_markdown_report,
)
from src.config import DockingConfig, ScreeningConfig
from src.input_handler import create_sample_dataset, load_reference_molecule
from src.pipeline import run_full_screening_pipeline


def test_full_pipeline_and_exports(tmp_path: Path):
    paths = create_sample_dataset(tmp_path / "sample_data")
    reference = load_reference_molecule(file_path=paths["reference"])

    screen_cfg = ScreeningConfig(
        mode="combined",
        similarity_threshold=0.20,
        top_n_to_dock=2,
    )
    dock_cfg = DockingConfig(
        exhaustiveness=1,
        num_modes=3,
        max_workers=2,
        auto_box_from_protein=True,
    )

    result = run_full_screening_pipeline(
        library_path=paths["library"],
        protein_path=paths["protein"],
        reference=reference,
        ref_score=None,  # Auto-dock reference molecule
        screening_config=screen_cfg,
        docking_config=dock_cfg,
        jobs_root=tmp_path / "jobs",
        db_path=tmp_path / "jobs" / "dockscreen.db",
        job_id="e2e_test_job",
    )

    assert result.ref_score is not None
    assert not result.ranked_df.empty
    assert result.progress["pending"] == 0
    assert result.progress["success"] >= 1
    assert "final_rank" in result.ranked_df.columns
    assert "score_difference" in result.ranked_df.columns

    # Verify exports
    csv_data = export_csv_bytes(result.ranked_df)
    assert b"mol_id" in csv_data

    excel_data = export_excel_bytes(
        result.ranked_df,
        result.screening_result.rejected_df,
        {"job_id": result.job_id, "ref_score": result.ref_score},
    )
    assert len(excel_data) > 500

    zip_data = export_poses_zip_bytes(result.ranked_df)
    assert len(zip_data) > 100

    report_md = generate_markdown_report(
        {"job_id": result.job_id, "protein_name": result.protein_info.filename, "ref_id": result.ref_id, "ref_score": result.ref_score},
        result.ranked_df,
        result.screening_result.rejected_df,
    )
    assert "Experimental biochemical and cellular validation is required" in report_md
