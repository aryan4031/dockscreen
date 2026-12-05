"""Unit tests for Module 2: RDKit screening and reference similarity."""

from pathlib import Path

from src.config import PropertyThresholds, ScreeningConfig
from src.input_handler import (
    create_sample_dataset,
    load_molecules_from_file,
    load_reference_molecule,
)
from src.screening import run_screening


def test_combined_screening_on_sample_dataset(tmp_path: Path):
    paths = create_sample_dataset(tmp_path / "sample_data")
    molecules = load_molecules_from_file(paths["library"])
    reference = load_reference_molecule(file_path=paths["reference"])

    config = ScreeningConfig(
        mode="combined",
        similarity_threshold=0.20,
        top_n_to_dock=5,
        property_thresholds=PropertyThresholds(),
    )

    result = run_screening(molecules, reference, config)

    assert result.summary.total_input == 10
    assert result.summary.invalid_count == 1  # MOL_008
    assert result.summary.duplicate_count == 1  # MOL_007 (Aspirin duplicate)
    assert result.summary.accepted_count + result.summary.rejected_count == 10
    assert result.summary.selected_for_docking_count <= 5

    # Aspirin (MOL_001) is structurally similar to Salicylic acid and drug-like
    accepted_ids = set(result.accepted_df["mol_id"].tolist())
    assert "MOL_001" in accepted_ids

    # Long-chain lipid (MOL_009) and Heavy kinase inhibitor (MOL_010) should be rejected
    rejected_ids = set(result.rejected_df["mol_id"].tolist())
    assert "MOL_008" in rejected_ids
    assert "MOL_007" in rejected_ids
    assert "MOL_009" in rejected_ids


def test_property_only_mode_without_reference(tmp_path: Path):
    paths = create_sample_dataset(tmp_path / "sample_data")
    molecules = load_molecules_from_file(paths["library"])

    config = ScreeningConfig(mode="property", top_n_to_dock=10)
    result = run_screening(molecules, reference=None, config=config)

    assert result.summary.accepted_count >= 5
    assert "MOL_006" in set(result.accepted_df["mol_id"].tolist())  # Caffeine passes Lipinski
