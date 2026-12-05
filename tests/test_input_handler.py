"""Unit tests for Module 1: input_handler."""

from pathlib import Path

from src.input_handler import (
    create_sample_dataset,
    inspect_protein_pdb,
    load_molecules_from_file,
    load_reference_molecule,
)


def test_sample_dataset_and_parsers(tmp_path: Path):
    paths = create_sample_dataset(tmp_path / "sample_data")
    assert paths["library"].exists()
    assert paths["reference"].exists()
    assert paths["protein"].exists()

    # Load library (10 entries: 9 valid SMILES including 1 duplicate, 1 invalid)
    records = load_molecules_from_file(paths["library"])
    assert len(records) == 10
    valid = [r for r in records if r.is_valid]
    invalid = [r for r in records if not r.is_valid]
    assert len(valid) == 9
    assert len(invalid) == 1
    assert invalid[0].mol_id == "MOL_008"

    # Load reference molecule
    ref = load_reference_molecule(file_path=paths["reference"])
    assert ref.is_valid
    assert ref.mol_id == "REF_SALICYLIC"

    # Inspect protein PDB
    protein_info = inspect_protein_pdb(paths["protein"])
    assert protein_info.atom_count == 13
    assert protein_info.residue_count == 3
    assert protein_info.chains == ["A"]
    assert len(protein_info.center) == 3
    assert len(protein_info.size) == 3
