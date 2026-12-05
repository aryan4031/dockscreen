"""Unit tests for Module 3: ligand and receptor preparation."""

from pathlib import Path

from src.input_handler import create_sample_dataset
from src.preparation import prepare_ligand_pdbqt, prepare_receptor_pdbqt


def test_prepare_ligand_and_receptor(tmp_path: Path):
    paths = create_sample_dataset(tmp_path / "sample_data")

    # 1. Valid ligand (Aspirin)
    lig_res = prepare_ligand_pdbqt("MOL_001", "CC(=O)Oc1ccccc1C(=O)O", tmp_path / "ligands")
    assert lig_res.success is True
    assert lig_res.pdbqt_path is not None
    assert lig_res.pdbqt_path.exists()
    content = lig_res.pdbqt_path.read_text(encoding="utf-8")
    assert "ROOT" in content and "ATOM" in content

    # 2. Invalid ligand
    bad_lig = prepare_ligand_pdbqt("BAD_001", "NOT_A_SMILES", tmp_path / "ligands")
    assert bad_lig.success is False
    assert bad_lig.error_message is not None

    # 3. Receptor preparation
    rec_res = prepare_receptor_pdbqt(paths["protein"], tmp_path / "receptor")
    assert rec_res.success is True
    assert rec_res.pdbqt_path is not None
    assert rec_res.pdbqt_path.exists()
    rec_text = rec_res.pdbqt_path.read_text(encoding="utf-8")
    assert "ATOM" in rec_text
