"""Module 1: Input parsing, validation, and sample dataset generation."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from rdkit import Chem


@dataclass
class MoleculeRecord:
    """Represents a single candidate or reference molecule entry."""

    mol_id: str
    name: str
    smiles: str
    mol: Chem.Mol | None
    is_valid: bool
    error_reason: str | None = None
    source_index: int = 0


@dataclass
class ProteinInfo:
    """Summary metadata extracted from an uploaded PDB protein structure."""

    filename: str
    atom_count: int
    residue_count: int
    chains: list[str]
    hetero_residues: list[str]
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    warnings: list[str]


def _extract_mol_id_and_name(mol: Chem.Mol | None, fallback_idx: int) -> tuple[str, str]:
    """Extract a clean molecule ID and name from RDKit molecule properties."""
    default_id = f"MOL_{fallback_idx:05d}"
    if mol is None:
        return default_id, default_id

    name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
    for prop in ("ID", "id", "mol_id", "MOL_ID", "CHEMBL_ID", "ZINC_ID", "Name", "name"):
        if mol.HasProp(prop) and mol.GetProp(prop).strip():
            mol_id = mol.GetProp(prop).strip()
            return mol_id, name or mol_id

    return (name or default_id), (name or default_id)


def iter_molecules_from_file(file_path: str | Path) -> Iterator[MoleculeRecord]:
    """Stream molecules from SDF, MOL2, SMILES, or CSV files in a memory-efficient way."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".sdf":
        supplier = Chem.SDMolSupplier(str(path), sanitize=True, removeHs=False)
        for idx, mol in enumerate(supplier, start=1):
            if mol is None:
                yield MoleculeRecord(
                    mol_id=f"MOL_{idx:05d}",
                    name=f"MOL_{idx:05d}",
                    smiles="",
                    mol=None,
                    is_valid=False,
                    error_reason="Invalid or unparseable SDF entry",
                    source_index=idx,
                )
                continue
            mol_id, name = _extract_mol_id_and_name(mol, idx)
            smiles = Chem.MolToSmiles(mol, canonical=True)
            yield MoleculeRecord(
                mol_id=mol_id,
                name=name,
                smiles=smiles,
                mol=mol,
                is_valid=True,
                source_index=idx,
            )

    elif suffix == ".mol2":
        content = path.read_text(encoding="utf-8", errors="replace")
        blocks = [b for b in content.split("@<TRIPOS>MOLECULE") if b.strip()]
        for idx, block in enumerate(blocks, start=1):
            mol2_block = "@<TRIPOS>MOLECULE" + block
            mol = Chem.MolFromMol2Block(mol2_block, sanitize=True, removeHs=False)
            if mol is None:
                first_line = block.strip().splitlines()[0].strip() if block.strip() else f"MOL_{idx:05d}"
                yield MoleculeRecord(
                    mol_id=first_line or f"MOL_{idx:05d}",
                    name=first_line or f"MOL_{idx:05d}",
                    smiles="",
                    mol=None,
                    is_valid=False,
                    error_reason="Invalid or unparseable MOL2 block",
                    source_index=idx,
                )
                continue
            mol_id, name = _extract_mol_id_and_name(mol, idx)
            smiles = Chem.MolToSmiles(mol, canonical=True)
            yield MoleculeRecord(
                mol_id=mol_id,
                name=name,
                smiles=smiles,
                mol=mol,
                is_valid=True,
                source_index=idx,
            )

    elif suffix in {".smi", ".smiles", ".txt", ".csv"}:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            if suffix == ".csv":
                reader = csv.reader(f)
                rows = list(reader)
            else:
                rows = [line.strip().split() for line in f if line.strip() and not line.strip().startswith("#")]

        if not rows:
            return

        # Detect optional header row in CSV/SMILES files
        start_idx = 0
        first_cell = rows[0][0].strip().lower() if rows[0] else ""
        if first_cell in {"smiles", "smi", "canonical_smiles", "molecule_smiles"}:
            start_idx = 1

        for idx, row in enumerate(rows[start_idx:], start=1):
            if not row or not row[0].strip():
                continue
            smiles_raw = row[0].strip()
            mol_id = row[1].strip() if len(row) > 1 and row[1].strip() else f"MOL_{idx:05d}"
            name = row[2].strip() if len(row) > 2 and row[2].strip() else mol_id

            mol = Chem.MolFromSmiles(smiles_raw)
            if mol is None:
                yield MoleculeRecord(
                    mol_id=mol_id,
                    name=name,
                    smiles=smiles_raw,
                    mol=None,
                    is_valid=False,
                    error_reason="Invalid SMILES string",
                    source_index=idx,
                )
                continue

            mol.SetProp("_Name", name)
            canonical = Chem.MolToSmiles(mol, canonical=True)
            yield MoleculeRecord(
                mol_id=mol_id,
                name=name,
                smiles=canonical,
                mol=mol,
                is_valid=True,
                source_index=idx,
            )
    else:
        raise ValueError(f"Unsupported molecular file format: {suffix}")


def load_molecules_from_file(file_path: str | Path) -> list[MoleculeRecord]:
    """Load all molecules from a supported molecular library file."""
    return list(iter_molecules_from_file(file_path))


def load_reference_molecule(
    file_path: str | Path | None = None,
    smiles_text: str | None = None,
    ref_id: str = "REF_001",
) -> MoleculeRecord:
    """Load and validate the reference molecule from a file or SMILES string."""
    if file_path is not None:
        records = load_molecules_from_file(file_path)
        if not records:
            raise ValueError("Reference file contains no molecules.")
        ref = records[0]
        if not ref.is_valid or ref.mol is None:
            raise ValueError(f"Reference molecule is invalid: {ref.error_reason}")
        return ref

    if smiles_text and smiles_text.strip():
        mol = Chem.MolFromSmiles(smiles_text.strip())
        if mol is None:
            raise ValueError("Provided reference SMILES string is invalid.")
        mol.SetProp("_Name", ref_id)
        return MoleculeRecord(
            mol_id=ref_id,
            name=ref_id,
            smiles=Chem.MolToSmiles(mol, canonical=True),
            mol=mol,
            is_valid=True,
            source_index=1,
        )

    raise ValueError("Provide either a reference molecule file or a SMILES string.")


def inspect_protein_pdb(pdb_path: str | Path) -> ProteinInfo:
    """Parse a PDB file to extract structural summary, chains, and suggested docking box."""
    path = Path(pdb_path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    coords: list[tuple[float, float, float]] = []
    chains: set[str] = set()
    residues: set[tuple[str, str]] = set()
    hetero_residues: set[str] = set()
    warnings: list[str] = []

    for line in lines:
        record_type = line[:6].strip()
        if record_type == "ATOM" and len(line) >= 54:
            chain = line[21].strip() or "A"
            res_name = line[17:20].strip()
            res_seq = line[22:26].strip()
            chains.add(chain)
            residues.add((chain, f"{res_name}_{res_seq}"))
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append((x, y, z))
            except ValueError:
                continue
        elif record_type == "HETATM" and len(line) >= 20:
            res_name = line[17:20].strip()
            if res_name and res_name != "HOH":
                hetero_residues.add(res_name)

    if not coords:
        raise ValueError("No valid ATOM coordinates found in the uploaded PDB file.")

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]

    center = (
        round((min(xs) + max(xs)) / 2.0, 2),
        round((min(ys) + max(ys)) / 2.0, 2),
        round((min(zs) + max(zs)) / 2.0, 2),
    )
    size = (
        round(min(max(max(xs) - min(xs), 15.0), 40.0), 2),
        round(min(max(max(ys) - min(ys), 15.0), 40.0), 2),
        round(min(max(max(zs) - min(zs), 15.0), 40.0), 2),
    )

    if hetero_residues:
        warnings.append(
            f"Heteroatoms detected ({', '.join(sorted(hetero_residues))}); "
            "they will be stripped during receptor preparation."
        )

    return ProteinInfo(
        filename=path.name,
        atom_count=len(coords),
        residue_count=len(residues),
        chains=sorted(chains),
        hetero_residues=sorted(hetero_residues),
        center=center,
        size=size,
        warnings=warnings,
    )


def create_sample_dataset(output_dir: str | Path = "sample_data") -> dict[str, Path]:
    """Create a small, reproducible sample dataset (library, reference, protein PDB) for testing."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Sample molecular library (includes drug-like, similar, Lipinski-failing, duplicate, and invalid entries)
    library_path = out / "sample_library.smi"
    sample_entries = [
        ("CC(=O)Oc1ccccc1C(=O)O", "MOL_001", "Aspirin"),
        ("CC(C)Cc1ccc(cc1)C(C)C(=O)O", "MOL_002", "Ibuprofen"),
        ("CC(=O)Nc1ccc(O)cc1", "MOL_003", "Acetaminophen"),
        ("COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1", "MOL_004", "Indomethacin"),
        ("CC(C)NCC(O)COc1cccc2ccccc12", "MOL_005", "Propranolol"),
        ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "MOL_006", "Caffeine"),
        ("CC(=O)Oc1ccccc1C(=O)O", "MOL_007", "Aspirin_Duplicate"),
        ("INVALID_SMILES_STRING", "MOL_008", "Broken_Molecule"),
        ("CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)O", "MOL_009", "Long_Chain_Lipid_Fail"),
        ("Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1Nc1nc(-c2cccnc2)nc2nn(C)cc12", "MOL_010", "Heavy_Kinase_Inhibitor"),
    ]
    with open(library_path, "w", encoding="utf-8") as f:
        f.write("smiles\tmol_id\tname\n")
        for smi, mol_id, name in sample_entries:
            f.write(f"{smi}\t{mol_id}\t{name}\n")

    # 2. Sample reference molecule (Salicylic acid - structurally related to Aspirin)
    ref_path = out / "reference_ligand.smi"
    ref_path.write_text("O=C(O)c1ccccc1O\tREF_SALICYLIC\tSalicylic_Acid\n", encoding="utf-8")

    # 3. Minimal valid protein PDB fragment (3-residue alpha-helix backbone + sidechain)
    pdb_path = out / "sample_protein.pdb"
    pdb_content = "\n".join([
        "ATOM      1  N   ALA A   1      11.104  13.207   2.100  1.00 20.00           N",
        "ATOM      2  CA  ALA A   1      12.560  13.207   2.100  1.00 20.00           C",
        "ATOM      3  C   ALA A   1      13.063  11.771   2.100  1.00 20.00           C",
        "ATOM      4  O   ALA A   1      12.290  10.814   2.100  1.00 20.00           O",
        "ATOM      5  CB  ALA A   1      13.100  13.978   3.300  1.00 20.00           C",
        "ATOM      6  N   GLY A   2      14.379  11.630   2.100  1.00 20.00           N",
        "ATOM      7  CA  GLY A   2      15.000  10.310   2.100  1.00 20.00           C",
        "ATOM      8  C   GLY A   2      16.510  10.390   2.100  1.00 20.00           C",
        "ATOM      9  O   GLY A   2      17.130  11.450   2.100  1.00 20.00           O",
        "ATOM     10  N   VAL A   3      17.100   9.200   2.100  1.00 20.00           N",
        "ATOM     11  CA  VAL A   3      18.550   9.090   2.100  1.00 20.00           C",
        "ATOM     12  C   VAL A   3      19.010   7.640   2.100  1.00 20.00           C",
        "ATOM     13  O   VAL A   3      18.210   6.700   2.100  1.00 20.00           O",
        "END",
    ])
    pdb_path.write_text(pdb_content + "\n", encoding="utf-8")

    return {
        "library": library_path,
        "reference": ref_path,
        "protein": pdb_path,
    }
