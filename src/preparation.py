"""Module 3: Automated ligand (RDKit + Meeko) and receptor (PDB -> PDBQT) preparation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem


@dataclass
class PreparedLigand:
    """Result of preparing a single ligand for AutoDock Vina."""

    mol_id: str
    pdbqt_path: Path | None
    success: bool
    error_message: str | None = None


@dataclass
class PreparedReceptor:
    """Result of preparing a target protein PDB into a Vina-ready PDBQT receptor."""

    pdbqt_path: Path | None
    cleaned_pdb_path: Path | None
    success: bool
    method_used: str = ""
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None


def _sanitize_filename(name: str) -> str:
    """Convert a molecule ID into a safe filesystem filename."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned or "ligand"


def prepare_ligand_pdbqt(
    mol_id: str,
    smiles: str,
    output_dir: str | Path,
    seed: int = 42,
) -> PreparedLigand:
    """Generate 3D conformer, add hydrogens, minimize, and write PDBQT via Meeko."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = _sanitize_filename(mol_id)
    pdbqt_path = out_dir / f"{safe_id}.pdbqt"

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return PreparedLigand(
                mol_id=mol_id,
                pdbqt_path=None,
                success=False,
                error_message="Invalid SMILES during ligand preparation.",
            )

        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        embed_status = AllChem.EmbedMolecule(mol, params)
        if embed_status != 0:
            params.useRandomCoords = True
            embed_status = AllChem.EmbedMolecule(mol, params)
            if embed_status != 0:
                return PreparedLigand(
                    mol_id=mol_id,
                    pdbqt_path=None,
                    success=False,
                    error_message="3D conformer generation (ETKDGv3) failed.",
                )

        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)

        preparator = MoleculePreparation()
        setups = preparator.prepare(mol)
        if not setups:
            return PreparedLigand(
                mol_id=mol_id,
                pdbqt_path=None,
                success=False,
                error_message="Meeko MoleculePreparation returned no setups.",
            )

        pdbqt_string, is_ok, err_msg = PDBQTWriterLegacy.write_string(setups[0])
        if not is_ok or not pdbqt_string.strip():
            return PreparedLigand(
                mol_id=mol_id,
                pdbqt_path=None,
                success=False,
                error_message=err_msg or "Meeko failed to generate PDBQT string.",
            )

        pdbqt_path.write_text(pdbqt_string, encoding="utf-8")
        return PreparedLigand(mol_id=mol_id, pdbqt_path=pdbqt_path, success=True)

    except Exception as exc:
        return PreparedLigand(
            mol_id=mol_id,
            pdbqt_path=None,
            success=False,
            error_message=str(exc),
        )


def _clean_pdb_lines(pdb_path: Path) -> tuple[list[str], list[str]]:
    """Keep standard protein ATOM lines, resolve altLocs, and strip water/HETATM ligands."""
    cleaned: list[str] = []
    warnings: list[str] = []
    stripped_hetatm = 0

    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        record = line[:6].strip()
        if record == "ATOM" and len(line) >= 54:
            alt_loc = line[16]
            if alt_loc not in (" ", "A"):
                continue
            # Clear altLoc indicator to space for downstream tools
            fixed_line = line[:16] + " " + line[17:]
            cleaned.append(fixed_line)
        elif record == "TER":
            cleaned.append(line)
        elif record == "HETATM":
            stripped_hetatm += 1

    if stripped_hetatm > 0:
        warnings.append(f"Removed {stripped_hetatm} HETATM/water records during protein cleaning.")
    if cleaned and not cleaned[-1].startswith("END"):
        cleaned.append("END")

    return cleaned, warnings


def _autodock_atom_type(atom: Chem.Atom) -> str:
    """Map an RDKit atom to an AutoDock4/Vina atom type."""
    symbol = atom.GetSymbol()
    if symbol == "C":
        return "A" if atom.GetIsAromatic() else "C"
    if symbol == "N":
        # Nitrogen that can accept H-bonds
        return "NA" if atom.GetTotalNumHs() == 0 and not atom.GetIsAromatic() else "N"
    if symbol == "O":
        return "OA"
    if symbol == "S":
        return "SA" if atom.GetTotalValence() <= 2 else "S"
    if symbol == "H":
        for nbr in atom.GetNeighbors():
            if nbr.GetSymbol() in {"N", "O", "S"}:
                return "HD"
        return "H"
    return symbol[:2].ljust(2)


def prepare_receptor_pdbqt(
    pdb_path: str | Path,
    output_dir: str | Path,
) -> PreparedReceptor:
    """Clean a PDB receptor, add hydrogens, compute Gasteiger charges, and write PDBQT."""
    src_path = Path(pdb_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned_pdb_path = out_dir / f"{src_path.stem}_cleaned.pdb"
    pdbqt_path = out_dir / f"{src_path.stem}.pdbqt"

    try:
        cleaned_lines, warnings = _clean_pdb_lines(src_path)
        if not any(line.startswith("ATOM") for line in cleaned_lines):
            return PreparedReceptor(
                pdbqt_path=None,
                cleaned_pdb_path=None,
                success=False,
                error_message="No protein ATOM records found after cleaning PDB.",
            )

        cleaned_pdb_text = "\n".join(cleaned_lines) + "\n"
        cleaned_pdb_path.write_text(cleaned_pdb_text, encoding="utf-8")

        mol = Chem.MolFromPDBBlock(cleaned_pdb_text, sanitize=False, removeHs=False)
        if mol is None:
            return PreparedReceptor(
                pdbqt_path=None,
                cleaned_pdb_path=cleaned_pdb_path,
                success=False,
                warnings=warnings,
                error_message="RDKit could not parse cleaned PDB structure.",
            )

        try:
            Chem.SanitizeMol(mol)
        except Exception as san_exc:
            warnings.append(f"Partial PDB sanitization warning (proceeding with fallback): {san_exc}")
            mol.UpdatePropertyCache(strict=False)

        mol_h = Chem.AddHs(mol, addCoords=True)
        try:
            AllChem.ComputeGasteigerCharges(mol_h)
        except Exception as chg_exc:
            warnings.append(f"Gasteiger charge fallback to 0.0: {chg_exc}")

        conf = mol_h.GetConformer()
        pdbqt_lines: list[str] = []
        atom_idx = 1

        for atom in mol_h.GetAtoms():
            info = atom.GetPDBResidueInfo()
            pos = conf.GetAtomPosition(atom.GetIdx())
            ad_type = _autodock_atom_type(atom)
            try:
                charge = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
                if charge != charge:  # NaN check
                    charge = 0.0
            except ValueError:
                charge = 0.0

            if info is not None:
                atom_name = info.GetName()[:4].ljust(4)
                res_name = info.GetResidueName()[:3].rjust(3)
                chain_id = (info.GetChainId() or "A")[0]
                res_num = info.GetResidueNumber()
            else:
                atom_name = f" {atom.GetSymbol():<3}"[:4]
                res_name = "UNK"
                chain_id = "A"
                res_num = 1

            line = (
                f"ATOM  {atom_idx:5d} {atom_name} {res_name} {chain_id}{res_num:4d}    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {charge:+6.3f} {ad_type:<2}"
            )
            pdbqt_lines.append(line)
            atom_idx += 1

        pdbqt_path.write_text("\n".join(pdbqt_lines) + "\n", encoding="utf-8")
        return PreparedReceptor(
            pdbqt_path=pdbqt_path,
            cleaned_pdb_path=cleaned_pdb_path,
            success=True,
            method_used="RDKit_PDB_Cleanup_AddHs_Gasteiger_PDBQT",
            warnings=warnings,
        )

    except Exception as exc:
        return PreparedReceptor(
            pdbqt_path=None,
            cleaned_pdb_path=cleaned_pdb_path if cleaned_pdb_path.exists() else None,
            success=False,
            error_message=str(exc),
        )
