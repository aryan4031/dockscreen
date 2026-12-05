"""Module 2: RDKit preliminary molecular screening and reference similarity engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, QED, rdFingerprintGenerator, rdMolDescriptors

from src.config import PropertyThresholds, ScreeningConfig
from src.input_handler import MoleculeRecord


@dataclass
class ScreeningSummary:
    """Summary statistics for a preliminary screening run."""

    total_input: int
    valid_count: int
    invalid_count: int
    duplicate_count: int
    accepted_count: int
    rejected_count: int
    selected_for_docking_count: int
    mode: str
    rejection_breakdown: dict[str, int]


@dataclass
class ScreeningResult:
    """Complete output of the preliminary screening stage."""

    accepted_df: pd.DataFrame
    rejected_df: pd.DataFrame
    selected_df: pd.DataFrame
    summary: ScreeningSummary


def compute_descriptors(mol: Chem.Mol) -> dict[str, float | int]:
    """Calculate physicochemical descriptors and Lipinski Rule of Five violations."""
    mw = round(float(Descriptors.MolWt(mol)), 3)
    logp = round(float(Descriptors.MolLogP(mol)), 3)
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 3)
    rot_bonds = int(Lipinski.NumRotatableBonds(mol))
    qed_score = round(float(QED.qed(mol)), 3)

    violations = 0
    if mw > 500.0:
        violations += 1
    if logp > 5.0:
        violations += 1
    if hbd > 5:
        violations += 1
    if hba > 10:
        violations += 1

    return {
        "mw": mw,
        "logp": logp,
        "hbd": hbd,
        "hba": hba,
        "tpsa": tpsa,
        "rotatable_bonds": rot_bonds,
        "lipinski_violations": violations,
        "qed": qed_score,
    }


def _check_property_thresholds(desc: dict[str, float | int], t: PropertyThresholds) -> list[str]:
    """Return a list of property filter failure reasons (empty if molecule passes)."""
    reasons: list[str] = []
    if desc["mw"] < t.mw_min or desc["mw"] > t.mw_max:
        reasons.append(f"MW {desc['mw']:.1f} outside [{t.mw_min}, {t.mw_max}]")
    if desc["logp"] < t.logp_min or desc["logp"] > t.logp_max:
        reasons.append(f"LogP {desc['logp']:.2f} outside [{t.logp_min}, {t.logp_max}]")
    if desc["hbd"] > t.hbd_max:
        reasons.append(f"HBD {desc['hbd']} > {t.hbd_max}")
    if desc["hba"] > t.hba_max:
        reasons.append(f"HBA {desc['hba']} > {t.hba_max}")
    if desc["tpsa"] > t.tpsa_max:
        reasons.append(f"TPSA {desc['tpsa']:.1f} > {t.tpsa_max}")
    if desc["rotatable_bonds"] > t.rotatable_bonds_max:
        reasons.append(f"Rotatable bonds {desc['rotatable_bonds']} > {t.rotatable_bonds_max}")
    if desc["lipinski_violations"] > t.max_lipinski_violations:
        reasons.append(
            f"Lipinski violations {desc['lipinski_violations']} > {t.max_lipinski_violations}"
        )
    return reasons


def run_screening(
    molecules: Iterable[MoleculeRecord],
    reference: MoleculeRecord | None,
    config: ScreeningConfig,
) -> ScreeningResult:
    """Screen a stream or list of molecules using property, reference, or combined mode."""
    mode = config.mode.lower().strip()
    if mode not in {"property", "reference", "combined"}:
        raise ValueError(f"Unsupported screening mode: {config.mode}")

    if mode in {"reference", "combined"} and (reference is None or reference.mol is None):
        raise ValueError(f"Reference molecule is required for '{mode}' screening mode.")

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=config.fingerprint_radius,
        fpSize=config.fingerprint_bits,
    )
    ref_fp = fp_gen.GetFingerprint(reference.mol) if (reference and reference.mol) else None

    seen_smiles: set[str] = set()
    accepted_rows: list[dict] = []
    rejected_rows: list[dict] = []
    rejection_breakdown: dict[str, int] = {}

    total_input = 0
    valid_count = 0
    invalid_count = 0
    duplicate_count = 0

    def _record_rejection(row: dict, primary_reason: str) -> None:
        rejected_rows.append(row)
        rejection_breakdown[primary_reason] = rejection_breakdown.get(primary_reason, 0) + 1

    for rec in molecules:
        total_input += 1
        if not rec.is_valid or rec.mol is None:
            invalid_count += 1
            reason = rec.error_reason or "Invalid molecular structure"
            _record_rejection(
                {
                    "mol_id": rec.mol_id,
                    "name": rec.name,
                    "smiles": rec.smiles,
                    "rejection_reason": reason,
                },
                "Invalid structure",
            )
            continue

        valid_count += 1

        if config.property_thresholds.remove_duplicates:
            if rec.smiles in seen_smiles:
                duplicate_count += 1
                _record_rejection(
                    {
                        "mol_id": rec.mol_id,
                        "name": rec.name,
                        "smiles": rec.smiles,
                        "rejection_reason": "Duplicate structure (canonical SMILES already seen)",
                    },
                    "Duplicate structure",
                )
                continue
            seen_smiles.add(rec.smiles)

        desc = compute_descriptors(rec.mol)
        similarity = 0.0
        if ref_fp is not None:
            cand_fp = fp_gen.GetFingerprint(rec.mol)
            similarity = round(float(DataStructs.TanimotoSimilarity(ref_fp, cand_fp)), 4)

        reasons: list[str] = []
        primary_category = ""

        if mode in {"property", "combined"}:
            prop_reasons = _check_property_thresholds(desc, config.property_thresholds)
            if prop_reasons:
                reasons.extend(prop_reasons)
                primary_category = "Property / Lipinski filter"

        if mode in {"reference", "combined"}:
            if similarity < config.similarity_threshold:
                reasons.append(
                    f"Tanimoto similarity {similarity:.3f} < {config.similarity_threshold:.3f}"
                )
                if not primary_category:
                    primary_category = "Low reference similarity"

        row_data = {
            "mol_id": rec.mol_id,
            "name": rec.name,
            "smiles": rec.smiles,
            "similarity": similarity,
            **desc,
        }

        if reasons:
            row_data["rejection_reason"] = "; ".join(reasons)
            _record_rejection(row_data, primary_category)
        else:
            accepted_rows.append(row_data)

    accepted_df = pd.DataFrame(accepted_rows)
    rejected_df = pd.DataFrame(rejected_rows)

    if not accepted_df.empty:
        if mode in {"reference", "combined"}:
            accepted_df = accepted_df.sort_values(
                by=["similarity", "qed"],
                ascending=[False, False],
            ).reset_index(drop=True)
        else:
            accepted_df = accepted_df.sort_values(
                by=["lipinski_violations", "qed"],
                ascending=[True, False],
            ).reset_index(drop=True)

    selected_df = accepted_df.head(config.top_n_to_dock).copy() if not accepted_df.empty else pd.DataFrame()

    summary = ScreeningSummary(
        total_input=total_input,
        valid_count=valid_count,
        invalid_count=invalid_count,
        duplicate_count=duplicate_count,
        accepted_count=len(accepted_df),
        rejected_count=len(rejected_df),
        selected_for_docking_count=len(selected_df),
        mode=mode,
        rejection_breakdown=rejection_breakdown,
    )

    return ScreeningResult(
        accepted_df=accepted_df,
        rejected_df=rejected_df,
        selected_df=selected_df,
        summary=summary,
    )
