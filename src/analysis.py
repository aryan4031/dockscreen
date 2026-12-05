"""Module 5A: Reference comparison, final ranking, and CSV/Excel/Pose/Report exports."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd


def build_ranked_results_table(
    raw_df: pd.DataFrame,
    ref_id: str | None = None,
    ref_score: float | None = None,
) -> pd.DataFrame:
    """Rank docked candidates by Vina score (most negative first) and compare to reference."""
    if raw_df.empty:
        return pd.DataFrame(
            columns=[
                "mol_id", "name", "mw", "logp", "similarity",
                "docking_score", "reference_score", "score_difference",
                "docking_status", "final_rank",
            ]
        )

    df = raw_df.copy()
    df["docking_status"] = df["status"].map(lambda s: "Success" if s == "success" else "Failure")
    df["reference_id"] = ref_id or "N/A"
    df["reference_score"] = float(ref_score) if ref_score is not None else None

    if ref_score is not None:
        df["score_difference"] = df["docking_score"].apply(
            lambda s: round(float(s) - float(ref_score), 3) if pd.notna(s) else None
        )
    else:
        df["score_difference"] = None

    success_df = df[df["status"] == "success"].sort_values(
        by=["docking_score", "similarity"],
        ascending=[True, False],
    ).copy()
    success_df["final_rank"] = range(1, len(success_df) + 1)

    failed_df = df[df["status"] != "success"].copy()
    failed_df["final_rank"] = None

    ranked = pd.concat([success_df, failed_df], ignore_index=True)

    ordered_cols = [
        "mol_id",
        "name",
        "mw",
        "logp",
        "similarity",
        "docking_score",
        "reference_score",
        "score_difference",
        "docking_status",
        "final_rank",
        "hbd",
        "hba",
        "tpsa",
        "rotatable_bonds",
        "lipinski_violations",
        "qed",
        "smiles",
        "pose_path",
        "error_message",
        "reference_id",
    ]
    existing_cols = [c for c in ordered_cols if c in ranked.columns]
    return ranked[existing_cols]


def export_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def export_excel_bytes(
    ranked_df: pd.DataFrame,
    rejected_df: pd.DataFrame,
    summary_info: dict[str, Any],
) -> bytes:
    """Create a multi-sheet Excel workbook with ranked results, rejections, and summary."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        ranked_df.to_excel(writer, sheet_name="Ranked_Results", index=False)
        if not rejected_df.empty:
            rejected_df.to_excel(writer, sheet_name="Rejected_Molecules", index=False)
        summary_rows = [{"Metric": k, "Value": str(v)} for k, v in summary_info.items()]
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Screening_Summary", index=False)
    buffer.seek(0)
    return buffer.getvalue()


def export_poses_zip_bytes(ranked_df: pd.DataFrame) -> bytes:
    """Bundle all generated docking pose (.pdbqt) files into an in-memory ZIP archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if "pose_path" in ranked_df.columns:
            for _, row in ranked_df.iterrows():
                pose_str = row.get("pose_path")
                if not pose_str or pd.isna(pose_str):
                    continue
                pose_file = Path(str(pose_str))
                if pose_file.exists():
                    zf.write(pose_file, arcname=pose_file.name)
    buffer.seek(0)
    return buffer.getvalue()


def generate_markdown_report(
    job_meta: dict[str, Any],
    ranked_df: pd.DataFrame,
    rejected_df: pd.DataFrame,
    top_n: int = 10,
) -> str:
    """Generate a scientific virtual screening summary report in Markdown."""
    top_hits = ranked_df[ranked_df["docking_status"] == "Success"].head(top_n)
    lines = [
        "# DockScreen Virtual Screening & Molecular Docking Report",
        "",
        "## 1. Job Summary",
        f"- **Job ID**: `{job_meta.get('job_id', 'N/A')}`",
        f"- **Target Protein**: `{job_meta.get('protein_name', 'N/A')}`",
        f"- **Reference Molecule**: `{job_meta.get('ref_id', 'N/A')}`",
        f"- **Reference Docking Score**: `{job_meta.get('ref_score', 'N/A')} kcal/mol`",
        f"- **Screening Mode**: `{job_meta.get('screening_mode', 'N/A')}`",
        f"- **Total Uploaded Molecules**: `{job_meta.get('total_uploaded', 0)}`",
        f"- **Accepted (Post-Screening)**: `{job_meta.get('accepted_count', 0)}`",
        f"- **Rejected (Post-Screening)**: `{job_meta.get('rejected_count', len(rejected_df))}`",
        f"- **Selected for Docking**: `{job_meta.get('selected_count', 0)}`",
        "",
        f"## 2. Top {len(top_hits)} Docked Candidates",
        "",
    ]

    if top_hits.empty:
        lines.append("No successful docking results were recorded.")
    else:
        display_cols = [
            "final_rank", "mol_id", "name", "docking_score",
            "reference_score", "score_difference", "similarity", "mw", "logp",
        ]
        cols = [c for c in display_cols if c in top_hits.columns]
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        lines.append(header)
        lines.append(sep)
        for _, row in top_hits[cols].iterrows():
            vals = [str(row[c]) if pd.notna(row[c]) else "N/A" for c in cols]
            lines.append("| " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "## 3. Scientific Interpretation & Limitations",
        "- AutoDock Vina scores (kcal/mol) are computational estimates within a simplified scoring model.",
        "- A more negative Vina score indicates a more favorable predicted pose within the model, **not** proven experimental binding affinity.",
        "- Lipinski's Rule of Five and Tanimoto similarity are preliminary filters and do **not** guarantee biological activity.",
        "- Experimental biochemical and cellular validation is required before making claims about biological efficacy.",
    ])
    return "\n".join(lines)
