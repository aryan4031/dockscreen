"""Module 4B: AutoDock Vina integration, parallel batch docking, and pose management."""

from __future__ import annotations

import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.config import DockingConfig
from src.database import JobDatabase
from src.preparation import prepare_ligand_pdbqt


@dataclass
class DockingTaskResult:
    """Result of docking a single ligand against the target receptor."""

    mol_id: str
    status: str  # "success" or "failed"
    docking_score: float | None
    pose_path: str | None
    error_message: str | None = None


def resolve_vina_executable(preferred: str = "vina") -> str:
    """Locate the AutoDock Vina binary (local bin/vina.exe, PATH, or explicit path)."""
    preferred_path = Path(preferred)
    if preferred_path.is_file():
        return str(preferred_path.resolve())

    local_bin = Path(__file__).resolve().parent.parent / "bin" / "vina.exe"
    if local_bin.is_file():
        return str(local_bin)

    on_path = shutil.which(preferred) or shutil.which("vina")
    if on_path:
        return on_path

    raise FileNotFoundError(
        "AutoDock Vina executable not found. Place 'vina.exe' in DockScreen/bin/ or add 'vina' to PATH."
    )


def parse_vina_score(stdout_text: str, pose_pdbqt_path: Path | None = None) -> float | None:
    """Extract the top (mode 1) binding affinity in kcal/mol from Vina output or PDBQT pose."""
    if pose_pdbqt_path and pose_pdbqt_path.exists():
        for line in pose_pdbqt_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("REMARK VINA RESULT:"):
                match = re.search(r"REMARK VINA RESULT:\s+(-?\d+(?:\.\d+)?)", line)
                if match:
                    return float(match.group(1))

    for line in stdout_text.splitlines():
        match = re.match(r"^\s*1\s+(-?\d+(?:\.\d+)?)\s+", line)
        if match:
            return float(match.group(1))

    return None


def dock_single_ligand(
    mol_id: str,
    smiles: str,
    receptor_pdbqt: str | Path,
    output_dir: str | Path,
    config: DockingConfig,
    vina_exe: str | None = None,
) -> DockingTaskResult:
    """Prepare a ligand and dock it using the local AutoDock Vina engine."""
    out_dir = Path(output_dir)
    ligands_dir = out_dir / "ligands_pdbqt"
    poses_dir = out_dir / "poses"
    ligands_dir.mkdir(parents=True, exist_ok=True)
    poses_dir.mkdir(parents=True, exist_ok=True)

    try:
        exe = vina_exe or resolve_vina_executable(config.vina_executable)
    except FileNotFoundError as exc:
        return DockingTaskResult(
            mol_id=mol_id,
            status="failed",
            docking_score=None,
            pose_path=None,
            error_message=str(exc),
        )

    prep = prepare_ligand_pdbqt(mol_id, smiles, ligands_dir, seed=config.seed)
    if not prep.success or prep.pdbqt_path is None:
        return DockingTaskResult(
            mol_id=mol_id,
            status="failed",
            docking_score=None,
            pose_path=None,
            error_message=f"Ligand preparation failed: {prep.error_message}",
        )

    safe_name = prep.pdbqt_path.stem
    pose_path = poses_dir / f"{safe_name}_out.pdbqt"

    cmd = [
        exe,
        "--receptor", str(Path(receptor_pdbqt).resolve()),
        "--ligand", str(prep.pdbqt_path.resolve()),
        "--center_x", str(config.center_x),
        "--center_y", str(config.center_y),
        "--center_z", str(config.center_z),
        "--size_x", str(config.size_x),
        "--size_y", str(config.size_y),
        "--size_z", str(config.size_z),
        "--exhaustiveness", str(config.exhaustiveness),
        "--num_modes", str(config.num_modes),
        "--energy_range", str(config.energy_range),
        "--seed", str(config.seed),
        "--cpu", "1",
        "--out", str(pose_path.resolve()),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "Unknown Vina error").strip()
            return DockingTaskResult(
                mol_id=mol_id,
                status="failed",
                docking_score=None,
                pose_path=None,
                error_message=f"Vina exited with code {proc.returncode}: {err[:300]}",
            )

        score = parse_vina_score(proc.stdout, pose_path)
        if score is None:
            return DockingTaskResult(
                mol_id=mol_id,
                status="failed",
                docking_score=None,
                pose_path=str(pose_path) if pose_path.exists() else None,
                error_message="Vina completed but no binding affinity score could be parsed.",
            )

        return DockingTaskResult(
            mol_id=mol_id,
            status="success",
            docking_score=score,
            pose_path=str(pose_path),
        )

    except subprocess.TimeoutExpired:
        return DockingTaskResult(
            mol_id=mol_id,
            status="failed",
            docking_score=None,
            pose_path=None,
            error_message="AutoDock Vina timed out (>300s).",
        )
    except Exception as exc:
        return DockingTaskResult(
            mol_id=mol_id,
            status="failed",
            docking_score=None,
            pose_path=None,
            error_message=str(exc),
        )


def run_batch_docking(
    job_id: str,
    db: JobDatabase,
    receptor_pdbqt: str | Path,
    output_dir: str | Path,
    config: DockingConfig,
    progress_callback: Callable[[dict[str, int]], None] | None = None,
) -> dict[str, int]:
    """Execute pending docking tasks in parallel batches with SQLite checkpointing."""
    vina_exe = resolve_vina_executable(config.vina_executable)
    pending_tasks = db.get_pending_tasks(job_id)

    if not pending_tasks:
        progress = db.get_job_progress(job_id)
        db.mark_job_status(job_id, "completed")
        return progress

    batch_size = max(1, config.batch_size)
    workers = max(1, config.max_workers)

    for start in range(0, len(pending_tasks), batch_size):
        batch = pending_tasks[start : start + batch_size]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    dock_single_ligand,
                    task["mol_id"],
                    task["smiles"],
                    receptor_pdbqt,
                    output_dir,
                    config,
                    vina_exe,
                ): task["mol_id"]
                for task in batch
            }

            for future in as_completed(futures):
                result = future.result()
                db.update_task_result(
                    job_id=job_id,
                    mol_id=result.mol_id,
                    status=result.status,
                    docking_score=result.docking_score,
                    pose_path=result.pose_path,
                    error_message=result.error_message,
                )
                if progress_callback is not None:
                    progress_callback(db.get_job_progress(job_id))

    final_progress = db.get_job_progress(job_id)
    if final_progress["pending"] == 0:
        db.mark_job_status(job_id, "completed")
    return final_progress
