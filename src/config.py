"""Default configuration and scientific constants for DockScreen."""

from dataclasses import dataclass, field


@dataclass
class PropertyThresholds:
    """Configurable physicochemical and Lipinski Rule of Five thresholds."""

    mw_min: float = 0.0
    mw_max: float = 500.0
    logp_min: float = -2.0
    logp_max: float = 5.0
    hbd_max: int = 5
    hba_max: int = 10
    tpsa_max: float = 140.0
    rotatable_bonds_max: int = 10
    max_lipinski_violations: int = 1
    remove_duplicates: bool = True


@dataclass
class ScreeningConfig:
    """Configuration for preliminary screening and candidate selection."""

    mode: str = "combined"  # "property", "reference", or "combined"
    similarity_threshold: float = 0.30
    fingerprint_radius: int = 2
    fingerprint_bits: int = 2048
    top_n_to_dock: int = 20
    property_thresholds: PropertyThresholds = field(default_factory=PropertyThresholds)


@dataclass
class DockingConfig:
    """Configuration for AutoDock Vina molecular docking."""

    center_x: float = 0.0
    center_y: float = 0.0
    center_z: float = 0.0
    size_x: float = 20.0
    size_y: float = 20.0
    size_z: float = 20.0
    exhaustiveness: int = 8
    num_modes: int = 9
    energy_range: int = 3
    seed: int = 42
    max_workers: int = 2
    batch_size: int = 100
    auto_box_from_protein: bool = True
    vina_executable: str = "vina"


SUPPORTED_LIGAND_EXTENSIONS = {".sdf", ".mol2", ".smi", ".smiles", ".csv", ".txt"}
SUPPORTED_PROTEIN_EXTENSIONS = {".pdb"}
