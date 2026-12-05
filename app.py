"""Module 6: Streamlit Web Dashboard for DockScreen."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from src.analysis import (
    build_ranked_results_table,
    export_csv_bytes,
    export_excel_bytes,
    export_poses_zip_bytes,
    generate_markdown_report,
)
from src.config import DockingConfig, PropertyThresholds, ScreeningConfig
from src.database import JobDatabase
from src.docking import run_batch_docking
from src.input_handler import (
    create_sample_dataset,
    inspect_protein_pdb,
    load_reference_molecule,
)
from src.pipeline import run_full_screening_pipeline
from src.preparation import prepare_receptor_pdbqt

st.set_page_config(
    page_title="DockScreen — Computational Biotechnology & Docking",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bio-navy: #0B3B49;
        --bio-teal: #0F766E;
        --bio-emerald: #10B981;
        --bio-bg: #F3F8F9;
        --bio-card: #FFFFFF;
        --bio-border: #D2E4E8;
        --bio-text: #0F172A;
        --bio-muted: #475569;
    }

    .stApp {
        background: linear-gradient(180deg, #F3F8F9 0%, #EAF3F5 100%);
        color: var(--bio-text);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B3B49 0%, #0E4D5C 100%);
        border-right: 1px solid #165B6C;
    }

    section[data-testid="stSidebar"] * {
        color: #E6F4F6 !important;
    }

    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] select,
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #092F3A !important;
        color: #FFFFFF !important;
        border-color: #1F6E80 !important;
    }

    section[data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(90deg, #10B981 0%, #0F766E 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    .bio-hero {
        background: linear-gradient(135deg, #0B3B49 0%, #0F766E 65%, #115E59 100%);
        color: #FFFFFF;
        padding: 28px 32px;
        border-radius: 16px;
        border: 1px solid #1E7A72;
        box-shadow: 0 10px 28px rgba(11, 59, 73, 0.14);
        margin-bottom: 20px;
    }

    .bio-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid rgba(110, 231, 183, 0.45);
        color: #A7F3D0;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.08em;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
    }

    .bio-hero h1 {
        color: #FFFFFF !important;
        font-size: 34px;
        font-weight: 800;
        margin: 0 0 8px 0;
        letter-spacing: -0.02em;
    }

    .bio-hero p {
        color: #D1FAE5;
        font-size: 15px;
        line-height: 1.6;
        margin: 0;
        max-width: 820px;
    }

    .bio-pipeline-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 16px;
    }

    .bio-step-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #ECFDF5;
        font-size: 12px;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 8px;
    }

    div[data-testid="stMetric"] {
        background: var(--bio-card);
        border: 1px solid var(--bio-border);
        border-left: 4px solid var(--bio-teal);
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0F766E 0%, #10B981 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.6rem 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 118, 110, 0.25);
    }

    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #0B5D57 0%, #059669 100%);
    }

    .bio-section-title {
        font-size: 20px;
        font-weight: 700;
        color: var(--bio-navy);
        border-bottom: 2px solid var(--bio-border);
        padding-bottom: 6px;
        margin: 18px 0 12px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DB_PATH = Path("jobs/dockscreen.db")
JOBS_ROOT = Path("jobs")


def _parse_pdbqt_coords(pdbqt_path: str | Path) -> pd.DataFrame:
    """Extract atom coordinates and elements from the first model of a PDBQT pose file."""
    rows = []
    for line in Path(pdbqt_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            try:
                atom_name = line[12:16].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                elem = line[77:79].strip() if len(line) >= 79 else atom_name[0]
                rows.append({"atom": atom_name, "element": elem, "x": x, "y": y, "z": z})
            except ValueError:
                continue
    return pd.DataFrame(rows)


def _save_uploaded_file(uploaded_file, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / uploaded_file.name
    dest.write_bytes(uploaded_file.getvalue())
    return dest


# --- HEADER ---
st.markdown(
    """
    <div class="bio-hero">
        <div class="bio-badge">IN SILICO DRUG DISCOVERY • COMPUTATIONAL BIOTECHNOLOGY</div>
        <h1>🧬 DockScreen — Virtual Screening &amp; Molecular Docking</h1>
        <p>
            Automated high-throughput ligand screening powered by <strong>RDKit</strong>,
            <strong>Meeko</strong>, and <strong>AutoDock Vina</strong>. Screen thousands of candidate
            compounds against a target protein, compare against a reference ligand, and rank binding poses.
        </p>
        <div class="bio-pipeline-bar">
            <span class="bio-step-pill">1. Library &amp; PDB Input</span>
            <span class="bio-step-pill">2. RDKit &amp; Tanimoto Filter</span>
            <span class="bio-step-pill">3. 3D Conformer &amp; Meeko Prep</span>
            <span class="bio-step-pill">4. AutoDock Vina Docking</span>
            <span class="bio-step-pill">5. Reference Ranking &amp; Export</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info(
    "**Scientific Notice**: Docking scores (kcal/mol) and drug-likeness rules are computational predictions. "
    "A more negative Vina score indicates a more favorable predicted pose within the scoring model, "
    "not proven experimental binding affinity. Experimental validation is required before making biological claims."
)

# --- SIDEBAR: SETTINGS & SAMPLE DATA ---
with st.sidebar:
    st.header("⚙️ Screening & Docking Settings")

    if st.button("🧪 Load Sample Dataset", use_container_width=True):
        sample_paths = create_sample_dataset("sample_data")
        st.session_state["sample_paths"] = {k: str(v) for k, v in sample_paths.items()}
        st.success("Sample dataset loaded in sample_data/!")

    st.subheader("1. Screening Mode")
    screening_mode = st.selectbox(
        "Select screening strategy",
        options=["combined", "property", "reference"],
        format_func=lambda m: {
            "combined": "Combined (Properties + Reference Similarity)",
            "property": "Property-Based (Lipinski & Physicochemical)",
            "reference": "Reference Molecule Similarity (Tanimoto)",
        }[m],
    )

    similarity_threshold = st.slider(
        "Minimum Tanimoto Similarity",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.05,
    )

    top_n_to_dock = st.number_input(
        "Max Candidates to Dock",
        min_value=1,
        max_value=50000,
        value=10,
        step=5,
    )

    with st.expander("Physicochemical Thresholds (RDKit)", expanded=False):
        mw_max = st.number_input("Max Molecular Weight (Da)", value=500.0, step=10.0)
        logp_max = st.number_input("Max LogP", value=5.0, step=0.5)
        hbd_max = st.number_input("Max H-Bond Donors", value=5, step=1)
        hba_max = st.number_input("Max H-Bond Acceptors", value=10, step=1)
        tpsa_max = st.number_input("Max TPSA (Å²)", value=140.0, step=5.0)
        rot_max = st.number_input("Max Rotatable Bonds", value=10, step=1)
        max_viol = st.number_input("Max Lipinski Violations", min_value=0, max_value=4, value=1)
        remove_dups = st.checkbox("Remove duplicate structures", value=True)

    with st.expander("AutoDock Vina Parameters", expanded=False):
        auto_box = st.checkbox("Auto-compute search box from protein", value=True)
        center_x = st.number_input("Box Center X", value=0.0, disabled=auto_box)
        center_y = st.number_input("Box Center Y", value=0.0, disabled=auto_box)
        center_z = st.number_input("Box Center Z", value=0.0, disabled=auto_box)
        size_x = st.number_input("Box Size X (Å)", value=20.0, min_value=5.0, disabled=auto_box)
        size_y = st.number_input("Box Size Y (Å)", value=20.0, min_value=5.0, disabled=auto_box)
        size_z = st.number_input("Box Size Z (Å)", value=20.0, min_value=5.0, disabled=auto_box)
        exhaustiveness = st.slider("Exhaustiveness", min_value=1, max_value=16, value=4)
        num_modes = st.slider("Number of Poses", min_value=1, max_value=20, value=5)
        max_workers = st.slider("Parallel Docking Workers", min_value=1, max_value=8, value=2)
        batch_size = st.number_input("Batch Size", min_value=10, max_value=1000, value=100, step=10)

# --- INPUT SECTION ---
st.header("1. Upload Inputs")
col_lib, col_ref, col_prot = st.columns(3)

sample_paths = st.session_state.get("sample_paths", {})

with col_lib:
    st.subheader("A. Molecular Library")
    lib_upload = st.file_uploader(
        "Upload SDF, MOL2, SMILES, or CSV",
        type=["sdf", "mol2", "smi", "smiles", "csv", "txt"],
    )
    if lib_upload is None and "library" in sample_paths:
        st.caption(f"Using sample: `{Path(sample_paths['library']).name}`")

with col_ref:
    st.subheader("B. Reference Molecule")
    ref_upload = st.file_uploader(
        "Upload Reference (SDF, MOL2, SMI)",
        type=["sdf", "mol2", "smi", "smiles", "txt"],
        key="ref_file",
    )
    ref_smiles_input = st.text_input(
        "Or paste Reference SMILES",
        value="",
        placeholder="e.g. O=C(O)c1ccccc1O",
    )
    known_ref_score_str = st.text_input(
        "Known Docking Score (kcal/mol, optional)",
        value="",
        placeholder="Leave blank to auto-dock reference",
    )
    if ref_upload is None and not ref_smiles_input and "reference" in sample_paths:
        st.caption(f"Using sample: `{Path(sample_paths['reference']).name}`")

with col_prot:
    st.subheader("C. Target Protein")
    prot_upload = st.file_uploader(
        "Upload Target Protein (PDB)",
        type=["pdb"],
    )
    if prot_upload is None and "protein" in sample_paths:
        st.caption(f"Using sample: `{Path(sample_paths['protein']).name}`")

# --- EXECUTION SECTION ---
st.header("2. Run or Resume Screening")
run_col, resume_col = st.columns([2, 1])

with run_col:
    start_clicked = st.button("🚀 Start Screening & Docking", type="primary", use_container_width=True)

with resume_col:
    db = JobDatabase(DB_PATH)
    jobs_df = db.list_jobs()
    job_options = jobs_df["job_id"].tolist() if not jobs_df.empty else []
    selected_past_job = st.selectbox(
        "Load / Resume Saved Job",
        options=["-- Select a saved job --"] + job_options,
        label_visibility="collapsed",
    )
    if selected_past_job != "-- Select a saved job --":
        if st.button("📂 Load / Resume Selected Job", use_container_width=True):
            meta = db.get_job_metadata(selected_past_job)
            raw_res = db.get_all_results(selected_past_job)
            ranked = build_ranked_results_table(
                raw_res,
                ref_id=meta.get("ref_id") if meta else None,
                ref_score=meta.get("ref_score") if meta else None,
            )
            st.session_state["active_result"] = {
                "job_id": selected_past_job,
                "meta": meta or {},
                "ranked_df": ranked,
                "rejected_df": pd.DataFrame(),
                "progress": db.get_job_progress(selected_past_job),
            }
            st.success(f"Loaded job `{selected_past_job}`.")

if start_clicked:
    with tempfile.TemporaryDirectory() as tmp_upload_dir:
        tmp_dir = Path(tmp_upload_dir)

        lib_path = (
            _save_uploaded_file(lib_upload, tmp_dir)
            if lib_upload is not None
            else (Path(sample_paths["library"]) if "library" in sample_paths else None)
        )
        prot_path = (
            _save_uploaded_file(prot_upload, tmp_dir)
            if prot_upload is not None
            else (Path(sample_paths["protein"]) if "protein" in sample_paths else None)
        )

        if lib_path is None or prot_path is None:
            st.error("Please upload both a Molecular Library and a Target Protein PDB (or click 'Load Sample Dataset').")
        else:
            try:
                if ref_upload is not None:
                    ref_path = _save_uploaded_file(ref_upload, tmp_dir)
                    reference = load_reference_molecule(file_path=ref_path)
                elif ref_smiles_input.strip():
                    reference = load_reference_molecule(smiles_text=ref_smiles_input.strip())
                elif "reference" in sample_paths:
                    reference = load_reference_molecule(file_path=sample_paths["reference"])
                else:
                    reference = None

                ref_score = float(known_ref_score_str.strip()) if known_ref_score_str.strip() else None

                screen_cfg = ScreeningConfig(
                    mode=screening_mode,
                    similarity_threshold=similarity_threshold,
                    top_n_to_dock=int(top_n_to_dock),
                    property_thresholds=PropertyThresholds(
                        mw_max=float(mw_max),
                        logp_max=float(logp_max),
                        hbd_max=int(hbd_max),
                        hba_max=int(hba_max),
                        tpsa_max=float(tpsa_max),
                        rotatable_bonds_max=int(rot_max),
                        max_lipinski_violations=int(max_viol),
                        remove_duplicates=remove_dups,
                    ),
                )
                dock_cfg = DockingConfig(
                    center_x=float(center_x),
                    center_y=float(center_y),
                    center_z=float(center_z),
                    size_x=float(size_x),
                    size_y=float(size_y),
                    size_z=float(size_z),
                    exhaustiveness=int(exhaustiveness),
                    num_modes=int(num_modes),
                    max_workers=int(max_workers),
                    batch_size=int(batch_size),
                    auto_box_from_protein=auto_box,
                )

                progress_bar = st.progress(0, text="Preparing receptor and screening molecular library...")
                status_text = st.empty()

                def _on_progress(prog: dict[str, int]) -> None:
                    total = max(prog.get("total", 1), 1)
                    done = prog.get("success", 0) + prog.get("failed", 0)
                    pct = min(int((done / total) * 100), 100)
                    progress_bar.progress(pct, text=f"Docking in progress: {done}/{total} completed")
                    status_text.caption(
                        f"Success: {prog.get('success', 0)} | Failed: {prog.get('failed', 0)} | Pending: {prog.get('pending', 0)}"
                    )

                result = run_full_screening_pipeline(
                    library_path=lib_path,
                    protein_path=prot_path,
                    reference=reference,
                    ref_score=ref_score,
                    screening_config=screen_cfg,
                    docking_config=dock_cfg,
                    jobs_root=JOBS_ROOT,
                    db_path=DB_PATH,
                    progress_callback=_on_progress,
                )
                progress_bar.progress(100, text="Screening & Docking Complete!")

                st.session_state["active_result"] = {
                    "job_id": result.job_id,
                    "meta": {
                        "job_id": result.job_id,
                        "protein_name": result.protein_info.filename,
                        "ref_id": result.ref_id,
                        "ref_score": result.ref_score,
                        "screening_mode": result.screening_result.summary.mode,
                        "total_uploaded": result.screening_result.summary.total_input,
                        "accepted_count": result.screening_result.summary.accepted_count,
                        "rejected_count": result.screening_result.summary.rejected_count,
                        "selected_count": result.screening_result.summary.selected_for_docking_count,
                        "rejection_breakdown": result.screening_result.summary.rejection_breakdown,
                    },
                    "ranked_df": result.ranked_df,
                    "rejected_df": result.screening_result.rejected_df,
                    "progress": result.progress,
                }
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")

# --- RESULTS & VISUALIZATIONS ---
active = st.session_state.get("active_result")
if active:
    meta = active["meta"]
    ranked_df: pd.DataFrame = active["ranked_df"]
    rejected_df: pd.DataFrame = active["rejected_df"]
    prog = active["progress"]

    st.header("3. Screening & Docking Dashboard")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Uploaded", meta.get("total_uploaded", 0))
    m2.metric("Accepted", meta.get("accepted_count", 0))
    m3.metric("Rejected", meta.get("rejected_count", 0))
    m4.metric("Docked (Success)", prog.get("success", 0))
    m5.metric(
        f"Ref Score ({meta.get('ref_id') or 'N/A'})",
        f"{meta['ref_score']:.2f} kcal/mol" if meta.get("ref_score") is not None else "N/A",
    )

    # Top-N filter
    top_choice = st.selectbox("Display Top Candidates", ["Top 10", "Top 20", "Top 50", "Top 100", "Custom"])
    if top_choice == "Custom":
        display_n = int(st.number_input("Custom Top N", min_value=1, max_value=10000, value=15))
    else:
        display_n = int(top_choice.split()[1])

    st.subheader(f"Final Ranked Candidates (Top {display_n})")
    if not ranked_df.empty:
        st.dataframe(ranked_df.head(display_n), use_container_width=True)
    else:
        st.warning("No candidates were docked.")

    # Charts
    success_df = ranked_df[ranked_df["docking_status"] == "Success"] if not ranked_df.empty else pd.DataFrame()
    if not success_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            fig_bar = px.bar(
                success_df.head(display_n),
                x="mol_id",
                y="docking_score",
                color="similarity",
                hover_data=["name", "mw", "logp", "score_difference"],
                title="Top Candidates — AutoDock Vina Score (kcal/mol)",
                labels={"docking_score": "Vina Score (kcal/mol)", "mol_id": "Molecule ID"},
            )
            if meta.get("ref_score") is not None:
                fig_bar.add_hline(
                    y=float(meta["ref_score"]),
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Reference ({meta['ref_score']} kcal/mol)",
                )
            st.plotly_chart(fig_bar, use_container_width=True)

        with c2:
            fig_scatter = px.scatter(
                success_df,
                x="similarity",
                y="docking_score",
                size="mw",
                hover_name="mol_id",
                hover_data=["name", "logp", "final_rank"],
                title="Vina Score vs. Tanimoto Similarity (Separate Metrics)",
                labels={"similarity": "Tanimoto Similarity", "docking_score": "Vina Score (kcal/mol)"},
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        # 2D & 3D Structure + Pose Viewer
        st.subheader("2D Structure & 3D Docking Pose Inspector")
        chosen_id = st.selectbox("Select Candidate Molecule", success_df["mol_id"].tolist())
        chosen_row = success_df[success_df["mol_id"] == chosen_id].iloc[0]

        v1, v2 = st.columns(2)
        with v1:
            mol_2d = Chem.MolFromSmiles(str(chosen_row["smiles"]))
            if mol_2d is not None:
                img = Draw.MolToImage(mol_2d, size=(380, 280))
                st.image(img, caption=f"{chosen_row['mol_id']} ({chosen_row['name']}) — 2D Structure")
            st.write(
                f"**Rank:** {chosen_row['final_rank']} | "
                f"**Vina Score:** {chosen_row['docking_score']} kcal/mol | "
                f"**Tanimoto:** {chosen_row['similarity']}"
            )
        with v2:
            pose_path = chosen_row.get("pose_path")
            if pose_path and Path(str(pose_path)).exists():
                coords_df = _parse_pdbqt_coords(str(pose_path))
                if not coords_df.empty:
                    fig_3d = go.Figure(
                        data=[
                            go.Scatter3d(
                                x=coords_df["x"],
                                y=coords_df["y"],
                                z=coords_df["z"],
                                mode="markers+text",
                                text=coords_df["atom"],
                                marker=dict(size=6, opacity=0.85),
                            )
                        ]
                    )
                    fig_3d.update_layout(
                        title=f"Docked 3D Pose (Mode 1) — {chosen_id}",
                        height=340,
                        margin=dict(l=0, r=0, b=0, t=35),
                    )
                    st.plotly_chart(fig_3d, use_container_width=True)
            else:
                st.info("Pose file not available for this entry.")

    if not rejected_df.empty:
        with st.expander(f"Rejected Molecules ({len(rejected_df)})"):
            st.dataframe(rejected_df, use_container_width=True)

    # --- DOWNLOAD SECTION ---
    st.header("4. Download Reports & Poses")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "📄 Download CSV",
        data=export_csv_bytes(ranked_df),
        file_name=f"{active['job_id']}_ranked.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "📊 Download Excel",
        data=export_excel_bytes(ranked_df, rejected_df, meta),
        file_name=f"{active['job_id']}_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    d3.download_button(
        "📦 Download Poses (.zip)",
        data=export_poses_zip_bytes(ranked_df),
        file_name=f"{active['job_id']}_poses.zip",
        mime="application/zip",
        use_container_width=True,
    )
    d4.download_button(
        "📝 Download Report (.md)",
        data=generate_markdown_report(meta, ranked_df, rejected_df, top_n=display_n),
        file_name=f"{active['job_id']}_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
