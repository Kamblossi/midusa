# WAVE 2 Handoff: Dynamic RAG Inquiry, Locked Fidelity Contract & Role-Driven Solver/CAD/IFC/PDF Sinks

**Status:** Complete (Wave 2 only — paused before Wave 3 UI/pipeline integration)  
**Standards:** 100% SI metric (`mm`, `m`, `MPa`, `kN`, `kPa`, `kg`, `m^3`, `deg`) · Eurocodes (`EN 1990`–`EN 1998`, `KS EN 1992-1-1:2004/NA:2025`) · Kenya National Building Code 2024 (LN 47) · Kenya Roads Design Manual · `BS 8666:2020` · `IFC4X3_ADD2` (`ISO 16739-1:2024`) · Uniclass 2015 · Zero ACI references.

---

## 1. Modified & Created Files and Public Signatures

### Modified: `engine/eurocode_rag.py`
- `query_eurocodes(query: str, top_k: int = 5, corpus_dir: Path | str | None = None, index_dir: Path | str | None = None, auto_index: bool = True, boost_profile: dict[str, Any] | None = None) -> list[dict[str, Any]]`
  - Added `_BM25_CACHE`, strengthened `_is_boilerplate_or_low_value` (filtering EU CPD Article 12 / TOC dot-leaders / short noise and down-ranking foreword/normative-reference/caption-only pages), and applied domain boost/penalty scoring.
- `retrieve_multi_facet(brief: str, facets: list[str] | tuple[str, ...] = ("system", "material", "actions", "foundation", "exposure_fire"), *, top_k_per_facet: int = 2, top_k_total: int = 8, corpus_dir: Path | str | None = None, index_dir: Path | str | None = None, auto_index: bool = True) -> list[dict[str, Any]]`
  - Derives boosts/penalties dynamically from brief + `uniclass_index` (`EN 1991-4` / `EN 1992-3` / `EN 1998-4` boosted only for liquid-retaining/tanks/silos and penalized otherwise; `EN 1998-6` / `EN 1993-3` isolated to towers/masts; `EN 1991-2` / `EN 1992-2` / `EN 1993-2` boosted for bridges/culverts; `EN 1991-1-4` boosted for canopies/gates/light steel).

### Modified: `engine/engineering_agent.py`
- `FidelityContract(BaseModel)`: stores `expected_levels_min`, `min_levels`, `expected_storeys`, `min_storeys`, `expected_height_range_mm`, `z_bounds_mm`, `expected_plan_x_range_mm`, `x_bounds_mm`, `expected_plan_y_range_mm`, `y_bounds_mm`, `required_materials`, `required_foundation_type`, `required_foundation_types`, `required_roles`, `required_link_types`, `required_ifc_facility`, `must_honor_answers`.
- `canonicalize_param_key(key: str) -> str`: deduplicates aliases (`q_allow -> q_allow_kpa`, `fck -> fc_mpa`, `fy -> fy_mpa`, `vb0 -> vb0_m_s`, etc.) while preserving mixed-case canonical keys (`P_live_kn`).
- `build_fidelity_contract(brief: str, answered_questions: list[dict[str, Any]] | None = None, si_parameters: list[dict[str, Any]] | None = None, ifc_facility_type: str | None = None) -> FidelityContract`
- `run_eurocode_inquiry(brief: str, answers: dict[str, Any] | None = None, *, existing_questions: list[dict[str, Any]] | None = None, refresh_questions: bool = False, provider: str | None = None, model: str | None = None, api_key: str | None = None, base_url: str | None = None, top_k: int = 6, corpus_dir: Path | str | None = None, index_dir: Path | str | None = None, http_post: Callable[[str, dict[str, str], dict[str, Any], float], Any] | None = None) -> dict[str, Any]`
  - Separates `input_type` from `unit` (no `"4+ storeys mm"` leakage), locks questions across `refresh_questions=False`, includes `uniclass_matches` and `ifc_facility_type` in `design_basis`, and emits serialized `fidelity_contract`.

### Modified: `engine/structural_graph.py` & `engine/primitives/critics.py`
- `synthesize_structural_graph(...)`: forwards `design_basis["fidelity_contract"]` automatically into Gate 2 when `fidelity_contract=None`.
- `critic_gate1_topology_ports(graph: StructuralGraph) -> tuple[bool, list[str]]`
- `critic_gate2_fidelity(graph: StructuralGraph, fidelity_contract: dict[str, Any] | None = None) -> tuple[bool, list[str], dict[str, Any]]`: guards optional `None` fields and parses numeric tokens cleanly from string answers (e.g., `"6 storeys"`).
- `critic_gate3_opensees_smoke(graph: StructuralGraph) -> tuple[bool, list[str], dict[str, Any]]`

### Modified: `engine/calc_engine.py`
- `generate_en1990_combinations() -> dict[str, dict[str, float]]`
- `run_graph_analysis_and_checks(graph: StructuralGraph | dict[str, Any], design_basis: dict[str, Any] | None = None, auto_repair: bool = True) -> dict[str, Any]`
  - Canonical `N`, `mm`, `MPa`, `N*mm` OpenSeesPy 3D solver including `truss`, `elasticBeamColumn`, `zeroLength` links (with BFS support-distance orientation separating compression vs tension/uplift), and `ShellMITC4` surface analyses with `openings` and vertical walls.
  - Role/material-dispatched Eurocode checks across Concrete (`KS EN 1992-1-1:2004/NA:2025`, `EN 1992-3` crack-width note), Steel (`EN 1993-1-1` buckling + `EN 1993-1-8` + `EN 1993-1-2` fire note), Timber (`EN 1995-1-1`), Aluminium (`EN 1999-1-1`), `zeroLength` connection links (`twist_lock`, `elastomeric_bearing`, `roller_guide`, `pinned_hinge`, `pot_bearing`, `bolted_shear_tab`, anchors), and foundations (`pad_footing`, `strip_footing`, `raft_foundation` / `winkler_bed`, `pile_group`, `ballast_block`, `anchor_peg` EQU checks).
  - Auto-repair steps via `section_library.next_larger_section(...)`, panel thickness, link capacity, pile count/length, ballast dimensions, and pad footing dimensions without mutating user material class or foundation type.

### Modified: `engine/graph_cad.py`
- `generate_cad_from_graph(graph: StructuralGraph | dict[str, Any], calc_report: dict[str, Any], output_dir: Path | str) -> dict[str, Any]`
  - Removed domain-specific `bridge` / `footpath` branches. Renders generic Plan (XY), Front Elevation (XZ), Side Elevation (YZ), Section A-A, `graph.levels` datums, `graph.openings` voids with diagonal X markers, `graph.links` symbols, support details (`pile_group`, `ballast_block`, pads), all `graph.annotations`, plus `BS 8666:2020` Bar Bending Schedule (`bbs_summary`) and Steel/Timber/Panel Cut & Mass Schedule (`material_schedule`) into `.dxf`, `_2d.png`, and `scene_3d.json`.

### Modified: `engine/ifc_exporter.py`
- `export_graph_to_ifc4x3(graph: StructuralGraph | dict[str, Any], design_basis: dict[str, Any] | None = None, calc_report: dict[str, Any] | None = None, output_path: str | Path = "model.ifc") -> dict[str, Any]`
  - Validates concrete facility (`IfcBuilding` / `IfcBridge` / `IfcRoad` / `IfcFacility`), spatial sub-containers (`IfcBuildingStorey` / `IfcBridgePart` / `IfcRoadPart` / `IfcFacilityPartCommon` — zero abstract `IfcFacilityPart` or `IfcBuildingElement`), concrete physical entities + `PredefinedType`, `IfcOpeningElement` + `IfcRelVoidsElement` cutouts, `IfcBearing` / `IfcMechanicalFastener` links, verified Uniclass `EF`/`Ss`/`Pr` classifications, `IfcStructuralAnalysisModel` (`MEMBRANE_ELEMENT` / `SHELL`, `IfcStructuralCurveMember`, `IfcStructuralPointConnection`), and post-export `ifcopenshell.open(...)` validation summary.

### Modified: `engine/pdf_report.py`
- `generate_calculation_pdf(design_basis: dict[str, Any] | None, graph: dict[str, Any] | None, calc_report: dict[str, Any], output_path: Path | str, *, mode: str = "deterministic_fallback") -> Path`
  - Registers Unicode TTF fonts (`arial.ttf` / `DejaVuSans.ttf` with clean fallback), sanitizes stray `$` / LaTeX / ACI tokens, wraps every table header and cell in `Paragraph(...)` within non-clipping `178 mm` A4 column widths (`repeatRows=1`), drops any `IfcBuildingElement` fallback, and renders all 8 sections (Executive Header, Deduplicated SI Design Basis, Applied Question Responses without unit leakage, Fidelity Contract Verification, 3-Tier/IFC4X3/Uniclass Provenance, EN 1990 Envelope, Auditable Eurocode Checks & Repair Log, BS 8666:2020 BBS + Mass Schedule + Annotations).

---

## 2. Unseen-Domain E2E Verification Summary (`tests/test_unseen_domains_e2e.py`)

Mocks ONLY raw LLM JSON responses via `http_post` and runs the real `run_eurocode_inquiry -> FidelityContract -> synthesize_structural_graph -> run_graph_analysis_and_checks -> generate_cad_from_graph -> export_graph_to_ifc4x3 -> generate_calculation_pdf` pipeline across 5 structures:

1. **6-Storey RC Apartment Building** (`test_unseen_structure_1_six_storey_rc_apartment`): 3x2 bays (`15000 x 9000 mm`), 7 levels (`z=0..18000 mm`), `C30/37`, stairwell slab cutouts (`openings >= 6`), shear core walls, `pile_group` supports, verified PASS across OpenSeesPy, DXF, `IFC4X3` (`IfcOpeningElement`/`IfcRelVoidsElement`), and multi-page PDF.
2. **4000 x 2100 mm Sliding Steel Gate** (`test_unseen_structure_2_sliding_steel_gate`): RHS perimeter leaf, brace, `repeat_linear` SHS pickets (`>= 30` pickets @ 120 mm), `roller_guide` + `pinned_hinge` links (`>= 4` links), pad plinths, wind porosity annotation, verified PASS end-to-end.
3. **Stacked 20 ft ISO 668 Container House** (`test_unseen_structure_3_stacked_iso_container_house`): `6058 x 2438 x 5182 mm` 2-storey Corten `S355` frame, `orthotropic_shell` corrugated wall & roof panels with door/window cutouts, 4 corner `twist_lock` `zeroLength` links, concrete pedestals, verified PASS end-to-end.
4. **3000 x 3000 mm Pop-Up Gazebo Canopy** (`test_unseen_structure_4_popup_gazebo_canopy`): eave `2100 mm`, apex `3200 mm`, `scissor_x` eaves trusses, 4 diagonal hip rafters + peak strut, 3 fabric sidewalls + open front, wind uplift + `ballast_block` EQU check, verified PASS end-to-end (`IfcStructuralSurfaceMember` `MEMBRANE_ELEMENT`).
5. **Nyaburu, Rongo 4.0 m Stream Road Bridge** (`test_unseen_structure_5_nyaburu_stream_bridge_and_rag_cleanliness`): live `docs/Eurocodes` `retrieve_multi_facet` verified free of `EN 1991-4` / `EN 1998-4` tank/silo contamination; abutment stems + `1500 mm` scour footings, 4 `elastomeric_bearing` links (`IfcBearing`), `ShellMITC4` deck + `IfcKerb` + 3 `IfcBridgePart` containers, scour/flood annotations, verified PASS end-to-end.

---

## 3. Exact Pytest Verification Output

Command:
```powershell
C:\Users\ADMIN\MySoftware\Midusa\.venv\Scripts\python.exe -m pytest tests/test_unseen_domains_e2e.py tests/test_eurocode_rag_and_agent.py tests/test_calc_engine.py tests/test_structural_primitives.py -v
```

Result: **`31 passed in 304.80s (0:05:04)`** (0 failed, 0 skipped):
- `tests/test_unseen_domains_e2e.py`: `5 passed`
- `tests/test_eurocode_rag_and_agent.py`: `5 passed`
- `tests/test_calc_engine.py`: `5 passed`
- `tests/test_structural_primitives.py`: `16 passed`
