# WAVE 1 Handoff: Schema-Driven Primitives Authority, Compositional Assembler & 3-Gate Critic Loop

**Status:** Complete (Wave 1 only — paused before Wave 2 UI/sink refactors)  
**Standards:** 100% SI metric (`mm`, `m`, `MPa`, `kN`, `kPa`, `kg`, `m^3`, `deg`) · Eurocodes (`EN 1990`–`EN 1998`, `KS EN 1992-1-1:2004/NA:2025`) · Kenya National Building Code 2024 (LN 47) · Kenya Roads Design Manual · `BS 8666:2020` · `IFC4X3_ADD2` (`ISO 16739-1:2024`) · Uniclass 2015 · Zero ACI references.

---

## 1. Local Cache & Index Paths

- **IFC4X3_ADD2 Manifest Cache:** `workspaces/.primitives_index/ifc4x3_manifest.json` (`47` curated spatial, physical, and analytical entities extracted via `ifcopenshell` `IFC4X3_ADD2` + `ifcopenshell.util.pset.PsetQto("IFC4X3")`, with EXPRESS fallback parser against `docs/IFC4X3_ADD2.exp`).
- **Uniclass 2015 Index Cache:** `workspaces/.primitives_index/uniclass_index.json` (`13,249` codes across `EF` v1.16 [`231`], `Ss` v1.44 [`2,724`], `Pr` v1.44 [`8,504`], `SL` v1.37 [`1,160`], `En` v1.35 [`630`] parsed from `docs/uniclass-all-2026-10`, Edition `October 2026`).

---

## 2. Created & Modified Files and Public Signatures

### Modified: `engine/primitives/ifc_schema.py`
- `load_ifc_manifest(*, force: bool = False, cache_path: Path | None = None, exp_path: Path | None = None) -> dict[str, Any]`
- `get_ifc4x3_structural_map(*, force: bool = False, cache_path: Path | None = None, exp_path: Path | None = None) -> dict[str, Any]`
- `validate_ifc_entity(entity_name: str, predefined_type: str | None = None, *, allow_abstract: bool = False) -> tuple[bool, str]` (rejects deprecated/abstract `IfcBuildingElement`, abstract classes such as `IfcFacilityPart`/`IfcElement`, generic `IfcBuiltElement`, and invalid `PredefinedType` enum values).
- `get_analytical_counterpart(physical_entity: str) -> str`
- `get_prompt_ifc_manifest(keywords: list[str] | None = None, max_chars: int = 3500) -> str`

### Modified: `engine/primitives/uniclass_index.py`
- `build_uniclass_index(uniclass_dir: Path | str | None = None, index_path: Path | str | None = None, force: bool = False) -> dict[str, Any]`
- `get_uniclass_code(code: str, uniclass_dir: Path | str | None = None, index_path: Path | str | None = None) -> dict[str, Any] | None`
- `validate_uniclass_code(code: str, uniclass_dir: Path | str | None = None, index_path: Path | str | None = None) -> bool`
- `search_uniclass(query: str, tables: tuple[str, ...] = ("EF", "Ss", "Pr"), top_k: int = 10, uniclass_dir: Path | str | None = None, index_path: Path | str | None = None) -> list[dict[str, Any]]`
- `resolve_codes_for_component(description: str, role: str, material: str | None = None, *, uniclass_dir: Path | str | None = None, index_path: Path | str | None = None) -> dict[str, Any]`

### Modified: `engine/primitives/domain_catalog.py`
- `load_domain_catalog(domain: str | None = None) -> dict[str, dict[str, Any]]` (seed hints only; not a closed domain whitelist)
- `list_domain_components(domain: str) -> list[dict[str, Any]]`
- `resolve_domain_component(description: str, role: str = "", material: str | None = None, ifc_entity: str | None = None) -> dict[str, Any]`
- `get_prompt_catalog_context(brief: str, max_chars: int = 3000) -> str`

### Created: `engine/primitives/section_library.py`
- `SectionProps(BaseModel)`
- `ISO668_CONTAINER_SPECS: dict[str, dict[str, Any]]` (20ft/40ft standard & high-cube container profiles)
- `resolve_material_props(material: str | None) -> dict[str, Any]` (Steel S235–S460, Concrete C15–C40, Timber EN 338 C16/C24/GL24h/GL28h, Aluminium EN AW-6082-T6/6061-T6)
- `compute_orthotropic_panel_properties(sheet_thick_mm: float = 1.6, rib_depth_mm: float = 36.0, rib_pitch_mm: float = 278.0, rib_crest_mm: float = 70.0, material: str = "S355") -> dict[str, float]`
- `resolve_section(spec: str | dict[str, Any], material: str | None = None) -> SectionProps` (tabulated `IPE`, `HEA`, `HEB`, `PFC`, `L`; parametric/tabulated `SHS` down to `25x25x1.5` & `30x30x1.5`, `RHS`, `CHS`, `RECT`, `CIRC`, `TEE`, `BOX`, `ISO668_*`, `TIMBER`, `ALU`)
- `next_larger_section(spec: str | dict[str, Any], axis: str = "bending") -> str`
- `list_section_families_summary() -> str`

### Created: `engine/primitives/port_contracts.py`
- `PortType(str, Enum)`: `BASE_BEARING`, `TOP_SEAT`, `END_AXIAL`, `END_MOMENT`, `EDGE_LINE`, `CORNER_TWIST_LOCK`, `HINGE_PIN`, `ROLLER_TRACK`, `SOIL_CONTACT`, `PANEL_BOUNDARY`
- `EndReleasePreset(str, Enum)`: `rigid`, `pinned`, `axial_only`, `tension_only`, `compression_only`
- `EndRelease(BaseModel)`, `PortSpec(BaseModel)`, `LinkContract(BaseModel)`
- `PORT_COMPATIBILITY_MATRIX: dict[str, dict[str, Any]]`
- `resolve_end_release(spec: str | dict[str, Any] | EndRelease | None) -> EndRelease`
- `validate_link_port_compatibility(link_type: str, port_a: PortType | str | None = None, port_b: PortType | str | None = None, axis: str | None = None) -> tuple[bool, str]`
- `validate_member_release_for_role(role: str, end_release: str | dict[str, Any] | EndRelease | None) -> tuple[bool, str]`
- `get_prompt_port_contracts() -> str`

### Modified: `engine/primitives/fem_core.py` & `engine/primitives/mesher.py`
- `fem_core.section_properties_n_mm`: lowered slender section clamps to `10.0 mm` width/depth and `1.0 mm` wall thickness.
- `mesher.mesh_surface_to_quads`: added arbitrary 3D planar quad ordering (`_order_planar_corners` supporting horizontal slabs, vertical XZ/YZ walls, and sloped roofs) and `openings: list[dict[str, Any]] | None = None` void quad omission (`omitted_opening_quads`).

### Created: `engine/primitives/assembler.py`
- `AssemblyPlan(BaseModel)` and all 11 operator models (`DefineGridOp`, `PlaceNodesOp`, `SpanMemberOp`, `PopulateFrameGridOp`, `RepeatLinearOp`, `GenerateTrussOp`, `SurfacePanelOp`, `ConnectionLinkOp`, `PlaceSupportOp`, `ApplyLoadOp`, `AddAnnotationOp`).
- `assemble_plan_to_graph(plan: AssemblyPlan | dict[str, Any], si_parameters: dict[str, Any] | None = None, fidelity_contract: dict[str, Any] | None = None) -> StructuralGraph`
  - Includes `<= 1.0 mm` coincident node deduplication (preserving `connection_link` coincident pairs and auto-spawned slave nodes), `< 1.0 mm` zero-length member checks, `< 5.0 mm` automatic T-junction member splitting, and IFC4X3/Uniclass validation.

### Created: `engine/primitives/critics.py`
- `critic_gate1_topology_ports(graph: StructuralGraph) -> tuple[bool, list[str]]` (schema/validation errors, dangling refs, zero-length members, IFC/Uniclass checks, port contracts, BFS connected-component check to supports)
- `critic_gate2_fidelity(graph: StructuralGraph, fidelity_contract: dict[str, Any] | None = None) -> tuple[bool, list[str], dict[str, Any]]`
- `critic_gate3_opensees_smoke(graph: StructuralGraph) -> tuple[bool, list[str], dict[str, Any]]` (3D `-ndm 3 -ndf 6` OpenSeesPy model in canonical `N/mm/MPa`, verifying `rc == 0`, `max(|u|) < 5000 mm`, and global vertical equilibrium within `5%`)

### Modified: `engine/primitives/__init__.py` & `engine/structural_graph.py`
- Extended `StructuralGraph` backward-compatibly with `ifc_facility_type`, `links`, `levels`, `openings`, `annotations`, `assembly_plan`, `fidelity_report`, `assembly_repair_log`, `fallback_reason`.
- Added `AssemblySynthesisError(RuntimeError)` with `.stage`, `.llm_error`, `.critic_errors`, `.repair_log`, `.last_plan`, `.fallback_used` (`False`), `.to_dict()`.
- Rewrote `GRAPH_SYSTEM_PROMPT` around the 11-operator `AssemblyPlan` contract without single-bay bias.
- Rewired `synthesize_structural_graph(..., fidelity_contract=None, max_assembly_repairs=3, allow_fallback=False)` with the 3-Gate Critic + Bounded Repair Loop; marked legacy `_build_*_graph` helpers `# LEGACY_COMPAT_ONLY`.
- Preserved SSE streaming invariants in `engine/llm_provider.py` untouched (`stream=True`, `read=None`, `connect=30.0`, `DEFAULT_MAX_TOKENS=16384`).

### Modified: `tests/test_structural_primitives.py`
- Preserved all 10 existing recipe gate tests (`test_gate_1` through `test_gate_7`).
- Added 6 Wave 1 tests (`test_wave1_ifc4x3_manifest_and_validation`, `test_wave1_uniclass_index_and_dynamic_catalog`, `test_wave1_section_library_and_orthotropic_panels`, `test_wave1_port_contracts_compatibility`, `test_wave1_assembler_all_11_operators_and_tjunction_split`, `test_wave1_critic_gates_and_bounded_repair_loop`).

---

## 3. Verification Output

Command run:
```
C:\Users\ADMIN\MySoftware\Midusa\.venv\Scripts\python.exe -m pytest tests/test_structural_primitives.py -v
```

Exact observed result:
```
16 passed in 67.40s (0:01:07)
```

Test collection check across the repository:
```
C:\Users\ADMIN\MySoftware\Midusa\.venv\Scripts\python.exe -m pytest --collect-only -q
84 tests collected in 33.30s
```

---

## 4. Note for Wave 2
Existing legacy integration tests (`test_primitives_and_domains.py`, `test_structural_graph_and_cad.py`, `test_calc_engine.py`, `test_ui_app.py`) and `ui/app.py` were intentionally left untouched in Wave 1 per the Wave 1 boundary ("Pause after Wave 1 completes—do NOT start Wave 2 UI/sink refactors yet"). Those callers invoke `synthesize_structural_graph(...)` without an API key; in Wave 2, `ui/app.py` and those tests should be updated to handle `AssemblySynthesisError` cleanly (HTTP 422/503 structured diagnostics in live mode without falling back to `water_tank_tower`, and explicit mock LLM or `allow_fallback=True` only where legacy fixtures intentionally test deterministic fallback).
