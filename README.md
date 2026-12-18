# Midusa — Autonomous SI Metric CAD Agent

Midusa is an open-source, self-hostable AI CAD drafting and structural detailing engine built on:
- **NVIDIA `usd-brep` (SMLib)** for 3D NURBS/B-Rep solid modeling and OpenUSD export
- **FreeCAD `PlaneGCS`** for 2D parametric constraint solving (`DOF == 0`)
- **`ezdxf`** for layered 2D SI metric engineering drawings (Plan, Section/Elevation, Bar Bending Schedule)
- **FastMCP** (`server.py`) and **FastAPI + Three.js** (`ui/app.py`) for agentic and interactive CAD workflows

All units, dimensions, stresses, forces, and quantities are strictly **SI metric** (`mm`, `m`, `MPa`, `kN`, `kPa`, `kg`, `m³`, `deg`).

## Local Browser CAD Workbench (Buerligons-Style UI)

Launch the self-contained local workbench (zero frontend build step):

```powershell
.\.venv\Scripts\python.exe ui/app.py
```

Then open `http://127.0.0.1:8765` in your browser (override bind address with `--host` and `--port`).

### Workbench Features
- **Left Pane:** Brief & optional sketch upload -> **Ask Midusa** (`POST /api/agent/inquire` grounded in Eurocode RAG + Uniclass 2015) with locked follow-up questions and `FidelityContract` generation, feeding **Generate Design, Calculations & CAD** (`POST /api/design/synthesize-and-run`, `allow_fallback=False`).
- **Center Pane:** Split/tabbed **Three.js 3D Viewport** (Z-up `mm`, OrbitControls, Ortho/Persp toggle, `Iso`/`Top`/`Front`/`Section` presets, concrete opacity slider, layer toggles, raycast click-to-select prim inspector) and **2D Engineering Sheet** viewer (`ezdxf` Plan, Front Elevation, Side Elevation, Section A-A, schedules) with zoom/pan and `.dxf`, `.ifc` (`IFC4X3_ADD2`), `.dwg`, `.usd`, and PDF downloads.
- **Right Pane:** Provenance & Fidelity Contract verification, 3-Tier / `IFC4X3_ADD2` / Uniclass 2015 table, Assembly Repair Log, auditable step-by-step Eurocode checks (OpenSeesPy 3D), quantity takeoff, and `BS 8666:2020` Bar Bending Schedule.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
