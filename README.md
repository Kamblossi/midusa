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
- **Left Pane:** Rough-sketch / natural-language metric brief parser (`POST /api/parse-ir`) with interactive missing-parameter confirmation gate, recipe/preset loader (`v1` baseline / `v2` repaired), and live SI metric parameter editor.
- **Center Pane:** Split/tabbed **Three.js 3D Viewport** (Z-up `mm`, OrbitControls, Ortho/Persp toggle, `Iso`/`Top`/`Front`/`Section` presets, concrete opacity slider, layer toggles, raycast click-to-select prim inspector) and **2D Engineering Sheet** viewer with zoom/pan and one-click `.dxf`, `.usd`, `.dwg`, and `repair_provenance.json` downloads.
- **Right Pane:** Checkpoint & self-repair timeline with one-click rollback (`v1`, `v2`, ...), 31-rule ACI/BS/EC2 metric compliance inspector, quantity takeoff, and BS 8666 / ACI 315 Bar Bending Schedule.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
