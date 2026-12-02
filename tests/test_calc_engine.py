"""Tests for Phase 3: Eurocode Calculation Engine, OpenSeesPy Analysis Foundation, and LLM Timeouts."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.calc_engine import run_eurocode_calculations
from engine.llm_provider import LLMConfig, call_llm_json, test_llm_connection as check_llm_connection


def test_llm_timeout_defaults_are_increased() -> None:
    assert LLMConfig().timeout_s >= 120.0
    sig_call = inspect.signature(call_llm_json)
    assert sig_call.parameters["timeout_s"].default >= 120.0
    sig_test = inspect.signature(check_llm_connection)
    assert sig_test.parameters["timeout_s"].default >= 20.0


def test_calc_engine_water_tank_tower_composite_breakdown_and_steps() -> None:
    basis = {
        "project_summary": "Elevated 3.0 m3 water tank tower in Isinya",
        "si_parameters": [
            {"key": "tank_volume_m3", "value": 3.0, "unit": "m³"},
            {"key": "tower_height_mm", "value": 6000, "unit": "mm"},
            {"key": "q_allow_kpa", "value": 150, "unit": "kPa"},
            {"key": "vb0_m_s", "value": 24, "unit": "m/s"},
            {"key": "fc_mpa", "value": 25, "unit": "MPa"},
            {"key": "tower_frame_material", "value": "Braced Structural Steel (S275)", "unit": "enum"},
        ],
    }
    res = run_eurocode_calculations(design_basis=basis, brief="water tank tower in Isinya")
    assert res["typology"] == "water_tank_tower"
    assert res["status"] in {"PASS", "FAIL"}
    assert len(res["subsystems"]) == 3
    assert len(res["steps"]) == 6

    for step in res["steps"]:
        for field in ("id", "subsystem", "title", "equation", "inputs_si", "partial_factors", "result_si", "limit_si", "utilization", "clause", "status"):
            assert field in step
        assert step["status"] in {"PASS", "FAIL"}

    assert res["actions_si"]["Q_k_kn"] == 29.43
    assert res["analysis"]["backend"] in {"openseespy", "analytical_eurocode_fallback"}
    assert "top_lateral_mm" in res["analysis"]["nodal_displacements_mm"]
    assert not re.search(r"\bACI\b", json.dumps(res), re.IGNORECASE)


def test_calc_engine_uses_openseespy_when_available() -> None:
    class _FakeOps:
        def wipe(self) -> None:
            pass

        def model(self, *args) -> None:
            pass

        def node(self, *args) -> None:
            pass

        def fix(self, *args) -> None:
            pass

        def geomTransf(self, *args) -> None:
            pass

        def element(self, *args) -> None:
            pass

        def timeSeries(self, *args) -> None:
            pass

        def pattern(self, *args) -> None:
            pass

        def load(self, *args) -> None:
            pass

        def system(self, *args) -> None:
            pass

        def numberer(self, *args) -> None:
            pass

        def constraints(self, *args) -> None:
            pass

        def integrator(self, *args) -> None:
            pass

        def algorithm(self, *args) -> None:
            pass

        def analysis(self, *args) -> None:
            pass

        def analyze(self, n: int) -> int:
            return 0

        def nodeDisp(self, node_id: int, dof: int) -> float:
            return 0.0085 if dof == 1 else -0.0012

        def reactions(self) -> None:
            pass

        def nodeReaction(self, node_id: int, dof: int) -> float:
            return {1: -12.4, 2: 95.0, 3: -74.4}[dof]

    res = run_eurocode_calculations(
        si_parameters={"tank_volume_m3": 3.0, "tower_height_mm": 6000, "q_allow_kpa": 150},
        brief="elevated water tank tower",
        ops_module=_FakeOps(),
    )
    assert res["analysis"]["backend"] == "openseespy"
    assert res["analysis"]["openseespy_installed"] is True
    assert res["analysis"]["nodal_displacements_mm"]["top_lateral_mm"] == 8.5
    assert res["analysis"]["base_reactions_si"]["axial_Ry_kn"] == 95.0
