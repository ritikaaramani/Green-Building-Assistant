"""Model cards (docs/model_cards/): every card exists, has the required sections in order, names only gate ids that
exist in configs/quality_gates.yaml, and names every gate and known exception of its model."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "model_cards"
SECTIONS = ["Purpose", "Data & split", "Method", "Baseline", "Results vs baseline", "Quality gates that protect it",
            "Intended use / not intended for", "Known limitations", "Owner & version"]
# card file -> (`model`, per_meter) of its gates in configs/quality_gates.yaml (None: no gates of its own).
# per_meter False = the Phase 1 gates (no `meter` field); True = the per-meter gates (scripts/meter_gates.py).
CARD_MODEL = {"M1_efficiency.md": ("M1", False), "M2_prediction.md": ("M2", False), "M3_anomaly.md": ("M3", False),
              "M4_performance.md": ("M4", False), "recommendations.md": None, "M1_legacy_cbecs.md": ("Legacy M1 (CBECS)", False),
              "M2_prediction_meters.md": ("M2", True), "M3_anomaly_meters.md": ("M3", True)}
GATE_CFG = yaml.safe_load((ROOT / "configs" / "quality_gates.yaml").read_text(encoding="utf-8"))
GATE_IDS = {g["id"]: (g["model"], "meter" in g) for g in GATE_CFG["gates"]}
EXC_IDS = {g["id"]: (g["model"], "meter" in g) for g in GATE_CFG["known_exceptions"]}
ID_LIKE = re.compile(r"`((?:m[1-4]|legacy_m1)_[a-z0-9_]+)`")


def _sections(text: str) -> dict[str, str]:
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts), 2)}


@pytest.mark.parametrize("card", list(CARD_MODEL))
def test_card_has_required_sections(card):
    p = CARDS / card
    assert p.exists(), f"missing model card {p}"
    headings = re.findall(r"^## (.+)$", p.read_text(encoding="utf-8"), flags=re.M)
    assert [h.strip() for h in headings] == SECTIONS, f"{card}: sections {headings} != {SECTIONS}"
    for name, body in _sections(p.read_text(encoding="utf-8")).items():
        assert body.strip(), f"{card}: section '{name}' is empty"


@pytest.mark.parametrize("card", list(CARD_MODEL))
def test_card_gate_ids_exist_and_are_complete(card):
    text = (CARDS / card).read_text(encoding="utf-8")
    named = set(ID_LIKE.findall(text))
    unknown = named - set(GATE_IDS) - set(EXC_IDS)
    assert not unknown, f"{card} names gate ids that are not in configs/quality_gates.yaml: {sorted(unknown)}"
    model = CARD_MODEL[card]
    gates_section = _sections(text)["Quality gates that protect it"]
    in_section = set(ID_LIKE.findall(gates_section))
    expected = {i for i, m in {**GATE_IDS, **EXC_IDS}.items() if m == model}
    assert expected <= in_section, f"{card}: gates/exceptions of {model} not listed: {sorted(expected - in_section)}"


def test_every_gate_is_on_some_card():
    named = set().union(*(set(ID_LIKE.findall((CARDS / c).read_text(encoding="utf-8"))) for c in CARD_MODEL))
    assert set(GATE_IDS) | set(EXC_IDS) <= named


def test_index_links_every_card_and_readme_links_index():
    index = (CARDS / "README.md").read_text(encoding="utf-8")
    for card in CARD_MODEL:
        assert f"]({card})" in index, f"docs/model_cards/README.md does not link {card}"
    assert "docs/model_cards/README.md" in (ROOT / "README.md").read_text(encoding="utf-8")
