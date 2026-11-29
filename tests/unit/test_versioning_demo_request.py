"""scripts/versioning_demo_request.py: the demo's prediction request, built from the committed parity fixture."""
import json

from scripts import versioning_demo_request as R


def test_demo_request_body(tmp_path):
    out = tmp_path / "body.json"
    assert R.main([str(out)]) == 0
    b = json.loads(out.read_text())
    assert (b["building_id"], b["horizon_hours"], b["target_timestamp"]) == ("Bear_assembly_Angel", 1, "2017-07-01T13:00:00")
    assert len(b["readings"]) == 401 and len(b["weather"]) == 48
    assert b["readings"][-1]["timestamp"] == "2017-07-01T12:00:00"                 # issued 1 h before the target
