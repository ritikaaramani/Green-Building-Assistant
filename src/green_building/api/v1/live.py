"""Live model tabs (/api/v1/live/*): replay 2017 data hour by hour as if live, with simulated drift, detection, verdict
and quick retrain. Owner: platform-live session. Stateless: the browser holds the clock and the drift settings."""
from fastapi import APIRouter

router = APIRouter(prefix="/api/v1/live", tags=["live"])
