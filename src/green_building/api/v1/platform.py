"""Pipeline tabs (/api/v1/platform/*): one read-only summary per MLOps checkpoint, built from committed reports.
Owner: platform-pipeline session."""
from fastapi import APIRouter

router = APIRouter(prefix="/api/v1/platform", tags=["platform"])
