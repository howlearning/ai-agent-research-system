"""
Experiment management API routes.

Provides endpoints for creating, listing, and managing experiments.
"""

import uuid
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory experiment storage
_experiments: Dict[str, Dict[str, Any]] = {}


@router.get("/", summary="List all experiments")
async def list_experiments(status: Optional[str] = None):
    """List all experiments, optionally filtered by status."""
    if status:
        filtered = [e for e in _experiments.values() if e["status"] == status]
    else:
        filtered = list(_experiments.values())
    return {"experiments": filtered, "total": len(filtered)}


@router.post("/", summary="Create a new experiment")
async def create_experiment(experiment: Dict[str, Any]):
    """Create a new experiment configuration."""
    name = experiment.get("name")
    if not name:
        raise HTTPException(status_code=400, detail="Experiment 'name' is required")

    exp_id = f"exp_{uuid.uuid4().hex[:8]}"
    entry = {
        "experiment_id": exp_id,
        "name": name,
        "type": experiment.get("type", "prototnet"),
        "description": experiment.get("description", ""),
        "config": experiment.get("config", {}),
        "status": "created",
        "created_at": __import__("datetime").datetime.now().isoformat(),
    }
    _experiments[exp_id] = entry
    logger.info(f"Created experiment {exp_id}: {name}")

    return {"message": "Experiment created", "experiment_id": exp_id, "status": entry["status"]}


@router.get("/{experiment_id}", summary="Get experiment details")
async def get_experiment(experiment_id: str):
    """Retrieve the configuration and status of a specific experiment."""
    exp = _experiments.get(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")
    return exp


@router.post("/{experiment_id}/start", summary="Start an experiment")
async def start_experiment(experiment_id: str):
    """Start a created experiment."""
    exp = _experiments.get(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")
    if exp["status"] != "created":
        raise HTTPException(status_code=400, detail=f"Experiment {experiment_id} is {exp['status']}, not 'created'")

    exp["status"] = "running"
    exp["started_at"] = __import__("datetime").datetime.now().isoformat()
    logger.info(f"Started experiment {experiment_id}")

    return {"experiment_id": experiment_id, "status": "running"}


@router.post("/{experiment_id}/stop", summary="Stop a running experiment")
async def stop_experiment(experiment_id: str):
    """Stop a running experiment."""
    exp = _experiments.get(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")
    if exp["status"] != "running":
        raise HTTPException(status_code=400, detail=f"Experiment {experiment_id} is not running")

    exp["status"] = "stopped"
    exp["stopped_at"] = __import__("datetime").datetime.now().isoformat()
    logger.info(f"Stopped experiment {experiment_id}")

    return {"experiment_id": experiment_id, "status": "stopped"}


@router.delete("/{experiment_id}", summary="Delete an experiment")
async def delete_experiment(experiment_id: str):
    """Delete an experiment."""
    if experiment_id not in _experiments:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    del _experiments[experiment_id]
    logger.info(f"Deleted experiment {experiment_id}")

    return {"message": f"Experiment {experiment_id} deleted"}
