"""
Agent management API routes.

Provides endpoints for submitting tasks to agents and querying agent status.
"""

import uuid
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query

from ...core.utils.models import TaskStatus

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory task storage (replace with persistent storage in production)
_tasks: Dict[str, Dict[str, Any]] = {}


@router.post("/tasks", summary="Create a new task for an agent")
async def create_task(task: Dict[str, Any]):
    """
    Submit a new task to be processed by an agent.

    The task must specify:
    - `type`: Agent type (code_generation, experiment_orchestration, log_analysis, research_assistant)
    - `description`: Task description
    - `requirements`: List of requirements (optional)
    """
    task_type = task.get("type")
    if not task_type:
        raise HTTPException(status_code=400, detail="Task 'type' is required")

    valid_types = {"code_generation", "experiment_orchestration", "log_analysis", "research_assistant"}
    if task_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid agent type: {task_type}. Valid types: {valid_types}",
        )

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    task_entry = {
        "task_id": task_id,
        "type": task_type,
        "description": task.get("description", ""),
        "requirements": task.get("requirements", []),
        "priority": task.get("priority", 1),
        "status": TaskStatus.PENDING.value,
        "created_at": __import__("datetime").datetime.now().isoformat(),
    }
    _tasks[task_id] = task_entry
    logger.info(f"Created task {task_id} of type {task_type}")

    return {"message": "Task created successfully", "task_id": task_id, "status": task_entry["status"]}


@router.get("/tasks", summary="List all tasks")
async def list_tasks(
    status: Optional[str] = Query(None, description="Filter by task status"),
    type: Optional[str] = Query(None, alias="type", description="Filter by agent type"),
):
    """List all tasks, optionally filtered by status or agent type."""
    filtered = list(_tasks.values())
    if status:
        filtered = [t for t in filtered if t["status"] == status]
    if type:
        filtered = [t for t in filtered if t["type"] == type]
    return {"tasks": filtered, "total": len(filtered)}


@router.get("/tasks/{task_id}", summary="Get task status and details")
async def get_task(task_id: str):
    """Retrieve the status and details of a specific task."""
    task = _tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return task


@router.delete("/tasks/{task_id}", summary="Cancel a task")
async def cancel_task(task_id: str):
    """Cancel a pending or running task."""
    task = _tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    if task["status"] in (TaskStatus.COMPLETED.value, TaskStatus.FAILED.value):
        raise HTTPException(status_code=400, detail=f"Task {task_id} has already finished")

    task["status"] = TaskStatus.CANCELLED.value
    logger.info(f"Cancelled task {task_id}")
    return {"message": "Task cancelled", "task_id": task_id}


@router.get("/stats", summary="Get agent statistics")
async def get_agent_stats():
    """Get aggregate statistics for all agents."""
    total = len(_tasks)
    completed = sum(1 for t in _tasks.values() if t["status"] == TaskStatus.COMPLETED.value)
    failed = sum(1 for t in _tasks.values() if t["status"] == TaskStatus.FAILED.value)
    pending = sum(1 for t in _tasks.values() if t["status"] == TaskStatus.PENDING.value)
    running = sum(1 for t in _tasks.values() if t["status"] == TaskStatus.RUNNING.value)

    return {
        "total_tasks": total,
        "completed": completed,
        "failed": failed,
        "pending": pending,
        "running": running,
        "success_rate": f"{(completed / total * 100) if total > 0 else 0:.1f}%",
        "active_agents": list(valid_types := {"code_generation", "experiment_orchestration", "log_analysis", "research_assistant"}),
    }
