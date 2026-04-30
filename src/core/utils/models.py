"""
Core data models for the AI Agent Research System.

This module defines the fundamental data structures used throughout the system,
including messages, agent states, and task statuses.
"""

import json
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union, Set
from uuid import uuid4


class MessageType(Enum):
    """Enumeration of message types in the system."""

    TASK = "task"
    RESULT = "result"
    ERROR = "error"
    HEARTBEAT = "heartbeat"
    CONTROL = "control"
    DATA = "data"
    STATUS = "status"


class TaskStatus(Enum):
    """Enumeration of task execution statuses."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


class Message:
    """
    Base message class for inter-agent communication.

    All messages in the system inherit from this class and provide
    a standardized format for communication.
    """

    def __init__(
        self,
        message_type: MessageType,
        sender_id: str,
        receiver_id: Optional[str] = None,
        content: Optional[Dict[str, Any]] = None,
        message_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize a message.

        Args:
            message_type: Type of the message
            sender_id: ID of the sender agent
            receiver_id: ID of the receiver agent (optional for broadcast)
            content: Message content data
            message_id: Unique message ID (auto-generated if not provided)
            timestamp: Message timestamp (current time if not provided)
            metadata: Additional metadata
        """
        # Validate parameters
        if not isinstance(message_type, MessageType):
            raise TypeError(f"message_type must be MessageType, got {type(message_type)}")
        if not isinstance(sender_id, str) or not sender_id.strip():
            raise ValueError("sender_id must be a non-empty string")
        if receiver_id is not None and not isinstance(receiver_id, str):
            raise TypeError("receiver_id must be a string or None")
        if content is not None and not isinstance(content, dict):
            raise TypeError("content must be a dictionary or None")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary or None")

        self.message_id = message_id or str(uuid4())
        self.message_type = message_type
        self.sender_id = sender_id
        self.receiver_id = receiver_id
        self.content = content or {}
        self.timestamp = timestamp or datetime.now()
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert the message to a dictionary."""
        return {
            "message_id": self.message_id,
            "message_type": self.message_type.value,
            "sender_id": self.sender_id,
            "receiver_id": self.receiver_id,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }

    def to_json(self) -> str:
        """Convert the message to JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Create a message from a dictionary."""
        return cls(
            message_type=MessageType(data["message_type"]),
            sender_id=data["sender_id"],
            receiver_id=data.get("receiver_id"),
            content=data.get("content", {}),
            message_id=data.get("message_id"),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {})
        )

    @classmethod
    def from_json(cls, json_str: str) -> "Message":
        """Create a message from a JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def __str__(self) -> str:
        """String representation of the message."""
        return f"Message(id={self.message_id[:8]}, type={self.message_type.value}, from={self.sender_id}, to={self.receiver_id})"


class AgentMessage(Message):
    """
    Specialized message class for agent-to-agent communication.

    This extends the base Message class with agent-specific fields.
    """

    def __init__(
        self,
        message_type: MessageType,
        sender_id: str,
        receiver_id: Optional[str] = None,
        content: Optional[Dict[str, Any]] = None,
        message_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
        agent_type: Optional[str] = None,
        capability: Optional[str] = None,
        priority: int = 0
    ):
        """
        Initialize an agent message.

        Args:
            message_type: Type of the message
            sender_id: ID of the sender agent
            receiver_id: ID of the receiver agent
            content: Message content data
            message_id: Unique message ID
            timestamp: Message timestamp
            metadata: Additional metadata
            agent_type: Type of the agent
            capability: Capability being used/requested
            priority: Message priority (higher numbers = higher priority)
        """
        super().__init__(
            message_type=message_type,
            sender_id=sender_id,
            receiver_id=receiver_id,
            content=content,
            message_id=message_id,
            timestamp=timestamp,
            metadata=metadata
        )

        # Validate additional parameters
        if agent_type is not None and not isinstance(agent_type, str):
            raise TypeError("agent_type must be a string or None")
        if capability is not None and not isinstance(capability, str):
            raise TypeError("capability must be a string or None")
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        if priority < 0:
            raise ValueError("priority must be non-negative")

        self.agent_type = agent_type
        self.capability = capability
        self.priority = priority

    def to_dict(self) -> Dict[str, Any]:
        """Convert the agent message to a dictionary."""
        data = super().to_dict()
        data.update({
            "agent_type": self.agent_type,
            "capability": self.capability,
            "priority": self.priority
        })
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentMessage":
        """Create an agent message from a dictionary."""
        return cls(
            message_type=MessageType(data["message_type"]),
            sender_id=data["sender_id"],
            receiver_id=data.get("receiver_id"),
            content=data.get("content", {}),
            message_id=data.get("message_id"),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {}),
            agent_type=data.get("agent_type"),
            capability=data.get("capability"),
            priority=data.get("priority", 0)
        )

    def __str__(self) -> str:
        """String representation of the agent message."""
        return f"AgentMessage(id={self.message_id[:8]}, type={self.message_type.value}, from={self.sender_id}, to={self.receiver_id}, cap={self.capability})"


class TaskMessage(Message):
    """
    Specialized message class for task-related communication.

    Used for distributing tasks and receiving results.
    """

    def __init__(
        self,
        task_id: str,
        task_type: str,
        sender_id: str,
        receiver_id: Optional[str] = None,
        content: Optional[Dict[str, Any]] = None,
        message_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
        status: TaskStatus = TaskStatus.PENDING,
        result: Optional[Any] = None,
        error: Optional[str] = None
    ):
        """
        Initialize a task message.

        Args:
            task_id: Unique identifier for the task
            task_type: Type of the task
            sender_id: ID of the sender agent
            receiver_id: ID of the receiver agent
            content: Task parameters/data
            message_id: Unique message ID
            timestamp: Message timestamp
            metadata: Additional metadata
            status: Current task status
            result: Task result (for completed tasks)
            error: Error message (for failed tasks)
        """
        super().__init__(
            message_type=MessageType.TASK,
            sender_id=sender_id,
            receiver_id=receiver_id,
            content=content,
            message_id=message_id,
            timestamp=timestamp,
            metadata=metadata
        )

        # Validate parameters
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(task_type, str) or not task_type.strip():
            raise ValueError("task_type must be a non-empty string")
        if not isinstance(status, TaskStatus):
            raise TypeError("status must be TaskStatus")

        self.task_id = task_id
        self.task_type = task_type
        self.status = status
        self.result = result
        self.error = error

    def to_dict(self) -> Dict[str, Any]:
        """Convert the task message to a dictionary."""
        data = super().to_dict()
        data.update({
            "task_id": self.task_id,
            "task_type": self.task_type,
            "status": self.status.value,
            "result": self.result,
            "error": self.error
        })
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskMessage":
        """Create a task message from a dictionary."""
        return cls(
            task_id=data["task_id"],
            task_type=data["task_type"],
            sender_id=data["sender_id"],
            receiver_id=data.get("receiver_id"),
            content=data.get("content", {}),
            message_id=data.get("message_id"),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {}),
            status=TaskStatus(data["status"]),
            result=data.get("result"),
            error=data.get("error")
        )

    def __str__(self) -> str:
        """String representation of the task message."""
        return f"TaskMessage(id={self.task_id}, type={self.task_type}, status={self.status.value})"


class ResultMessage(Message):
    """
    Specialized message class for sending task results.

    Used to send back the output of completed tasks.
    """

    def __init__(
        self,
        task_id: str,
        task_type: str,
        result_data: Any,
        sender_id: str,
        receiver_id: str,
        message_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
        success: bool = True,
        error_message: Optional[str] = None
    ):
        """
        Initialize a result message.

        Args:
            task_id: ID of the completed task
            task_type: Type of the completed task
            result_data: The result data
            sender_id: ID of the sender agent
            receiver_id: ID of the receiver agent
            message_id: Unique message ID
            timestamp: Message timestamp
            metadata: Additional metadata
            success: Whether the task succeeded
            error_message: Error message if task failed
        """
        # Validate parameters
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(task_type, str) or not task_type.strip():
            raise ValueError("task_type must be a non-empty string")
        if not isinstance(success, bool):
            raise TypeError("success must be a boolean")

        content = {
            "task_id": task_id,
            "task_type": task_type,
            "result": result_data,
            "success": success,
            "error": error_message
        }

        super().__init__(
            message_type=MessageType.RESULT if success else MessageType.ERROR,
            sender_id=sender_id,
            receiver_id=receiver_id,
            content=content,
            message_id=message_id,
            timestamp=timestamp,
            metadata=metadata
        )

        self.task_id = task_id
        self.task_type = task_type
        self.result_data = result_data
        self.success = success
        self.error_message = error_message

    def to_dict(self) -> Dict[str, Any]:
        """Convert the result message to a dictionary."""
        data = super().to_dict()
        data.update({
            "task_id": self.task_id,
            "task_type": self.task_type,
            "result_data": self.result_data,
            "success": self.success,
            "error_message": self.error_message
        })
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResultMessage":
        """Create a result message from a dictionary."""
        content = data.get("content", {})
        return cls(
            task_id=content["task_id"],
            task_type=content["task_type"],
            result_data=content["result"],
            sender_id=data["sender_id"],
            receiver_id=data["receiver_id"],
            message_id=data.get("message_id"),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {}),
            success=content.get("success", True),
            error_message=content.get("error")
        )

    def __str__(self) -> str:
        """String representation of the result message."""
        return f"ResultMessage(task_id={self.task_id}, success={self.success}, from={self.sender_id}, to={self.receiver_id})"


class AgentType(Enum):
    """Agent types supported by the system."""
    CODE_GENERATION = "code_generation"
    EXPERIMENT_ORCHESTRATION = "experiment_orchestration"
    LOG_ANALYSIS = "log_analysis"
    RESEARCH_ASSISTANT = "research_assistant"


class Task:
    """Task data class for defining work items for agents."""
    def __init__(self, id: str, type: AgentType, description: str,
                 requirements: Optional[List[str]] = None,
                 priority: int = 1):
        self.id = id
        self.type = type
        self.description = description
        self.requirements = requirements or []


class Context:
    """Context data class providing environment information to agents."""
    def __init__(self, experiment_config: Optional[Dict] = None,
                 model_config: Optional[Dict] = None,
                 task_history: Optional[List] = None):
        self.experiment_config = experiment_config or {}
        self.model_config = model_config or {}
        self.task_history = task_history or []


class Result:
    """Result data class for task execution results."""
    def __init__(self, success: bool, data: Dict = None,
                 message: str = "", metrics: Dict = None):
        self.success = success
        self.data = data or {}
        self.message = message
        self.metrics = metrics or {}