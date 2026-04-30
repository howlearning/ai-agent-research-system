"""
Base agent implementation for the AI Agent Research System.

This module provides the foundation for all agent implementations,
including message handling, task execution, and lifecycle management.
"""

import asyncio
import logging
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Type
import uuid

from ..core.message_bus.redis_bus import RedisMessageBus
from ..core.utils.models import (
    Message,
    MessageType,
    AgentMessage,
    TaskMessage,
    ResultMessage,
    TaskStatus
)


class BaseAgent(ABC):
    """
    Base class for all AI agents in the system.

    This abstract base class provides common functionality for:
    - Message sending and receiving
    - Task execution and management
    - Agent lifecycle management
    - Agent registration and discovery
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        capabilities: Optional[Set[str]] = None,
        message_bus: Optional[RedisMessageBus] = None,
        host: str = "localhost",
        port: int = 6379,
        auto_register: bool = True
    ):
        """
        Initialize a base agent.

        Args:
            agent_id: Unique identifier for the agent (auto-generated if not provided)
            name: Human-readable name for the agent
            capabilities: Set of capabilities this agent provides
            message_bus: Redis message bus instance (creates new if not provided)
            host: Redis server host
            port: Redis server port
            auto_register: Whether to automatically register with message bus
        """
        self.agent_id = agent_id or f"{self.__class__.__name__}_{uuid.uuid4().hex[:8]}"
        self.name = name or self.__class__.__name__
        self.capabilities = capabilities or set()
        self.host = host
        self.port = port
        self.auto_register = auto_register

        # Message bus
        self.message_bus = message_bus
        if self.message_bus is None:
            self.message_bus = RedisMessageBus(host=host, port=port)

        # Agent state
        self.is_running = False
        self.is_alive = True
        self.start_time = None
        self.last_heartbeat = None

        # Task management
        self.active_tasks: Dict[str, Dict[str, Any]] = {}
        self.task_handlers: Dict[str, Callable] = {}
        self.max_concurrent_tasks = 10

        # Thread management
        self._message_thread = None
        self._heartbeat_thread = None
        self._shutdown_event = threading.Event()

        # Thread safety for shared data
        self._active_tasks_lock = threading.Lock()

        # Logger
        self.logger = logging.getLogger(f"{__name__}.{self.agent_id}")

        # Auto-register if enabled
        if auto_register:
            self.register()

    def register(self) -> bool:
        """Register this agent with the message bus."""
        try:
            success = self.message_bus.register_agent(self.agent_id, self.capabilities)
            if success:
                self.logger.info(f"Agent {self.agent_id} registered with capabilities: {self.capabilities}")
            else:
                self.logger.error(f"Failed to register agent {self.agent_id}")
            return success
        except Exception as e:
            self.logger.error(f"Error registering agent: {e}")
            return False

    def unregister(self) -> bool:
        """Unregister this agent from the message bus."""
        try:
            success = self.message_bus.unregister_agent(self.agent_id)
            if success:
                self.logger.info(f"Agent {self.agent_id} unregistered")
            else:
                self.logger.error(f"Failed to unregister agent {self.agent_id}")
            return success
        except Exception as e:
            self.logger.error(f"Error unregistering agent: {e}")
            return False

    @abstractmethod
    def setup(self):
        """
        Set up the agent's specific configuration and resources.

        This method should be overridden by subclasses to perform
        agent-specific initialization.
        """
        pass

    @abstractmethod
    def process_message(self, message: Message) -> Optional[Message]:
        """
        Process an incoming message.

        Args:
            message: The message to process

        Returns:
            A response message if needed, None otherwise
        """
        pass

    def add_capability(self, capability: str):
        """Add a capability to this agent."""
        self.capabilities.add(capability)
        if self.is_running:
            # Re-register with updated capabilities
            self.register()

    def remove_capability(self, capability: str):
        """Remove a capability from this agent."""
        self.capabilities.discard(capability)
        if self.is_running:
            # Re-register with updated capabilities
            self.register()

    def send_message(
        self,
        message_type: MessageType,
        receiver_id: str,
        content: Optional[Dict[str, Any]] = None,
        message_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        agent_type: Optional[str] = None,
        capability: Optional[str] = None,
        priority: int = 0
    ) -> bool:
        """
        Send a message to another agent.

        Args:
            message_type: Type of the message
            receiver_id: ID of the receiver agent
            content: Message content
            message_id: Optional message ID
            metadata: Additional metadata
            agent_type: Type of the agent
            capability: Capability being used/requested
            priority: Message priority

        Returns:
            True if message sent successfully, False otherwise
        """
        if not self.is_running:
            self.logger.warning("Cannot send message: agent is not running")
            return False

        # Create agent message
        message = AgentMessage(
            message_type=message_type,
            sender_id=self.agent_id,
            receiver_id=receiver_id,
            content=content or {},
            message_id=message_id,
            metadata=metadata or {},
            agent_type=self.__class__.__name__,
            capability=capability,
            priority=priority
        )

        return self.message_bus.publish(str(receiver_id), message)

    def broadcast_message(
        self,
        message_type: MessageType,
        content: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        capability: Optional[str] = None,
        priority: int = 0
    ) -> bool:
        """
        Broadcast a message to all agents.

        Args:
            message_type: Type of the message
            content: Message content
            metadata: Additional metadata
            capability: Optional capability filter
            priority: Message priority

        Returns:
            True if message broadcast successfully, False otherwise
        """
        if not self.is_running:
            self.logger.warning("Cannot broadcast message: agent is not running")
            return False

        # Create topic based on capability if provided
        topic = capability or "broadcast"

        # Create agent message
        message = AgentMessage(
            message_type=message_type,
            sender_id=self.agent_id,
            receiver_id=None,
            content=content or {},
            metadata=metadata or {},
            agent_type=self.__class__.__name__,
            capability=capability,
            priority=priority
        )

        return self.message_bus.publish(topic, message)

    def discover_agents(self, capability: Optional[str] = None) -> Set[str]:
        """
        Discover other agents in the system.

        Args:
            capability: Optional capability filter

        Returns:
            Set of agent IDs that match the criteria
        """
        return self.message_bus.discover_agents(capability)

    def start(self):
        """Start the agent."""
        if self.is_running:
            self.logger.warning("Agent is already running")
            return

        try:
            # Connect to message bus
            if not self.message_bus.connect():
                self.logger.error("Failed to connect to message bus")
                return

            # Set up agent-specific configuration
            self.setup()

            # Start threads
            self._shutdown_event.clear()
            self.is_running = True
            self.start_time = datetime.now()

            # Start message processing thread
            self._message_thread = threading.Thread(
                target=self._message_loop,
                name=f"{self.agent_id}-message-loop",
                daemon=True
            )
            self._message_thread.start()

            # Start heartbeat thread
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"{self.agent_id}-heartbeat",
                daemon=True
            )
            self._heartbeat_thread.start()

            self.logger.info(f"Agent {self.agent_id} started successfully")

        except Exception as e:
            self.logger.error(f"Failed to start agent: {e}")
            self.stop()

    def stop(self):
        """Stop the agent."""
        if not self.is_running:
            return

        self.logger.info(f"Stopping agent {self.agent_id}")
        self.is_running = False
        self._shutdown_event.set()

        # Stop message processing
        if self._message_thread and self._message_thread.is_alive():
            self._message_thread.join(timeout=5)

        # Stop heartbeat
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=5)

        # Disconnect from message bus
        if self.message_bus:
            self.message_bus.disconnect()

        # Cancel active tasks
        with self._active_tasks_lock:
            task_ids = list(self.active_tasks.keys())

        for task_id in task_ids:
            self.cancel_task(task_id)

        self.start_time = None
        self.logger.info(f"Agent {self.agent_id} stopped")

    def _message_loop(self):
        """Main message processing loop."""
        self.message_bus.subscribe(str(self.agent_id), self._handle_message)

        # Subscribe to broadcast messages
        self.message_bus.subscribe("broadcast", self._handle_message)

        # Subscribe to capability-based topics
        for capability in self.capabilities:
            self.message_bus.subscribe(capability, self._handle_message)

        while self.is_running and not self._shutdown_event.is_set():
            # Sleep to prevent busy waiting
            self._shutdown_event.wait(0.1)

        # Clean up subscriptions
        topics = [str(self.agent_id), "broadcast"] + list(self.capabilities)
        for topic in topics:
            self.message_bus.unsubscribe(topic)

    def _handle_message(self, message: Message):
        """Handle an incoming message."""
        try:
            # Log message receipt
            self.logger.debug(f"Received message: {message}")

            # Process the message
            response = self.process_message(message)

            # Send response if needed
            if response and message.sender_id:
                response.receiver_id = message.sender_id
                self.message_bus.publish(str(message.sender_id), response)

        except Exception as e:
            self.logger.error(f"Error handling message {message.message_id}: {e}")

    def _heartbeat_loop(self):
        """Heartbeat loop to keep agent alive."""
        while self.is_running and not self._shutdown_event.is_set():
            try:
                self.last_heartbeat = datetime.now()

                # Send heartbeat
                heartbeat_message = AgentMessage(
                    message_type=MessageType.HEARTBEAT,
                    sender_id=self.agent_id,
                    content={
                        "timestamp": self.last_heartbeat.isoformat(),
                        "active_tasks": len(self.active_tasks),
                        "uptime": str(datetime.now() - self.start_time) if self.start_time else None
                    },
                    metadata={
                        "agent_type": self.__class__.__name__,
                        "capabilities": list(self.capabilities)
                    }
                )

                self.message_bus.publish("heartbeat", heartbeat_message)

                # Sleep for 30 seconds
                self._shutdown_event.wait(30)

            except Exception as e:
                self.logger.error(f"Error in heartbeat loop: {e}")
                self._shutdown_event.wait(5)

    def submit_task(
        self,
        task_id: str,
        task_type: str,
        receiver_id: str,
        content: Optional[Dict[str, Any]] = None,
        callback: Optional[Callable] = None
    ) -> bool:
        """
        Submit a task to another agent.

        Args:
            task_id: Unique identifier for the task
            task_type: Type of the task
            receiver_id: ID of the agent to execute the task
            content: Task parameters/data
            callback: Optional callback function for the result

        Returns:
            True if task submitted successfully, False otherwise
        """
        if not self.is_running:
            self.logger.warning("Cannot submit task: agent is not running")
            return False

        # Create task message
        task_message = TaskMessage(
            task_id=task_id,
            task_type=task_type,
            sender_id=self.agent_id,
            receiver_id=receiver_id,
            content=content or {},
            status=TaskStatus.PENDING
        )

        # Store task information with thread lock
        with self._active_tasks_lock:
            self.active_tasks[task_id] = {
                "task_id": task_id,
                "task_type": task_type,
                "receiver_id": receiver_id,
                "callback": callback,
                "created_at": datetime.now()
            }

        self.logger.info(f"Submitted task {task_id} to agent {receiver_id}")

        return self.message_bus.publish(str(receiver_id), task_message)

    def _handle_task_result(self, message: Message):
        """Handle a task result message."""
        if not isinstance(message, ResultMessage):
            return

        with self._active_tasks_lock:
            task_info = self.active_tasks.get(message.task_id)
            if task_info:
                # Remove from active tasks
                del self.active_tasks[message.task_id]

            # Call callback if provided
            if task_info.get("callback"):
                try:
                    task_info["callback"](message)
                except Exception as e:
                    self.logger.error(f"Error in task callback: {e}")

    def cancel_task(self, task_id: str) -> bool:
        """
        Cancel an active task.

        Args:
            task_id: ID of the task to cancel

        Returns:
            True if task cancelled successfully, False otherwise
        """
        with self._active_tasks_lock:
            if task_id in self.active_tasks:
                # Get receiver_id before deletion
                receiver_id = self.active_tasks[task_id]["receiver_id"]

                # Send cancellation message
                cancel_message = AgentMessage(
                    message_type=MessageType.CONTROL,
                    sender_id=self.agent_id,
                    receiver_id=receiver_id,
                    content={
                        "task_id": task_id,
                        "action": "cancel"
                    },
                    priority=10  # High priority
                )

                # Remove task from active tasks
                del self.active_tasks[task_id]
                self.logger.info(f"Cancelled task {task_id}")

                # Send cancellation message
                return self.message_bus.publish(str(receiver_id), cancel_message)

        return False

    def get_status(self) -> Dict[str, Any]:
        """
        Get the current status of the agent.

        Returns:
            Dictionary containing agent status information
        """
        uptime = None
        if self.start_time:
            uptime = str(datetime.now() - self.start_time)

        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "is_running": self.is_running,
            "is_alive": self.is_alive,
            "capabilities": list(self.capabilities),
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "uptime": uptime,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "active_tasks": len(self.active_tasks),
            "task_types": list(set(t["task_type"] for t in self.active_tasks.values()))
        }

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()

    def __del__(self):
        """Destructor to ensure cleanup."""
        if hasattr(self, 'is_running') and self.is_running:
            self.logger.warning("Agent was not properly stopped")
            self.stop()