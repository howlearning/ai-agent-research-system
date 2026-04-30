"""
Redis-based message bus implementation for inter-agent communication.

This module provides a distributed messaging system using Redis pub/sub,
allowing agents to communicate asynchronously across different processes.
"""

import json
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional, Set
from queue import Queue
import redis
from redis.exceptions import ConnectionError, RedisError

from ..utils.models import Message, MessageType, AgentMessage


class RedisMessageBus:
    """
    A Redis-based message bus for inter-agent communication.

    This class provides:
    - Publish/subscribe messaging
    - Topic-based routing
    - Message queuing
    - Agent registration and discovery
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        encoding: str = "utf-8",
        decode_responses: bool = True
    ):
        """
        Initialize the Redis message bus.

        Args:
            host: Redis server host
            port: Redis server port
            db: Redis database number
            password: Redis password (optional)
            encoding: Message encoding
            decode_responses: Whether to decode responses
        """
        self.host = host
        self.port = port
        self.db = db
        self.password = password
        self.encoding = encoding
        self.decode_responses = decode_responses

        # Redis connection pool
        self._redis_pool = None
        self._redis_client = None

        # Subscription management
        self._subscriptions: Dict[str, Set[threading.Thread]] = {}
        self._message_handlers: Dict[str, Callable] = {}
        self._running = False
        self._connection_lost = False

        # Thread safety
        self._lock = threading.Lock()
        self._running_lock = threading.Lock()

        # Connection retry parameters
        self._max_retries = 3
        self._retry_delay = 5

        # Logger
        self.logger = logging.getLogger(__name__)

    def connect(self) -> bool:
        """
        Connect to the Redis server.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            self._redis_pool = redis.ConnectionPool(
                host=self.host,
                port=self.port,
                db=self.db,
                password=self.password,
                encoding=self.encoding,
                decode_responses=self.decode_responses,
                retry_on_timeout=True,
                socket_connect_timeout=5,
                socket_timeout=5
            )

            self._redis_client = redis.Redis(connection_pool=self._redis_pool)

            # Test connection
            self._redis_client.ping()
            self.logger.info(f"Connected to Redis at {self.host}:{self.port}")
            return True

        except (ConnectionError, RedisError) as e:
            self.logger.error(f"Failed to connect to Redis: {e}")
            return False

    def disconnect(self):
        """Disconnect from the Redis server and clean up resources."""
        # Stop all subscription threads with atomic operation
        with self._running_lock:
            self._running = False

        # Wait for subscriptions to finish
        for topic, threads in self._subscriptions.items():
            for thread in threads:
                if thread.is_alive():
                    thread.join(timeout=1)

        # Clear subscriptions
        self._subscriptions.clear()
        self._message_handlers.clear()

        # Close connection
        if self._redis_client:
            self._redis_client.close()
            self._redis_client = None

        if self._redis_pool:
            self._redis_pool.disconnect()
            self._redis_pool = None

        self.logger.info("Disconnected from Redis")

    def publish(self, topic: str, message: Message) -> bool:
        """
        Publish a message to a topic.

        Args:
            topic: The topic to publish to
            message: The message to publish

        Returns:
            True if publish successful, False otherwise
        """
        if not self._redis_client:
            if not self.connect():
                return False

        try:
            # Convert message to JSON
            message_json = message.to_json()

            # Publish to Redis
            self._redis_client.publish(topic, message_json)
            self.logger.debug(f"Published message to topic '{topic}'")
            return True

        except RedisError as e:
            self.logger.error(f"Failed to publish message to topic '{topic}': {e}")
            return False

    def subscribe(self, topic: str, handler: Callable[[Message], None]) -> bool:
        """
        Subscribe to a topic with a message handler.

        Args:
            topic: The topic to subscribe to
            handler: Function to call when a message is received

        Returns:
            True if subscription successful, False otherwise
        """
        if not self._redis_client:
            if not self.connect():
                return False

        with self._lock:
            if topic in self._message_handlers:
                self.logger.warning(f"Already subscribed to topic '{topic}'")
                return False

            self._message_handlers[topic] = handler

        # Start subscription thread
        with self._running_lock:
            if self._running:
                thread = threading.Thread(
                    target=self._subscription_worker,
                    args=(topic,),
                    daemon=True
                )
                thread.start()
            else:
                self.logger.error("Cannot subscribe: message bus is not running")
                return False

        with self._lock:
            if topic not in self._subscriptions:
                self._subscriptions[topic] = set()
            self._subscriptions[topic].add(thread)

            self.logger.info(f"Subscribed to topic '{topic}'")
            return True

    def unsubscribe(self, topic: str) -> bool:
        """
        Unsubscribe from a topic.

        Args:
            topic: The topic to unsubscribe from

        Returns:
            True if unsubscribe successful, False otherwise
        """
        with self._lock:
            if topic not in self._message_handlers:
                self.logger.warning(f"Not subscribed to topic '{topic}'")
                return False

            # Remove handler
            del self._message_handlers[topic]

            # Stop subscription threads
            if topic in self._subscriptions:
                with self._running_lock:
                    threads = self._subscriptions[topic]
                    for thread in threads:
                        self._running = False
                        if thread.is_alive():
                            thread.join(timeout=1)
                del self._subscriptions[topic]

            self.logger.info(f"Unsubscribed from topic '{topic}'")
            return True

    def _subscription_worker(self, topic: str):
        """
        Worker thread for handling subscriptions.

        Args:
            topic: The topic this worker is subscribed to
        """
        retry_count = 0
        pubsub = None

        with self._running_lock:
            running = self._running
        while running and retry_count < self._max_retries:
            try:
                if pubsub is None:
                    pubsub = self._redis_client.pubsub()
                    pubsub.subscribe(topic)

                self.logger.info(f"Subscription worker started for topic '{topic}'")

                while running and not self._connection_lost:
                    try:
                        message = pubsub.get_message()
                        if message and message["type"] == "message":
                            # Parse message data
                            try:
                                message_data = json.loads(message["data"])
                                msg = Message.from_dict(message_data)

                                # Call handler
                                if topic in self._message_handlers:
                                    self._message_handlers[topic](msg)

                            except (json.JSONDecodeError, KeyError) as e:
                                self.logger.error(f"Failed to parse message from topic '{topic}': {e}")

                        # Small delay to prevent busy waiting
                        threading.Event().wait(0.1)

                    except RedisError as e:
                        self.logger.error(f"Error in subscription worker for topic '{topic}': {e}")
                        break

            except RedisError as e:
                retry_count += 1
                self.logger.warning(f"Connection lost for topic '{topic}', retry {retry_count}/{self._max_retries}")
                if retry_count < self._max_retries:
                    threading.Event().wait(self._retry_delay)
                    continue
                else:
                    self.logger.error(f"Max retries reached for topic '{topic}'")
                    break

        # Cleanup
        if pubsub:
            pubsub.unsubscribe(topic)
        self.logger.info(f"Subscription worker stopped for topic '{topic}'")

    def register_agent(self, agent_id: str, capabilities: Set[str]) -> bool:
        """
        Register an agent with its capabilities.

        Args:
            agent_id: Unique identifier for the agent
            capabilities: Set of capabilities this agent provides

        Returns:
            True if registration successful, False otherwise
        """
        if not self._redis_client:
            if not self.connect():
                return False

        try:
            # Store agent information in Redis
            agent_info = {
                "agent_id": agent_id,
                "capabilities": list(capabilities),
                "timestamp": time.time()
            }

            self._redis_client.hset(
                "agents",
                agent_id,
                json.dumps(agent_info)
            )

            self.logger.info(f"Registered agent '{agent_id}' with capabilities: {capabilities}")
            return True

        except RedisError as e:
            self.logger.error(f"Failed to register agent '{agent_id}': {e}")
            return False

    def discover_agents(self, capability: Optional[str] = None) -> Set[str]:
        """
        Discover agents, optionally filtered by capability.

        Args:
            capability: Optional capability filter

        Returns:
            Set of agent IDs that match the criteria
        """
        if not self._redis_client:
            if not self.connect():
                return set()

        try:
            agents = self._redis_client.hgetall("agents")
            matching_agents = set()

            for agent_id, agent_data in agents.items():
                try:
                    info = json.loads(agent_data)
                    if capability is None or capability in info["capabilities"]:
                        matching_agents.add(agent_id)
                except (json.JSONDecodeError, KeyError):
                    continue

            return matching_agents

        except RedisError as e:
            self.logger.error(f"Failed to discover agents: {e}")
            return set()

    def unregister_agent(self, agent_id: str) -> bool:
        """
        Unregister an agent.

        Args:
            agent_id: Unique identifier for the agent to unregister

        Returns:
            True if unregistration successful, False otherwise
        """
        if not self._redis_client:
            if not self.connect():
                return False

        try:
            self._redis_client.hdel("agents", agent_id)
            self.logger.info(f"Unregistered agent '{agent_id}'")
            return True

        except RedisError as e:
            self.logger.error(f"Failed to unregister agent '{agent_id}': {e}")
            return False