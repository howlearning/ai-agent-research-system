"""
Experiment Orchestration Agent implementation.

This agent is responsible for managing and orchestrating machine learning experiments.
It handles experiment lifecycle management, hyperparameter optimization, and workflow coordination.
"""

import json
import logging
import os
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Union

from ..base import BaseAgent
from ...core.utils.models import (
    Message,
    MessageType,
    AgentMessage,
    TaskMessage,
    ResultMessage,
    TaskStatus
)


class ExperimentOrchestrationAgent(BaseAgent):
    """
    Agent for orchestrating machine learning experiments.

    This agent manages:
    - Experiment lifecycle (create, start, monitor, stop)
    - Hyperparameter optimization
    - Workflow coordination
    - Resource allocation
    - Experiment tracking and logging
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        message_bus: Optional[Any] = None,
        host: str = "localhost",
        port: int = 6379,
        experiment_dir: str = "experiments",
        max_concurrent_experiments: int = 5
    ):
        """
        Initialize the Experiment Orchestration Agent.

        Args:
            agent_id: Unique identifier for the agent
            name: Human-readable name for the agent
            message_bus: Redis message bus instance
            host: Redis server host
            port: Redis server port
            experiment_dir: Directory to store experiments
            max_concurrent_experiments: Maximum number of concurrent experiments
        """
        super().__init__(
            agent_id=agent_id,
            name=name or "ExperimentOrchestrationAgent",
            message_bus=message_bus,
            host=host,
            port=port
        )

        # Initialize capabilities
        self.capabilities = {
            "experiment_management",
            "hyperparameter_optimization",
            "workflow_coordination",
            "resource_allocation",
            "experiment_tracking",
            "experiment_scheduling"
        }

        # Experiment management
        self.experiment_dir = experiment_dir
        self.max_concurrent_experiments = max_concurrent_experiments
        self.active_experiments: Dict[str, Dict[str, Any]] = {}
        self.experiment_history: List[Dict[str, Any]] = []

        # Hyperparameter optimization
        self.optimization_strategies = {
            "grid_search": self._grid_search,
            "random_search": self._random_search,
            "bayesian_optimization": self._bayesian_optimization,
            "genetic_algorithm": self._genetic_algorithm
        }

        # Experiment templates
        self.experiment_templates = {
            "prototnet": self._get_prototnet_template(),
            "frn": self._get_frn_template()
        }

        # Configuration
        self.default_config = {
            "batch_size": 32,
            "learning_rate": 0.001,
            "epochs": 100,
            "optimizer": "adam",
            "early_stopping_patience": 10,
            "model_save_dir": "saved_models"
        }

        # Scheduler
        self.scheduled_experiments: List[Dict[str, Any]] = []

        self.logger = logging.getLogger(f"{__name__}.{self.agent_id}")

    def setup(self):
        """Set up the Experiment Orchestration Agent."""
        self.logger.info("Setting up Experiment Orchestration Agent")

        # Create experiment directory
        os.makedirs(self.experiment_dir, exist_ok=True)

        # Create subdirectories
        subdirs = ["runs", "configs", "logs", "results", "checkpoints"]
        for subdir in subdirs:
            os.makedirs(os.path.join(self.experiment_dir, subdir), exist_ok=True)

        # Register capabilities
        for capability in self.capabilities:
            self.add_capability(capability)

        self.logger.info(f"Experiment Orchestration Agent setup complete. Experiment directory: {self.experiment_dir}")

    def process_message(self, message: Message) -> Optional[Message]:
        """
        Process incoming messages.

        Args:
            message: The message to process

        Returns:
            Response message if needed
        """
        try:
            if isinstance(message, TaskMessage):
                return self._handle_task_message(message)
            elif isinstance(message, AgentMessage):
                return self._handle_agent_message(message)
            else:
                self.logger.warning(f"Received unknown message type: {type(message)}")
                return None
        except Exception as e:
            self.logger.error(f"Error processing message: {e}")
            error_msg = AgentMessage(
                message_type= MessageType.ERROR,
                sender_id=self.agent_id,
                receiver_id=message.sender_id if hasattr(message, 'sender_id') else None,
                content={"error": str(e), "message_id": message.message_id}
            )
            return error_msg

    def _handle_task_message(self, task_message: TaskMessage) -> Optional[Message]:
        """Handle task messages."""
        task_type = task_message.task_type
        self.logger.info(f"Processing task: {task_type}")

        # Update task status to running
        task_message.status = TaskStatus.RUNNING
        self.send_message(MessageType.TASK, task_message.sender_id, task_message.to_dict())

        try:
            result = None

            if task_type == "create_experiment":
                result = self._create_experiment(task_message.content)
            elif task_type == "start_experiment":
                result = self._start_experiment(task_message.content)
            elif task_type == "stop_experiment":
                result = self._stop_experiment(task_message.content)
            elif task_type == "list_experiments":
                result = self._list_experiments(task_message.content)
            elif task_type == "get_experiment_status":
                result = self._get_experiment_status(task_message.content)
            elif task_type == "optimize_hyperparameters":
                result = self._optimize_hyperparameters(task_message.content)
            elif task_type == "schedule_experiment":
                result = self._schedule_experiment(task_message.content)
            elif task_type == "cancel_experiment":
                result = self._cancel_experiment(task_message.content)
            else:
                raise ValueError(f"Unsupported task type: {task_type}")

            # Send result
            result_message = ResultMessage(
                task_id=task_message.task_id,
                task_type=task_type,
                result_data=result,
                sender_id=self.agent_id,
                receiver_id=task_message.sender_id,
                success=True
            )

            return result_message

        except Exception as e:
            self.logger.error(f"Error in task {task_type}: {e}")

            # Send error result
            result_message = ResultMessage(
                task_id=task_message.task_id,
                task_type=task_type,
                result_data={"error": str(e)},
                sender_id=self.agent_id,
                receiver_id=task_message.sender_id,
                success=False,
                error_message=str(e)
            )

            return result_message

    def _handle_agent_message(self, agent_message: AgentMessage) -> Optional[Message]:
        """Handle agent messages."""
        message_type = agent_message.message_type
        content = agent_message.content

        if message_type == MessageType.STATUS:
            # Return status information
            status = self.get_status()
            status["active_experiments"] = len(self.active_experiments)
            status["max_concurrent"] = self.max_concurrent_experiments
            status["scheduled_experiments"] = len(self.scheduled_experiments)

            return AgentMessage(
                message_type=MessageType.STATUS,
                sender_id=self.agent_id,
                receiver_id=agent_message.sender_id,
                content=status
            )

        elif message_type == MessageType.DATA:
            # Handle data requests
            if content.get("action") == "get_experiment_templates":
                templates = self._get_available_templates()
                return AgentMessage(
                    message_type=MessageType.DATA,
                    sender_id=self.agent_id,
                    receiver_id=agent_message.sender_id,
                    content={"templates": templates}
                )

            elif content.get("action") == "get_optimization_strategies":
                strategies = list(self.optimization_strategies.keys())
                return AgentMessage(
                    message_type=MessageType.DATA,
                    sender_id=self.agent_id,
                    receiver_id=agent_message.sender_id,
                    content={"strategies": strategies}
                )

        return None

    def _create_experiment(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new experiment configuration."""
        experiment_name = params.get("name")
        experiment_type = params.get("type", "prototnet")
        config = params.get("config", {})
        description = params.get("description", "")

        if not experiment_name:
            raise ValueError("Experiment name is required")

        # Check if experiment name already exists
        if any(exp["name"] == experiment_name for exp in self.active_experiments.values()):
            raise ValueError(f"Experiment '{experiment_name}' already exists")

        # Merge with default config
        merged_config = self.default_config.copy()
        merged_config.update(config)

        # Create experiment ID
        experiment_id = f"{experiment_name}_{int(time.time())}"

        # Create experiment directory
        experiment_path = os.path.join(self.experiment_dir, experiment_id)
        os.makedirs(experiment_path, exist_ok=True)

        # Save experiment configuration
        config_file = os.path.join(experiment_path, "config.json")
        with open(config_file, 'w') as f:
            json.dump({
                "name": experiment_name,
                "type": experiment_type,
                "config": merged_config,
                "description": description,
                "created_at": datetime.now().isoformat(),
                "experiment_id": experiment_id
            }, f, indent=2)

        # Store experiment info
        experiment_info = {
            "id": experiment_id,
            "name": experiment_name,
            "type": experiment_type,
            "config": merged_config,
            "description": description,
            "path": experiment_path,
            "status": "created",
            "created_at": datetime.now(),
            "started_at": None,
            "completed_at": None,
            "metrics": {},
            "logs": []
        }

        self.active_experiments[experiment_id] = experiment_info

        self.logger.info(f"Created experiment {experiment_id}: {experiment_name}")

        return {
            "experiment_id": experiment_id,
            "experiment_name": experiment_name,
            "experiment_path": experiment_path,
            "status": "created"
        }

    def _start_experiment(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Start an experiment."""
        experiment_id = params.get("experiment_id")

        if not experiment_id:
            raise ValueError("Experiment ID is required")

        if experiment_id not in self.active_experiments:
            raise ValueError(f"Experiment {experiment_id} not found")

        experiment = self.active_experiments[experiment_id]

        # Check experiment status
        if experiment["status"] == "running":
            raise ValueError(f"Experiment {experiment_id} is already running")

        # Check concurrent experiments limit
        if len(self.active_experiments) >= self.max_concurrent_experiments:
            raise ValueError("Maximum number of concurrent experiments reached")

        # Start the experiment
        experiment["status"] = "running"
        experiment["started_at"] = datetime.now()

        # Save updated experiment info
        experiment_file = os.path.join(experiment["path"], "experiment.json")
        with open(experiment_file, 'w') as f:
            json.dump(experiment, f, indent=2, default=str)

        # Here you would typically spawn a subprocess or send a message to the code generation agent
        # For now, we'll simulate the experiment start
        self._simulate_experiment_run(experiment_id)

        self.logger.info(f"Started experiment {experiment_id}")

        return {
            "experiment_id": experiment_id,
            "status": "running",
            "started_at": experiment["started_at"].isoformat()
        }

    def _stop_experiment(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Stop an experiment."""
        experiment_id = params.get("experiment_id")

        if not experiment_id:
            raise ValueError("Experiment ID is required")

        if experiment_id not in self.active_experiments:
            raise ValueError(f"Experiment {experiment_id} not found")

        experiment = self.active_experiments[experiment_id]

        if experiment["status"] != "running":
            raise ValueError(f"Experiment {experiment_id} is not running")

        # Stop the experiment
        experiment["status"] = "stopped"
        experiment["completed_at"] = datetime.now()

        # Save updated experiment info
        experiment_file = os.path.join(experiment["path"], "experiment.json")
        with open(experiment_file, 'w') as f:
            json.dump(experiment, f, indent=2, default=str)

        self.logger.info(f"Stopped experiment {experiment_id}")

        return {
            "experiment_id": experiment_id,
            "status": "stopped",
            "completed_at": experiment["completed_at"].isoformat()
        }

    def _list_experiments(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """List all experiments."""
        experiment_type = params.get("type", None)
        status = params.get("status", None)

        filtered_experiments = []
        for exp_id, exp_info in self.active_experiments.items():
            if experiment_type and exp_info["type"] != experiment_type:
                continue
            if status and exp_info["status"] != status:
                continue
            filtered_experiments.append(exp_info)

        return {
            "experiments": filtered_experiments,
            "total": len(filtered_experiments)
        }

    def _get_experiment_status(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Get status of a specific experiment."""
        experiment_id = params.get("experiment_id")

        if not experiment_id:
            raise ValueError("Experiment ID is required")

        if experiment_id not in self.active_experiments:
            raise ValueError(f"Experiment {experiment_id} not found")

        return self.active_experiments[experiment_id]

    def _optimize_hyperparameters(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize hyperparameters for an experiment."""
        experiment_id = params.get("experiment_id")
        strategy = params.get("strategy", "grid_search")
        param_space = params.get("param_space", {})
        n_trials = params.get("n_trials", 10)

        if not experiment_id:
            raise ValueError("Experiment ID is required")

        if experiment_id not in self.active_experiments:
            raise ValueError(f"Experiment {experiment_id} not found")

        if strategy not in self.optimization_strategies:
            raise ValueError(f"Unsupported optimization strategy: {strategy}")

        # Get optimization strategy function
        optimizer = self.optimization_strategies[strategy]

        # Run optimization
        best_params = optimizer(param_space, n_trials, experiment_id)

        # Store best parameters
        experiment = self.active_experiments[experiment_id]
        experiment["best_hyperparameters"] = best_params

        # Save updated experiment info
        experiment_file = os.path.join(experiment["path"], "optimization_results.json")
        with open(experiment_file, 'w') as f:
            json.dump({
                "strategy": strategy,
                "best_params": best_params,
                "optimization_time": datetime.now().isoformat()
            }, f, indent=2)

        self.logger.info(f"Completed hyperparameter optimization for experiment {experiment_id}")

        return {
            "experiment_id": experiment_id,
            "strategy": strategy,
            "best_hyperparameters": best_params,
            "n_trials": n_trials
        }

    def _schedule_experiment(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Schedule an experiment to run at a specific time."""
        experiment_id = params.get("experiment_id")
        scheduled_time = params.get("scheduled_time")

        if not experiment_id:
            raise ValueError("Experiment ID is required")

        if not scheduled_time:
            raise ValueError("Scheduled time is required")

        if experiment_id not in self.active_experiments:
            raise ValueError(f"Experiment {experiment_id} not found")

        # Parse scheduled time
        try:
            scheduled_datetime = datetime.fromisoformat(scheduled_time)
        except ValueError:
            raise ValueError("Invalid scheduled time format")

        # Create schedule entry
        schedule_entry = {
            "experiment_id": experiment_id,
            "scheduled_time": scheduled_datetime,
            "created_at": datetime.now(),
            "status": "scheduled"
        }

        self.scheduled_experiments.append(schedule_entry)

        self.logger.info(f"Scheduled experiment {experiment_id} for {scheduled_datetime}")

        return {
            "experiment_id": experiment_id,
            "scheduled_time": scheduled_datetime.isoformat(),
            "status": "scheduled"
        }

    def _cancel_experiment(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Cancel an experiment."""
        experiment_id = params.get("experiment_id")

        if not experiment_id:
            raise ValueError("Experiment ID is required")

        if experiment_id not in self.active_experiments:
            raise ValueError(f"Experiment {experiment_id} not found")

        experiment = self.active_experiments[experiment_id]

        if experiment["status"] == "completed":
            raise ValueError(f"Experiment {experiment_id} is already completed")

        # Update status
        experiment["status"] = "cancelled"
        experiment["completed_at"] = datetime.now()

        # Save updated experiment info
        experiment_file = os.path.join(experiment["path"], "experiment.json")
        with open(experiment_file, 'w') as f:
            json.dump(experiment, f, indent=2, default=str)

        # Remove from active experiments
        del self.active_experiments[experiment_id]

        self.logger.info(f"Cancelled experiment {experiment_id}")

        return {
            "experiment_id": experiment_id,
            "status": "cancelled"
        }

    # Hyperparameter optimization methods
    def _grid_search(self, param_space: Dict[str, Any], n_trials: int, experiment_id: str) -> Dict[str, Any]:
        """Perform grid search hyperparameter optimization."""
        # Generate all combinations
        import itertools

        param_names = list(param_space.keys())
        param_values = [param_space[name] for name in param_names]

        # Create all combinations
        all_combinations = list(itertools.product(*param_values))

        best_score = float('-inf')
        best_params = {}

        # Evaluate each combination
        for i, combination in enumerate(all_combinations[:n_trials]):
            params = dict(zip(param_names, combination))

            # Simulate evaluation
            score = self._evaluate_params(params, experiment_id)

            if score > best_score:
                best_score = score
                best_params = params.copy()

            # Log progress
            if i % 10 == 0:
                self.logger.info(f"Grid search trial {i+1}/{len(all_combinations[:n_trials])}, best score: {best_score}")

        return best_params

    def _random_search(self, param_space: Dict[str, Any], n_trials: int, experiment_id: str) -> Dict[str, Any]:
        """Perform random search hyperparameter optimization."""
        import random

        best_score = float('-inf')
        best_params = {}

        for i in range(n_trials):
            # Sample random parameters
            params = {}
            for name, values in param_space.items():
                params[name] = random.choice(values)

            # Simulate evaluation
            score = self._evaluate_params(params, experiment_id)

            if score > best_score:
                best_score = score
                best_params = params.copy()

            # Log progress
            if i % 10 == 0:
                self.logger.info(f"Random search trial {i+1}/{n_trials}, best score: {best_score}")

        return best_params

    def _bayesian_optimization(self, param_space: Dict[str, Any], n_trials: int, experiment_id: str) -> Dict[str, Any]:
        """Perform Bayesian optimization hyperparameter optimization."""
        # Simplified implementation - in practice use libraries like Optuna
        self.logger.info("Bayesian optimization not fully implemented, using random search")
        return self._random_search(param_space, n_trials, experiment_id)

    def _genetic_algorithm(self, param_space: Dict[str, Any], n_trials: int, experiment_id: str) -> Dict[str, Any]:
        """Perform genetic algorithm hyperparameter optimization."""
        # Simplified implementation - in practice use libraries like DEAP
        self.logger.info("Genetic algorithm not fully implemented, using random search")
        return self._random_search(param_space, n_trials, experiment_id)

    def _evaluate_params(self, params: Dict[str, Any], experiment_id: str) -> float:
        """Evaluate a set of hyperparameters (simulated)."""
        # In a real implementation, this would train a model with the given parameters
        # and return a validation score
        time.sleep(0.1)  # Simulate training time

        # Return a simulated score based on parameters
        score = 0.5 + 0.5 * hash(frozenset(params.items())) % 1000 / 1000
        return score

    def _simulate_experiment_run(self, experiment_id: str):
        """Simulate an experiment run."""
        import threading
        import time

        def run_simulation():
            experiment = self.active_experiments[experiment_id]

            # Simulate training epochs
            for epoch in range(experiment["config"]["epochs"]):
                time.sleep(0.5)  # Simulate training time

                # Update metrics
                metrics = {
                    "epoch": epoch + 1,
                    "loss": 2.0 * (1 - epoch / experiment["config"]["epochs"]),
                    "accuracy": 0.1 + 0.9 * (epoch / experiment["config"]["epochs"])
                }

                experiment["metrics"][f"epoch_{epoch + 1}"] = metrics

                # Log progress
                if epoch % 10 == 0:
                    self.logger.info(f"Experiment {experiment_id}, epoch {epoch + 1}: loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.4f}")

                # Check if experiment is still running
                if experiment["status"] != "running":
                    self.logger.info(f"Experiment {experiment_id} stopped early")
                    break

            # Complete experiment
            if experiment["status"] == "running":
                experiment["status"] = "completed"
                experiment["completed_at"] = datetime.now()

                # Save final results
                results_file = os.path.join(experiment["path"], "results.json")
                with open(results_file, 'w') as f:
                    json.dump({
                        "final_metrics": experiment["metrics"],
                        "completed_at": experiment["completed_at"].isoformat()
                    }, f, indent=2)

        # Start simulation in background
        thread = threading.Thread(target=run_simulation)
        thread.daemon = True
        thread.start()

    def _get_available_templates(self) -> Dict[str, Dict[str, Any]]:
        """Get available experiment templates."""
        templates = {}
        for model_type, template in self.experiment_templates.items():
            templates[model_type] = {
                "description": template.get("description", ""),
                "parameters": template.get("parameters", {}),
                "default_config": template.get("default_config", {})
            }
        return templates

    def _get_prototnet_template(self) -> Dict[str, Any]:
        """Get ProtoTNet experiment template."""
        return {
            "description": "Few-shot learning experiment with ProtoTNet",
            "parameters": {
                "n_way": {"type": "int", "default": 5, "description": "Number of classes for few-shot learning"},
                "k_shot": {"type": "int", "default": 1, "description": "Number of examples per class"},
                "query_shot": {"type": "int", "default": 15, "description": "Number of query examples per class"},
                "prototype_dim": {"type": "int", "default": 64, "description": "Dimension of prototype vectors"},
                "hidden_dim": {"type": "int", "default": 256, "description": "Hidden layer dimension"},
                "dropout": {"type": "float", "default": 0.3, "description": "Dropout rate"}
            },
            "default_config": {
                "batch_size": 32,
                "epochs": 100,
                "learning_rate": 0.001,
                "optimizer": "adam",
                "scheduler": "step",
                "early_stopping_patience": 15
            }
        }

    def _get_frn_template(self) -> Dict[str, Any]:
        """Get FRN experiment template."""
        return {
            "description": "Computer vision experiment with Filter Response Network",
            "parameters": {
                "base_channels": {"type": "int", "default": 64, "description": "Base number of channels"},
                "num_residual_blocks": {"type": "int", "default": 3, "description": "Number of residual blocks"},
                "growth_rate": {"type": "int", "default": 32, "description": "Growth rate for dense blocks"},
                "dropout": {"type": "float", "default": 0.5, "description": "Dropout rate"},
                "frn_eps": {"type": "float", "default": 1e-6, "description": "Epsilon for FRN"}
            },
            "default_config": {
                "batch_size": 32,
                "epochs": 100,
                "learning_rate": 0.001,
                "optimizer": "adam",
                "scheduler": "reduce_on_plateau",
                "early_stopping_patience": 10
            }
        }