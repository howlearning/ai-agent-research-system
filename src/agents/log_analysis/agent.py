"""
Log Analysis Agent implementation.

This agent is responsible for analyzing logs from experiments and extracting insights.
It provides log parsing, pattern detection, anomaly detection, and visualization capabilities.
"""

import json
import logging
import os
import re
import time
from datetime import datetime, timedelta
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


class LogAnalysisAgent(BaseAgent):
    """
    Agent for analyzing experiment logs and extracting insights.

    This agent provides:
    - Log parsing and indexing
    - Pattern detection and extraction
    - Anomaly detection
    - Performance metrics extraction
    - Visualization of log data
    - Alert generation for issues
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        message_bus: Optional[Any] = None,
        host: str = "localhost",
        port: int = 6379,
        log_dir: str = "logs",
        analysis_dir: str = "analysis"
    ):
        """
        Initialize the Log Analysis Agent.

        Args:
            agent_id: Unique identifier for the agent
            name: Human-readable name for the agent
            message_bus: Redis message bus instance
            host: Redis server host
            port: Redis server port
            log_dir: Directory containing log files
            analysis_dir: Directory to store analysis results
        """
        super().__init__(
            agent_id=agent_id,
            name=name or "LogAnalysisAgent",
            message_bus=message_bus,
            host=host,
            port=port
        )

        # Initialize capabilities
        self.capabilities = {
            "log_parsing",
            "pattern_detection",
            "anomaly_detection",
            "metrics_extraction",
            "visualization",
            "alert_generation"
        }

        # Log management
        self.log_dir = log_dir
        self.analysis_dir = analysis_dir
        self.parsed_logs: Dict[str, List[Dict[str, Any]]] = {}
        self.log_patterns: Dict[str, List[Dict[str, Any]]] = {}
        self.anomalies: List[Dict[str, Any]] = []
        self.metrics: Dict[str, Dict[str, float]] = {}

        # Analysis configurations
        self.analyzers = {
            "performance": self._analyze_performance,
            "errors": self._analyze_errors,
            "convergence": self._analyze_convergence,
            "resource_usage": self._analyze_resource_usage
        }

        # Pattern detection
        self.pattern_templates = {
            "training_progress": [
                r"Epoch (\d+), loss: ([\d.]+)",
                r"Accuracy: ([\d.]+)%",
                r"Validation loss: ([\d.]+)"
            ],
            "model_metrics": [
                r"Test accuracy: ([\d.]+)",
                r"F1 score: ([\d.]+)",
                r"Precision: ([\d.]+)",
                r"Recall: ([\d.]+)"
            ],
            "error_patterns": [
                r"ERROR: (.+)",
                r"Exception: (.+)",
                r"Traceback (.+)",
                r"Failed to (.+)"
            ],
            "warnings": [
                r"WARNING: (.+)",
                r"(.*)warning(.*)",
                r"deprecated"
            ]
        }

        # Anomaly detection thresholds
        self.anomaly_thresholds = {
            "high_loss": 10.0,
            "low_accuracy": 0.1,
            "high_memory_usage": 0.9,
            "high_cpu_usage": 0.95,
            "stalled_training": 300  # seconds without improvement
        }

        # Alert configuration
        self.alert_rules = [
            {"type": "error_count", "threshold": 10, "severity": "high"},
            {"type": "convergence_stalled", "threshold": 600, "severity": "medium"},
            {"type": "resource_high", "threshold": 0.9, "severity": "high"}
        ]

        # Initialize directories
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(analysis_dir, exist_ok=True)

        self.logger = logging.getLogger(f"{__name__}.{self.agent_id}")

    def setup(self):
        """Set up the Log Analysis Agent."""
        self.logger.info("Setting up Log Analysis Agent")

        # Create analysis subdirectories
        subdirs = ["patterns", "anomalies", "metrics", "alerts", "visualizations"]
        for subdir in subdirs:
            os.makedirs(os.path.join(self.analysis_dir, subdir), exist_ok=True)

        # Register capabilities
        for capability in self.capabilities:
            self.add_capability(capability)

        # Load existing logs
        self._discover_logs()

        self.logger.info(f"Log Analysis Agent setup complete. Log directory: {log_dir}")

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
                message_type=MessageType.ERROR,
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

            if task_type == "parse_logs":
                result = self._parse_logs(task_message.content)
            elif task_type == "detect_patterns":
                result = self._detect_patterns(task_message.content)
            elif task_type == "detect_anomalies":
                result = self._detect_anomalies(task_message.content)
            elif task_type == "extract_metrics":
                result = self._extract_metrics(task_message.content)
            elif task_type == "generate_visualizations":
                result = self._generate_visualizations(task_message.content)
            elif task_type == "create_alerts":
                result = self._create_alerts(task_message.content)
            elif task_type == "analyze_experiment_logs":
                result = self._analyze_experiment_logs(task_message.content)
            elif task_type == "list_logs":
                result = self._list_logs(task_message.content)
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
            status["parsed_logs"] = len(self.parsed_logs)
            status["detected_patterns"] = sum(len(p) for p in self.log_patterns.values())
            status["anomalies"] = len(self.anomalies)

            return AgentMessage(
                message_type=MessageType.STATUS,
                sender_id=self.agent_id,
                receiver_id=agent_message.sender_id,
                content=status
            )

        elif message_type == MessageType.DATA:
            # Handle data requests
            if content.get("action") == "get_analysis_types":
                analysis_types = list(self.analyzers.keys())
                return AgentMessage(
                    message_type=MessageType.DATA,
                    sender_id=self.agent_id,
                    receiver_id=agent_message.sender_id,
                    content={"analysis_types": analysis_types}
                )

            elif content.get("action") == "get_pattern_templates":
                return AgentMessage(
                    message_type=MessageType.DATA,
                    sender_id=self.agent_id,
                    receiver_id=agent_message.sender_id,
                    content={"pattern_templates": self.pattern_templates}
                )

        return None

    def _discover_logs(self):
        """Discover log files in the log directory."""
        log_extensions = [".log", ".txt", ".out", ".err"]
        for root, dirs, files in os.walk(self.log_dir):
            for file in files:
                if any(file.endswith(ext) for ext in log_extensions):
                    log_path = os.path.join(root, file)
                    self.logger.info(f"Found log file: {log_path}")

    def _parse_logs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Parse log files and extract structured data."""
        log_files = params.get("log_files", [])
        if not log_files:
            # Parse all logs
            log_files = self._get_all_log_files()

        parsed_data = {}

        for log_file in log_files:
            if not os.path.exists(log_file):
                self.logger.warning(f"Log file not found: {log_file}")
                continue

            parsed_logs = []
            timestamp = datetime.now()

            try:
                with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                    for line_num, line in enumerate(f, 1):
                        # Parse timestamp
                        log_timestamp = self._extract_timestamp(line)
                        if not log_timestamp:
                            log_timestamp = timestamp

                        # Extract log level
                        log_level = self._extract_log_level(line)

                        # Parse line content
                        parsed_entry = {
                            "file": log_file,
                            "line_number": line_num,
                            "timestamp": log_timestamp,
                            "log_level": log_level,
                            "raw_line": line.strip(),
                            "extracted_data": {}
                        }

                        # Extract structured data based on patterns
                        for pattern_name, patterns in self.pattern_templates.items():
                            for pattern in patterns:
                                matches = re.findall(pattern, line, re.IGNORECASE)
                                if matches:
                                    parsed_entry["extracted_data"][pattern_name] = matches

                        parsed_logs.append(parsed_entry)

                # Store parsed data
                file_key = os.path.basename(log_file)
                parsed_data[file_key] = {
                    "file": log_file,
                    "entries": len(parsed_logs),
                    "parsed_at": timestamp.isoformat(),
                    "logs": parsed_logs
                }

                self.parsed_logs[file_key] = parsed_logs

                # Save parsed data
                parsed_file = os.path.join(self.analysis_dir, "parsed_logs", f"{file_key}.json")
                with open(parsed_file, 'w') as f:
                    json.dump(parsed_data[file_key], f, indent=2, default=str)

            except Exception as e:
                self.logger.error(f"Error parsing log file {log_file}: {e}")
                parsed_data[file_key] = {"error": str(e)}

        return {
            "parsed_files": list(parsed_data.keys()),
            "total_entries": sum(data.get("entries", 0) for data in parsed_data.values()),
            "parsed_data": parsed_data
        }

    def _detect_patterns(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Detect patterns in parsed logs."""
        log_files = params.get("log_files", list(self.parsed_logs.keys()))

        detected_patterns = {}
        pattern_summary = {}

        for log_file in log_files:
            if log_file not in self.parsed_logs:
                continue

            patterns = {
                "training_progress": [],
                "model_metrics": [],
                "error_patterns": [],
                "warnings": []
            }

            parsed_logs = self.parsed_logs[log_file]

            # Analyze each parsed log entry
            for entry in parsed_logs:
                for pattern_type, matches in entry.get("extracted_data", {}).items():
                    if pattern_type in patterns:
                        if isinstance(matches, list):
                            for match in matches:
                                patterns[pattern_type].append({
                                    "timestamp": entry["timestamp"],
                                    "line_number": entry["line_number"],
                                    "content": str(match)
                                })

            # Calculate pattern statistics
            pattern_summary[log_file] = {}
            for pattern_type, instances in patterns.items():
                pattern_summary[log_file][pattern_type] = len(instances)

                # Pattern frequency analysis
                if instances:
                    pattern_analysis = self._analyze_pattern_frequency(instances, pattern_type)
                    patterns[pattern_type].append({
                        "analysis": pattern_analysis
                    })

            detected_patterns[log_file] = patterns

        # Save patterns
        patterns_file = os.path.join(self.analysis_dir, "patterns", "detected_patterns.json")
        with open(patterns_file, 'w') as f:
            json.dump(detected_patterns, f, indent=2, default=str)

        self.log_patterns = detected_patterns

        return {
            "analyzed_files": list(detected_patterns.keys()),
            "pattern_summary": pattern_summary,
            "total_patterns": sum(sum(summary.values()) for summary in pattern_summary.values())
        }

    def _detect_anomalies(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Detect anomalies in log data."""
        log_files = params.get("log_files", list(self.parsed_logs.keys()))
        custom_thresholds = params.get("thresholds", {})

        # Merge custom thresholds with defaults
        thresholds = self.anomaly_thresholds.copy()
        thresholds.update(custom_thresholds)

        detected_anomalies = []

        for log_file in log_files:
            if log_file not in self.parsed_logs:
                continue

            parsed_logs = self.parsed_logs[log_file]

            # Extract metrics for anomaly detection
            metrics = self._extract_metrics_for_anomaly_detection(parsed_logs)

            # Check for various anomaly types
            anomalies = []

            # High loss anomaly
            if "training_progress" in metrics:
                recent_losses = [m["loss"] for m in metrics["training_progress"][-10:]]
                if recent_losses and max(recent_losses) > thresholds["high_loss"]:
                    anomalies.append({
                        "type": "high_loss",
                        "severity": "high",
                        "message": f"Training loss is too high: {max(recent_losses):.4f}",
                        "threshold": thresholds["high_loss"],
                        "value": max(recent_losses),
                        "timestamp": datetime.now()
                    })

            # Low accuracy anomaly
            if "model_metrics" in metrics:
                recent_accuracies = [m["accuracy"] for m in metrics["model_metrics"][-5:]]
                if recent_accuracies and min(recent_accuracies) < thresholds["low_accuracy"]:
                    anomalies.append({
                        "type": "low_accuracy",
                        "severity": "high",
                        "message": f"Accuracy is too low: {min(recent_accuracies):.4f}",
                        "threshold": thresholds["low_accuracy"],
                        "value": min(recent_accuracies),
                        "timestamp": datetime.now()
                    })

            # Stalled training anomaly
            if "training_progress" in metrics and len(metrics["training_progress"]) > 1:
                last_time = metrics["training_progress"][-1]["timestamp"]
                first_time = metrics["training_progress"][0]["timestamp"]
                time_diff = (last_time - first_time).total_seconds()

                if time_diff > thresholds["stalled_training"]:
                    anomalies.append({
                        "type": "stalled_training",
                        "severity": "medium",
                        "message": f"Training seems stalled for {time_diff:.0f} seconds",
                        "threshold": thresholds["stalled_training"],
                        "value": time_diff,
                        "timestamp": datetime.now()
                    })

            # Error count anomaly
            error_count = sum(1 for entry in parsed_logs if entry["log_level"] == "ERROR")
            if error_count > 0:
                anomalies.append({
                    "type": "error_count",
                    "severity": "high",
                    "message": f"Found {error_count} error(s) in logs",
                    "count": error_count,
                    "timestamp": datetime.now()
                })

            detected_anomalies.extend(anomalies)

        # Save anomalies
        anomalies_file = os.path.join(self.analysis_dir, "anomalies", "detected_anomalies.json")
        with open(anomalies_file, 'w') as f:
            json.dump({
                "anomalies": detected_anomalies,
                "detection_time": datetime.now().isoformat(),
                "thresholds": thresholds
            }, f, indent=2, default=str)

        self.anomalies = detected_anomalies

        return {
            "detected_anomalies": len(detected_anomalies),
            "anomalies_by_severity": self._count_anomalies_by_severity(detected_anomalies),
            "anomalies": detected_anomalies
        }

    def _extract_metrics(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Extract performance metrics from logs."""
        log_files = params.get("log_files", list(self.parsed_logs.keys()))

        extracted_metrics = {}

        for log_file in log_files:
            if log_file not in self.parsed_logs:
                continue

            metrics = {
                "training_progress": [],
                "model_metrics": [],
                "resource_usage": [],
                "custom_metrics": {}
            }

            parsed_logs = self.parsed_logs[log_file]

            for entry in parsed_logs:
                # Extract training progress metrics
                if "training_progress" in entry["extracted_data"]:
                    for match in entry["extracted_data"]["training_progress"]:
                        if "Epoch" in match and "loss" in match:
                            epoch_match = re.search(r"Epoch (\d+)", match)
                            loss_match = re.search(r"loss: ([\d.]+)", match)

                            if epoch_match and loss_match:
                                metrics["training_progress"].append({
                                    "epoch": int(epoch_match.group(1)),
                                    "loss": float(loss_match.group(1)),
                                    "timestamp": entry["timestamp"]
                                })

                # Extract model metrics
                if "model_metrics" in entry["extracted_data"]:
                    for match in entry["extracted_data"]["model_metrics"]:
                        if "Test accuracy" in match:
                            acc_match = re.search(r"accuracy: ([\d.]+)", match)
                            if acc_match:
                                metrics["model_metrics"].append({
                                    "accuracy": float(acc_match.group(1)),
                                    "timestamp": entry["timestamp"]
                                })

                # Extract resource usage metrics (if present)
                if "resource_usage" in entry["extracted_data"]:
                    for match in entry["extracted_data"]["resource_usage"]:
                        if "memory" in match.lower() or "cpu" in match.lower():
                            metrics["resource_usage"].append({
                                "info": match,
                                "timestamp": entry["timestamp"]
                            })

                # Extract custom metrics based on patterns
                for pattern, matches in entry["extracted_data"].items():
                    if pattern not in metrics and pattern not in ["training_progress", "model_metrics", "error_patterns", "warnings"]:
                        if pattern not in metrics["custom_metrics"]:
                            metrics["custom_metrics"][pattern] = []

                        for match in matches:
                            metrics["custom_metrics"][pattern].append({
                                "value": str(match),
                                "timestamp": entry["timestamp"]
                            })

            # Calculate aggregate metrics
            aggregate_metrics = self._calculate_aggregate_metrics(metrics)

            extracted_metrics[log_file] = {
                "raw_metrics": metrics,
                "aggregate_metrics": aggregate_metrics
            }

            # Save metrics
            metrics_file = os.path.join(self.analysis_dir, "metrics", f"{log_file}_metrics.json")
            with open(metrics_file, 'w') as f:
                json.dump(extracted_metrics[log_file], f, indent=2, default=str)

        self.metrics = extracted_metrics

        return {
            "extracted_metrics": len(extracted_metrics),
            "files_analyzed": list(extracted_metrics.keys()),
            "aggregate_summary": {
                file: data["aggregate_metrics"] for file, data in extracted_metrics.items()
            }
        }

    def _generate_visualizations(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate visualizations for log analysis results."""
        log_files = params.get("log_files", list(self.metrics.keys()))
        viz_types = params.get("visualization_types", ["training_progress", "metrics_trend", "anomaly_timeline"])

        generated_viz = {}

        for log_file in log_files:
            if log_file not in self.metrics:
                continue

            file_viz = {}

            for viz_type in viz_types:
                if viz_type == "training_progress":
                    viz_path = self._plot_training_progress(log_file)
                elif viz_type == "metrics_trend":
                    viz_path = self._plot_metrics_trend(log_file)
                elif viz_type == "anomaly_timeline":
                    viz_path = self._plot_anomaly_timeline(log_file)
                else:
                    continue

                if viz_path:
                    file_viz[viz_type] = viz_path

            if file_viz:
                generated_viz[log_file] = file_viz

        return {
            "generated_visualizations": sum(len(viz) for viz in generated_viz.values()),
            "files_visualized": list(generated_viz.keys()),
            "visualizations": generated_viz
        }

    def _create_alerts(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Create alerts based on log analysis."""
        log_files = params.get("log_files", list(self.parsed_logs.keys()))
        alert_rules = params.get("alert_rules", self.alert_rules)

        alerts = []

        for log_file in log_files:
            if log_file not in self.parsed_logs:
                continue

            parsed_logs = self.parsed_logs[log_file]

            # Check each alert rule
            for rule in alert_rules:
                rule_alerts = []

                if rule["type"] == "error_count":
                    error_count = sum(1 for entry in parsed_logs if entry["log_level"] == "ERROR")
                    if error_count >= rule["threshold"]:
                        rule_alerts.append({
                            "type": "error_count",
                            "severity": rule["severity"],
                            "message": f"High error count: {error_count} errors found",
                            "count": error_count,
                            "threshold": rule["threshold"],
                            "log_file": log_file,
                            "timestamp": datetime.now()
                        })

                elif rule["type"] == "convergence_stalled":
                    # Check if training progress indicates stalled convergence
                    progress_entries = []
                    for entry in parsed_logs:
                        if "training_progress" in entry["extracted_data"]:
                            for match in entry["extracted_data"]["training_progress"]:
                                if "loss" in match:
                                    progress_entries.append({
                                        "timestamp": entry["timestamp"],
                                        "loss": float(re.search(r"loss: ([\d.]+)", match).group(1))
                                    })

                    if progress_entries:
                        first_time = progress_entries[0]["timestamp"]
                        last_time = progress_entries[-1]["timestamp"]
                        time_diff = (last_time - first_time).total_seconds()

                        if time_diff >= rule["threshold"]:
                            rule_alerts.append({
                                "type": "convergence_stalled",
                                "severity": rule["severity"],
                                "message": f"Training stalled for {time_diff:.0f} seconds",
                                "duration": time_diff,
                                "threshold": rule["threshold"],
                                "log_file": log_file,
                                "timestamp": datetime.now()
                            })

                alerts.extend(rule_alerts)

        # Save alerts
        alerts_file = os.path.join(self.analysis_dir, "alerts", "generated_alerts.json")
        with open(alerts_file, 'w') as f:
            json.dump({
                "alerts": alerts,
                "generated_at": datetime.now().isoformat(),
                "rules_used": alert_rules
            }, f, indent=2, default=str)

        return {
            "total_alerts": len(alerts),
            "alerts_by_severity": self._count_alerts_by_severity(alerts),
            "alerts": alerts
        }

    def _analyze_experiment_logs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Perform comprehensive analysis of experiment logs."""
        experiment_id = params.get("experiment_id")
        log_files = params.get("log_files", [])

        if not log_files:
            # Find logs for the experiment
            experiment_logs = self._find_experiment_logs(experiment_id)
            log_files = experiment_logs

        # Run all analysis types
        analysis_results = {}

        # Parse logs
        parse_result = self._parse_logs({"log_files": log_files})
        analysis_results["parsing"] = parse_result

        # Detect patterns
        pattern_result = self._detect_patterns({"log_files": log_files})
        analysis_results["patterns"] = pattern_result

        # Detect anomalies
        anomaly_result = self._detect_anomalies({"log_files": log_files})
        analysis_results["anomalies"] = anomaly_result

        # Extract metrics
        metric_result = self._extract_metrics({"log_files": log_files})
        analysis_results["metrics"] = metric_result

        # Generate summary
        summary = self._generate_experiment_summary(analysis_results)
        analysis_results["summary"] = summary

        # Save comprehensive analysis
        analysis_file = os.path.join(self.analysis_dir, "comprehensive", f"{experiment_id}_analysis.json")
        with open(analysis_file, 'w') as f:
            json.dump(analysis_results, f, indent=2, default=str)

        return {
            "experiment_id": experiment_id,
            "analysis_results": analysis_results,
            "file_saved": analysis_file
        }

    def _list_logs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """List available log files."""
        log_files = self._get_all_log_files()

        # Filter by pattern if provided
        pattern = params.get("pattern")
        if pattern:
            log_files = [f for f in log_files if pattern in f]

        # Get file info
        log_info = []
        for log_file in log_files:
            try:
                stat = os.stat(log_file)
                log_info.append({
                    "path": log_file,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "parsed": log_file.replace("\\", "/").split("/")[-1] in self.parsed_logs
                })
            except Exception as e:
                log_info.append({
                    "path": log_file,
                    "error": str(e)
                })

        return {
            "log_files": log_info,
            "total_files": len(log_files),
            "parsed_files": sum(1 for info in log_info if info.get("parsed", False))
        }

    # Helper methods
    def _get_all_log_files(self) -> List[str]:
        """Get all log files in the log directory."""
        log_files = []
        log_extensions = [".log", ".txt", ".out", ".err"]

        for root, dirs, files in os.walk(self.log_dir):
            for file in files:
                if any(file.endswith(ext) for ext in log_extensions):
                    log_files.append(os.path.join(root, file))

        return log_files

    def _extract_timestamp(self, line: str) -> Optional[datetime]:
        """Extract timestamp from log line."""
        # Common timestamp patterns
        patterns = [
            r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})",
            r"(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2})",
            r"(\d{2}-\d{2} \d{2}:\d{2}:\d{2})",
            r"(\w{3} \d{2} \d{2}:\d{2}:\d{2})"
        ]

        for pattern in patterns:
            match = re.search(pattern, line)
            if match:
                timestamp_str = match.group(1)
                try:
                    # Try different formats
                    for fmt in ["%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%m-%d %H:%M:%S", "%b %d %H:%M:%S"]:
                        try:
                            return datetime.strptime(timestamp_str, fmt)
                        except ValueError:
                            continue
                except:
                    pass

        return None

    def _extract_log_level(self, line: str) -> str:
        """Extract log level from log line."""
        line_upper = line.upper()

        if "ERROR" in line_upper:
            return "ERROR"
        elif "WARNING" in line_upper or "WARN" in line_upper:
            return "WARNING"
        elif "INFO" in line_upper:
            return "INFO"
        elif "DEBUG" in line_upper:
            return "DEBUG"
        elif "TRACE" in line_upper:
            return "TRACE"
        else:
            return "UNKNOWN"

    def _analyze_pattern_frequency(self, patterns: List[Dict[str, Any]], pattern_type: str) -> Dict[str, Any]:
        """Analyze frequency of patterns."""
        if not patterns:
            return {}

        # Count by time period
        hourly_counts = {}
        daily_counts = {}

        for pattern in patterns:
            timestamp = pattern["timestamp"]

            # Hourly
            hour_key = timestamp.strftime("%Y-%m-%d %H:00")
            hourly_counts[hour_key] = hourly_counts.get(hour_key, 0) + 1

            # Daily
            day_key = timestamp.strftime("%Y-%m-%d")
            daily_counts[day_key] = daily_counts.get(day_key, 0) + 1

        return {
            "total_count": len(patterns),
            "hourly_distribution": hourly_counts,
            "daily_distribution": daily_counts,
            "peak_hour": max(hourly_counts.items(), key=lambda x: x[1])[0] if hourly_counts else None,
            "peak_day": max(daily_counts.items(), key=lambda x: x[1])[0] if daily_counts else None
        }

    def _extract_metrics_for_anomaly_detection(self, parsed_logs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Extract metrics specifically for anomaly detection."""
        metrics = {
            "training_progress": [],
            "model_metrics": []
        }

        for entry in parsed_logs:
            # Extract training progress
            if "training_progress" in entry["extracted_data"]:
                for match in entry["extracted_data"]["training_progress"]:
                    if "Epoch" in match and "loss" in match:
                        epoch_match = re.search(r"Epoch (\d+)", match)
                        loss_match = re.search(r"loss: ([\d.]+)", match)

                        if epoch_match and loss_match:
                            metrics["training_progress"].append({
                                "epoch": int(epoch_match.group(1)),
                                "loss": float(loss_match.group(1)),
                                "timestamp": entry["timestamp"]
                            })

            # Extract model metrics
            if "model_metrics" in entry["extracted_data"]:
                for match in entry["extracted_data"]["model_metrics"]:
                    if "Test accuracy" in match:
                        acc_match = re.search(r"accuracy: ([\d.]+)", match)
                        if acc_match:
                            metrics["model_metrics"].append({
                                "accuracy": float(acc_match.group(1)),
                                "timestamp": entry["timestamp"]
                            })

        return metrics

    def _count_anomalies_by_severity(self, anomalies: List[Dict[str, Any]]) -> Dict[str, int]:
        """Count anomalies by severity."""
        counts = {"high": 0, "medium": 0, "low": 0}
        for anomaly in anomalies:
            severity = anomaly.get("severity", "low")
            if severity in counts:
                counts[severity] += 1
        return counts

    def _calculate_aggregate_metrics(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate aggregate metrics from extracted metrics."""
        aggregates = {}

        # Training progress aggregates
        if metrics["training_progress"]:
            losses = [m["loss"] for m in metrics["training_progress"]]
            aggregates["training"] = {
                "avg_loss": sum(losses) / len(losses),
                "min_loss": min(losses),
                "max_loss": max(losses),
                "epochs_analyzed": len(losses)
            }

        # Model metrics aggregates
        if metrics["model_metrics"]:
            accuracies = [m["accuracy"] for m in metrics["model_metrics"]]
            aggregates["model"] = {
                "avg_accuracy": sum(accuracies) / len(accuracies),
                "max_accuracy": max(accuracies),
                "metrics_count": len(accuracies)
            }

        return aggregates

    def _plot_training_progress(self, log_file: str) -> Optional[str]:
        """Plot training progress metrics."""
        # This would use matplotlib to create plots
        # For now, return a placeholder path
        plot_path = os.path.join(self.analysis_dir, "visualizations", f"{log_file}_training_progress.png")
        return plot_path

    def _plot_metrics_trend(self, log_file: str) -> Optional[str]:
        """Plot metrics trend over time."""
        plot_path = os.path.join(self.analysis_dir, "visualizations", f"{log_file}_metrics_trend.png")
        return plot_path

    def _plot_anomaly_timeline(self, log_file: str) -> Optional[str]:
        """Plot anomaly timeline."""
        plot_path = os.path.join(self.analysis_dir, "visualizations", f"{log_file}_anomaly_timeline.png")
        return plot_path

    def _find_experiment_logs(self, experiment_id: str) -> List[str]:
        """Find logs related to a specific experiment."""
        # This would search for logs containing the experiment ID
        # For now, return empty list
        return []

    def _generate_experiment_summary(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a summary of experiment analysis."""
        summary = {
            "experiment_quality": "good",
            "key_findings": [],
            "recommendations": [],
            "overall_score": 0.0
        }

        # Analyze results
        if "anomalies" in analysis_results:
            anomaly_count = analysis_results["anomalies"].get("detected_anomalies", 0)
            if anomaly_count > 0:
                summary["experiment_quality"] = "needs_attention"
                summary["key_findings"].append(f"Found {anomaly_count} anomalies")
                summary["recommendations"].append("Review and address detected anomalies")

        if "metrics" in analysis_results:
            metrics = analysis_results["metrics"]
            if "aggregate_summary" in metrics:
                # Calculate overall score based on metrics
                for file, agg_data in metrics["aggregate_summary"].items():
                    if "training" in agg_data:
                        score = 1.0 - min(agg_data["training"]["avg_loss"] / 10.0, 1.0)
                        summary["overall_score"] = max(summary["overall_score"], score)

        return summary

    def _count_alerts_by_severity(self, alerts: List[Dict[str, Any]]) -> Dict[str, int]:
        """Count alerts by severity."""
        counts = {"high": 0, "medium": 0, "low": 0}
        for alert in alerts:
            severity = alert.get("severity", "low")
            if severity in counts:
                counts[severity] += 1
        return counts