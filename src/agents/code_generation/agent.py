"""
Code Generation Agent implementation.

This agent is responsible for generating code for machine learning models and experiments.
It supports generating code for various architectures like ProtoTNet and FRN.
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional, Set, Union
from datetime import datetime

from ..base import BaseAgent
from ...core.utils.models import (
    Message,
    MessageType,
    AgentMessage,
    TaskMessage,
    ResultMessage,
    TaskStatus
)


class CodeGenerationAgent(BaseAgent):
    """
    Agent for generating machine learning code.

    This agent can generate code for:
    - Neural network architectures (ProtoTNet, FRN)
    - Data preprocessing pipelines
    - Training scripts
    - Evaluation scripts
    - Experiment configurations
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        message_bus: Optional[Any] = None,
        host: str = "localhost",
        port: int = 6379,
        output_dir: str = "generated_code"
    ):
        """
        Initialize the Code Generation Agent.

        Args:
            agent_id: Unique identifier for the agent
            name: Human-readable name for the agent
            message_bus: Redis message bus instance
            host: Redis server host
            port: Redis server port
            output_dir: Directory to store generated code
        """
        super().__init__(
            agent_id=agent_id,
            name=name or "CodeGenerationAgent",
            message_bus=message_bus,
            host=host,
            port=port
        )

        # Initialize capabilities
        self.capabilities = {
            "code_generation",
            "model_architecture",
            "data_processing",
            "training_script",
            "evaluation_script",
            "experiment_config"
        }

        # Code generation parameters
        self.output_dir = output_dir
        self.templates_dir = os.path.join(os.path.dirname(__file__), "templates")
        self.generated_files: Dict[str, str] = {}

        # Supported frameworks and versions
        self.supported_frameworks = {
            "pytorch": "1.13.0",
            "tensorflow": "2.11.0",
            "keras": "2.11.0",
            "sklearn": "1.2.0"
        }

        # Templates for different code types
        self.code_templates = {
            "prototnet": {
                "architecture": self._get_prototnet_architecture_template(),
                "training": self._get_prototnet_training_template(),
                "evaluation": self._get_prototnet_evaluation_template(),
                "config": self._get_prototnet_config_template()
            },
            "frn": {
                "architecture": self._get_frn_architecture_template(),
                "training": self._get_frn_training_template(),
                "evaluation": self._get_frn_evaluation_template(),
                "config": self._get_frn_config_template()
            }
        }

        self.logger = logging.getLogger(f"{__name__}.{self.agent_id}")

    def setup(self):
        """Set up the Code Generation Agent."""
        self.logger.info("Setting up Code Generation Agent")

        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

        # Create templates directory if it doesn't exist
        os.makedirs(self.templates_dir, exist_ok=True)

        # Register capabilities
        for capability in self.capabilities:
            self.add_capability(capability)

        self.logger.info(f"Code Generation Agent setup complete. Output directory: {self.output_dir}")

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

            if task_type == "generate_model_code":
                result = self._generate_model_code(task_message.content)
            elif task_type == "generate_data_pipeline":
                result = self._generate_data_pipeline(task_message.content)
            elif task_type == "generate_training_script":
                result = self._generate_training_script(task_message.content)
            elif task_type == "generate_evaluation_script":
                result = self._generate_evaluation_script(task_message.content)
            elif task_type == "generate_experiment_config":
                result = self._generate_experiment_config(task_message.content)
            elif task_type == "list_supported_frameworks":
                result = self._list_supported_frameworks()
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
            status["generated_files"] = len(self.generated_files)
            status["supported_frameworks"] = self.supported_frameworks

            return AgentMessage(
                message_type=MessageType.STATUS,
                sender_id=self.agent_id,
                receiver_id=agent_message.sender_id,
                content=status
            )

        elif message_type == MessageType.DATA:
            # Handle data requests
            if content.get("action") == "get_templates":
                templates = self._get_available_templates()
                return AgentMessage(
                    message_type=MessageType.DATA,
                    sender_id=self.agent_id,
                    receiver_id=agent_message.sender_id,
                    content={"templates": templates}
                )

        return None

    def _generate_model_code(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate model code for specified architecture."""
        model_type = params.get("model_type", "prototnet")
        framework = params.get("framework", "pytorch")
        custom_params = params.get("parameters", {})

        if model_type not in self.code_templates:
            raise ValueError(f"Unsupported model type: {model_type}")

        if framework not in self.supported_frameworks:
            raise ValueError(f"Unsupported framework: {framework}")

        # Generate architecture code
        architecture_code = self._render_template(
            self.code_templates[model_type]["architecture"],
            {
                "model_type": model_type,
                "framework": framework,
                **custom_params
            }
        )

        # Save architecture file
        arch_file = os.path.join(self.output_dir, f"{model_type}_architecture.py")
        with open(arch_file, 'w') as f:
            f.write(architecture_code)
        self.generated_files[arch_file] = "architecture"

        return {
            "model_type": model_type,
            "framework": framework,
            "architecture_file": arch_file,
            "code_preview": architecture_code[:500] + "..." if len(architecture_code) > 500 else architecture_code
        }

    def _generate_data_pipeline(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate data preprocessing pipeline code."""
        framework = params.get("framework", "pytorch")
        data_type = params.get("data_type", "tabular")
        preprocessing_steps = params.get("preprocessing_steps", ["normalize", "standardize"])

        # Generate pipeline code based on framework and data type
        if framework == "pytorch":
            pipeline_code = self._generate_pytorch_pipeline(data_type, preprocessing_steps)
        elif framework == "tensorflow":
            pipeline_code = self._generate_tensorflow_pipeline(data_type, preprocessing_steps)
        else:
            pipeline_code = self._generate_sklearn_pipeline(data_type, preprocessing_steps)

        # Save pipeline file
        pipeline_file = os.path.join(self.output_dir, f"data_pipeline_{framework}.py")
        with open(pipeline_file, 'w') as f:
            f.write(pipeline_code)
        self.generated_files[pipeline_file] = "data_pipeline"

        return {
            "framework": framework,
            "data_type": data_type,
            "pipeline_file": pipeline_file,
            "preprocessing_steps": preprocessing_steps,
            "code_preview": pipeline_code[:500] + "..." if len(pipeline_code) > 500 else pipeline_code
        }

    def _generate_training_script(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate training script."""
        model_type = params.get("model_type", "prototnet")
        framework = params.get("framework", "pytorch")
        training_params = params.get("training_params", {})

        # Generate training script
        training_code = self._render_template(
            self.code_templates[model_type]["training"],
            {
                "model_type": model_type,
                "framework": framework,
                "output_dir": self.output_dir,
                **training_params
            }
        )

        # Save training file
        training_file = os.path.join(self.output_dir, f"{model_type}_training.py")
        with open(training_file, 'w') as f:
            f.write(training_code)
        self.generated_files[training_file] = "training"

        return {
            "model_type": model_type,
            "framework": framework,
            "training_file": training_file,
            "training_params": training_params,
            "code_preview": training_code[:500] + "..." if len(training_code) > 500 else training_code
        }

    def _generate_evaluation_script(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate evaluation script."""
        model_type = params.get("model_type", "prototnet")
        framework = params.get("framework", "pytorch")
        metrics = params.get("metrics", ["accuracy", "f1_score"])

        # Generate evaluation script
        evaluation_code = self._render_template(
            self.code_templates[model_type]["evaluation"],
            {
                "model_type": model_type,
                "framework": framework,
                "metrics": metrics,
                "output_dir": self.output_dir
            }
        )

        # Save evaluation file
        evaluation_file = os.path.join(self.output_dir, f"{model_type}_evaluation.py")
        with open(evaluation_file, 'w') as f:
            f.write(evaluation_code)
        self.generated_files[evaluation_file] = "evaluation"

        return {
            "model_type": model_type,
            "framework": framework,
            "metrics": metrics,
            "evaluation_file": evaluation_file,
            "code_preview": evaluation_code[:500] + "..." if len(evaluation_code) > 500 else evaluation_code
        }

    def _generate_experiment_config(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate experiment configuration."""
        experiment_type = params.get("experiment_type", "prototnet")
        config_params = params.get("config_params", {})

        # Generate config code
        config_code = self._render_template(
            self.code_templates[experiment_type]["config"],
            config_params
        )

        # Save config file
        config_file = os.path.join(self.output_dir, f"{experiment_type}_config.yaml")
        with open(config_file, 'w') as f:
            f.write(config_code)
        self.generated_files[config_file] = "config"

        return {
            "experiment_type": experiment_type,
            "config_file": config_file,
            "config_params": config_params,
            "config_preview": config_code[:500] + "..." if len(config_code) > 500 else config_code
        }

    def _list_supported_frameworks(self) -> Dict[str, Any]:
        """List all supported frameworks and their versions."""
        return {
            "frameworks": self.supported_frameworks,
            "supported_model_types": list(self.code_templates.keys()),
            "capabilities": list(self.capabilities)
        }

    def _get_available_templates(self) -> Dict[str, List[str]]:
        """Get available templates for each model type."""
        templates = {}
        for model_type, template_dict in self.code_templates.items():
            templates[model_type] = list(template_dict.keys())
        return templates

    def _render_template(self, template: str, params: Dict[str, Any]) -> str:
        """Render a template with provided parameters."""
        # Simple template rendering (in production, use Jinja2 or similar)
        result = template
        for key, value in params.items():
            result = result.replace(f"{{{{ {key} }}}}", str(value))
        return result

    def _generate_pytorch_pipeline(self, data_type: str, steps: List[str]) -> str:
        """Generate PyTorch data pipeline code."""
        imports = """import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class DataPipeline:
    def __init__(self, preprocessing_steps=None):
        self.preprocessing_steps = preprocessing_steps or []
        self.scalers = {}
"""

        preprocessing_code = ""
        for step in steps:
            if step == "normalize":
                preprocessing_code += """        if 'normalize' in self.preprocessing_steps:
            self.scalers['normalize'] = MinMaxScaler()
"""
            elif step == "standardize":
                preprocessing_code += """        if 'standardize' in self.preprocessing_steps:
            self.scalers['standardize'] = StandardScaler()
"""

        pipeline_code = f"""{imports}
{preprocessing_code}

    def preprocess_data(self, X, y=None):
        # Apply preprocessing steps
        if 'normalize' in self.preprocessing_steps:
            X = self.scalers['normalize'].fit_transform(X)

        if 'standardize' in self.preprocessing_steps:
            X = self.scalers['standardize'].fit_transform(X)

        return X, y

    def create_dataloader(self, X, y, batch_size=32, shuffle=True):
        X_tensor = torch.FloatTensor(X)
        if y is not None:
            y_tensor = torch.LongTensor(y)
            dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        else:
            dataset = torch.utils.data.TensorDataset(X_tensor)

        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
"""

        return pipeline_code

    def _generate_tensorflow_pipeline(self, data_type: str, steps: List[str]) -> str:
        """Generate TensorFlow data pipeline code."""
        return f"""import tensorflow as tf
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class DataPipeline:
    def __init__(self, preprocessing_steps=None):
        self.preprocessing_steps = preprocessing_steps or []
        self.scalers = {{}}

    def preprocess_data(self, X, y=None):
        # Apply preprocessing steps
        if 'normalize' in self.preprocessing_steps:
            self.scalers['normalize'] = MinMaxScaler()
            X = self.scalers['normalize'].fit_transform(X)

        if 'standardize' in self.preprocessing_steps:
            self.scalers['standardize'] = StandardScaler()
            X = self.scalers['standardize'].fit_transform(X)

        return X, y

    def create_dataset(self, X, y, batch_size=32):
        if y is not None:
            dataset = tf.data.Dataset.from_tensor_slices((X, y))
        else:
            dataset = tf.data.Dataset.from_tensor_slices(X)

        return dataset.batch(batch_size).shuffle(buffer_size=1024)
"""

    def _generate_sklearn_pipeline(self, data_type: str, steps: List[str]) -> str:
        """Generate scikit-learn data pipeline code."""
        return f"""from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier

class DataPipeline:
    def __init__(self, model_type='classification', preprocessing_steps=None):
        self.preprocessing_steps = preprocessing_steps or []
        self.model_type = model_type
        self.pipeline = None

    def create_pipeline(self):
        steps = []

        # Add preprocessing steps
        if 'normalize' in self.preprocessing_steps:
            steps.append(('normalize', MinMaxScaler()))

        if 'standardize' in self.preprocessing_steps:
            steps.append(('standardize', StandardScaler()))

        # Add model
        if self.model_type == 'classification':
            steps.append(('classifier', RandomForestClassifier()))
        elif self.model_type == 'regression':
            from sklearn.ensemble import RandomForestRegressor
            steps.append(('regressor', RandomForestRegressor()))

        self.pipeline = Pipeline(steps)
        return self.pipeline

    def fit(self, X, y):
        pipeline = self.create_pipeline()
        pipeline.fit(X, y)
        return pipeline
"""

    # ProtoTNet templates
    def _get_prototnet_architecture_template(self) -> str:
        """Get ProtoTNet architecture template."""
        return '''import torch
import torch.nn as nn
import torch.nn.functional as F

class ProtoTNet(nn.Module):
    """
    ProtoTNet: Prototype Network for Few-Shot Learning

    Args:
        input_dim: Input feature dimension
        prototype_dim: Prototype dimension
        num_classes: Number of output classes
        num_prototypes: Number of prototypes per class
    """

    def __init__(self, input_dim, prototype_dim, num_classes, num_prototypes=5):
        super(ProtoTNet, self).__init__()

        self.input_dim = input_dim
        self.prototype_dim = prototype_dim
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes

        # Encoder network
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, prototype_dim)
        )

        # Prototype layer
        self.prototypes = nn.Parameter(
            torch.randn(num_classes * num_prototypes, prototype_dim)
        )

        # Classification head
        self.classifier = nn.Linear(prototype_dim, num_classes)

    def forward(self, x):
        # Encode input
        encoded = self.encoder(x)

        # Compute distances to prototypes
        distances = self._compute_distances(encoded)

        # Classification
        logits = self.classifier(encoded)

        return {
            'logits': logits,
            'distances': distances,
            'encoded': encoded
        }

    def _compute_distances(self, encoded):
        """Compute distances to prototypes."""
        # Expand encoded for broadcasting
        encoded_expanded = encoded.unsqueeze(1)  # [batch, 1, dim]
        prototypes = self.prototypes.unsqueeze(0)  # [1, num_prototypes*classes, dim]

        # Compute Euclidean distance
        distances = torch.norm(encoded_expanded - prototypes, p=2, dim=2)

        return distances

    def update_prototypes(self, support_set, labels):
        """Update prototypes using support set."""
        with torch.no_grad():
            # Encode support set
            encoded = self.encoder(support_set)

            # Update prototypes
            for class_idx in range(self.num_classes):
                class_mask = (labels == class_idx)
                if class_mask.any():
                    class_prototypes = encoded[class_mask]
                    mean_prototype = class_prototypes.mean(dim=0)

                    # Update prototypes for this class
                    start_idx = class_idx * self.num_prototypes
                    end_idx = start_idx + self.num_prototypes
                    self.prototypes[start_idx:end_idx] = mean_prototype.unsqueeze(0).repeat(self.num_prototypes, 1)
'''

    def _get_prototnet_training_template(self) -> str:
        """Get ProtoTNet training template."""
        return '''import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

def train_prototnet(model, train_loader, val_loader, epochs=100, lr=0.001, device='cuda'):
    """
    Train ProtoTNet model.

    Args:
        model: ProtoTNet model
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Number of training epochs
        lr: Learning rate
        device: Device to use
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
            x, y = batch
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(x)
            loss = criterion(outputs['logits'], y)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Statistics
            train_loss += loss.item()
            _, predicted = outputs['logits'].max(1)
            train_total += y.size(0)
            train_correct += predicted.eq(y).sum().item()

        # Validation phase
        val_acc = validate_prototnet(model, val_loader, device)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_prototnet.pth')

        print(f'Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, Val Acc: {val_acc:.4f}')

    return model

def validate_prototnet(model, val_loader, device):
    """Validate ProtoTNet model."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in val_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)

            outputs = model(x)
            _, predicted = outputs['logits'].max(1)

            total += y.size(0)
            correct += predicted.eq(y).sum().item()

    return correct / total

def test_prototnet(model, test_loader, device):
    """Test ProtoTNet model."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)

            outputs = model(x)
            _, predicted = outputs['logits'].max(1)

            total += y.size(0)
            correct += predicted.eq(y).sum().item()

    accuracy = correct / total
    print(f'Test Accuracy: {accuracy:.4f}')

    return accuracy
'''

    def _get_prototnet_evaluation_template(self) -> str:
        """Get ProtoTNet evaluation template."""
        return '''import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_prototnet(model, test_loader, device, num_classes=10):
    """
    Evaluate ProtoTNet model with comprehensive metrics.

    Args:
        model: ProtoTNet model
        test_loader: Test data loader
        device: Device to use
        num_classes: Number of classes
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_distances = []

    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)

            outputs = model(x)

            # Store predictions and labels
            _, predicted = outputs['logits'].max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

            # Store distances to prototypes
            all_distances.append(outputs['distances'].cpu().numpy())

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Distance statistics
    all_distances = np.concatenate(all_distances, axis=0)
    min_distances = np.min(all_distances, axis=1)
    mean_distances = np.mean(all_distances, axis=1)

    # Plot results
    plot_results(all_labels, all_preds, cm, min_distances)

    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'confusion_matrix': cm,
        'min_distances': min_distances,
        'mean_distances': mean_distances,
        'predictions': all_preds,
        'true_labels': all_labels
    }

def plot_results(true_labels, predictions, cm, min_distances):
    """Plot evaluation results."""
    # Confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig('confusion_matrix.png')
    plt.close()

    # Distance distribution
    plt.figure(figsize=(10, 6))
    plt.hist(min_distances, bins=50, alpha=0.7, color='blue')
    plt.xlabel('Minimum Distance to Prototype')
    plt.ylabel('Frequency')
    plt.title('Distribution of Minimum Distances')
    plt.savefig('distance_distribution.png')
    plt.close()

def analyze_prototype_usage(model, test_loader, device):
    """Analyze prototype usage patterns."""
    model.eval()
    prototype_usage = np.zeros(len(model.prototypes))

    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)

            outputs = model(x)
            distances = outputs['distances']

            # Count which prototypes are used (minimum distance)
            min_proto_indices = torch.argmin(distances, dim=1)
            for idx in min_proto_indices:
                prototype_usage[idx] += 1

    return prototype_usage
'''

    def _get_prototnet_config_template(self) -> str:
        """Get ProtoTNet configuration template."""
        return '''# ProtoTNet Configuration

# Model Architecture
model:
  type: "prototnet"
  input_dim: 784  # For MNIST, adjust for your dataset
  prototype_dim: 64
  num_classes: 10  # Number of classes in your dataset
  num_prototypes: 5
  dropout: 0.3

# Training
training:
  batch_size: 32
  epochs: 100
  learning_rate: 0.001
  optimizer: "adam"
  weight_decay: 0.0001

# Data
data:
  dataset: "mnist"  # or "cifar10", "custom"
  train_split: 0.8
  val_split: 0.1
  test_split: 0.1
  augmentation: true
  normalization: true

# Few-Shot Learning
few_shot:
  n_way: 5
  k_shot: 1
  n_query: 15

# Evaluation
evaluation:
  metrics:
    - "accuracy"
    - "f1_score"
    - "precision"
    - "recall"
  save_predictions: true
  save_confusion_matrix: true

# Logging
logging:
  log_dir: "logs/prototnet"
  save_model: true
  save_best_only: true
  checkpoint_interval: 10

# Hardware
hardware:
  device: "cuda"  # or "cpu"
  num_workers: 4
  pin_memory: true
'''

    # FRN templates
    def _get_frn_architecture_template(self) -> str:
        """Get FRN architecture template."""
        return '''import torch
import torch.nn as nn
import torch.nn.functional as F

class FilterResponseNormalization(nn.Module):
    """
    Filter Response Normalization (FRN) Layer

    Args:
        num_features: Number of input features
        eps: Epsilon for numerical stability
        learnable: Whether to learn the parameters
    """

    def __init__(self, num_features, eps=1e-6, learnable=True):
        super(FilterResponseNormalization, self).__init__()

        self.eps = eps
        self.learnable = learnable
        self.num_features = num_features

        if learnable:
            self.gamma = nn.Parameter(torch.Tensor(num_features))
            self.beta = nn.Parameter(torch.Tensor(num_features))
            self.tau = nn.Parameter(torch.Tensor(num_features))

            # Initialize parameters
            nn.init.ones_(self.gamma)
            nn.init.zeros_(self.beta)
            nn.init.zeros_(self.tau)
        else:
            self.register_buffer('gamma', torch.ones(num_features))
            self.register_buffer('beta', torch.zeros(num_features))
            self.register_buffer('tau', torch.zeros(num_features))

    def forward(self, x):
        # Get input shape
        batch_size, num_channels, height, width = x.size()

        # Compute variance
        x_var = x.var(dim=[2, 3], keepdim=True)
        x_mean = x.mean(dim=[2, 3], keepdim=True)

        # Normalize
        norm_x = (x - x_mean) / torch.sqrt(x_var + self.eps)

        # Apply scaling
        if self.learnable:
            output = self.gamma.unsqueeze(-1).unsqueeze(-1) * norm_x + self.beta.unsqueeze(-1).unsqueeze(-1)
        else:
            output = self.gamma.unsqueeze(-1).unsqueeze(-1) * norm_x + self.beta.unsqueeze(-1).unsqueeze(-1)

        # Compute threshold
        if self.learnable:
            threshold = torch.abs(self.tau.unsqueeze(-1).unsqueeze(-1))
        else:
            threshold = torch.abs(self.tau.unsqueeze(-1).unsqueeze(-1))

        # Apply threshold
        output = torch.clamp(output, -threshold, threshold)

        return output

class FRNBlock(nn.Module):
    """FRN Block with conv, FRN, and activation."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(FRNBlock, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.frn = FilterResponseNormalization(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.frn(x)
        x = self.activation(x)
        return x

class FRNNet(nn.Module):
    """
    Filter Response Network (FRN) for image classification

    Args:
        num_classes: Number of output classes
        in_channels: Number of input channels
        base_channels: Base number of channels
    """

    def __init__(self, num_classes, in_channels=3, base_channels=64):
        super(FRNNet, self).__init__()

        self.in_channels = in_channels
        self.base_channels = base_channels

        # Initial conv
        self.conv1 = nn.Conv2d(in_channels, base_channels, 3, 1, 1, bias=False)
        self.frn1 = FilterResponseNormalization(base_channels)
        self.pool1 = nn.MaxPool2d(2)

        # Residual blocks
        self.res_blocks = nn.Sequential(
            FRNBlock(base_channels, base_channels),
            FRNBlock(base_channels, base_channels),
            FRNBlock(base_channels, base_channels * 2, stride=2),
            FRNBlock(base_channels * 2, base_channels * 2),
            FRNBlock(base_channels * 2, base_channels * 2),
            FRNBlock(base_channels * 2, base_channels * 4, stride=2),
            FRNBlock(base_channels * 4, base_channels * 4),
            FRNBlock(base_channels * 4, base_channels * 4),
        )

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(base_channels * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # Initial conv
        x = self.conv1(x)
        x = self.frn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # Residual blocks
        x = self.res_blocks(x)

        # Global pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        # Classification
        x = self.classifier(x)

        return x
'''

    def _get_frn_training_template(self) -> str:
        """Get FRN training template."""
        return '''import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

def train_frn(model, train_loader, val_loader, epochs=100, lr=0.001, device='cuda'):
    """
    Train FRN model.

    Args:
        model: FRN model
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Number of training epochs
        lr: Learning rate
        device: Device to use
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.1)

    best_val_acc = 0.0

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
            x, y = batch
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(x)
            loss = criterion(outputs, y)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Statistics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += y.size(0)
            train_correct += predicted.eq(y).sum().item()

        # Validation phase
        val_acc = validate_frn(model, val_loader, device)

        # Learning rate scheduling
        scheduler.step(val_acc)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_frn.pth')

        print(f'Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, Val Acc: {val_acc:.4f}')

    return model

def validate_frn(model, val_loader, device):
    """Validate FRN model."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in val_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)

            outputs = model(x)
            _, predicted = outputs.max(1)

            total += y.size(0)
            correct += predicted.eq(y).sum().item()

    return correct / total

def test_frn(model, test_loader, device):
    """Test FRN model."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)

            outputs = model(x)
            _, predicted = outputs.max(1)

            total += y.size(0)
            correct += predicted.eq(y).sum().item()

    accuracy = correct / total
    print(f'Test Accuracy: {accuracy:.4f}')

    return accuracy
'''

    def _get_frn_evaluation_template(self) -> str:
        """Get FRN evaluation template."""
        return '''import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

def evaluate_frn(model, test_loader, device, num_classes=10):
    """
    Evaluate FRN model with comprehensive metrics.

    Args:
        model: FRN model
        test_loader: Test data loader
        device: Device to use
        num_classes: Number of classes
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_features = []

    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)

            # Forward pass (get features before classifier)
            features = model.res_blocks(model.pool1(model.frn1(model.conv1(x))))
            features = model.global_pool(features)
            features = features.view(features.size(0), -1)

            # Get predictions
            outputs = model.classifier(features)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_features.extend(features.cpu().numpy())

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')

    # Classification report
    report = classification_report(all_labels, all_preds, target_names=[f'Class {i}' for i in range(num_classes)])

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Feature visualization
    visualize_features(np.array(all_features), np.array(all_labels), num_classes)

    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig('confusion_matrix.png')
    plt.close()

    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'true_labels': all_labels,
        'features': np.array(all_features)
    }

def visualize_features(features, labels, num_classes):
    """Visualize features using t-SNE."""
    # Use t-SNE to reduce dimensionality
    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features)

    # Plot
    plt.figure(figsize=(12, 10))
    colors = plt.cm.rainbow(np.linspace(0, 1, num_classes))

    for i in range(num_classes):
        mask = labels == i
        plt.scatter(features_2d[mask, 0], features_2d[mask, 1],
                   c=[colors[i]], label=f'Class {i}', alpha=0.6)

    plt.legend()
    plt.title('t-SNE Visualization of Features')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.savefig('feature_visualization.png')
    plt.close()

def analyze_activation_patterns(model, test_loader, device):
    """Analyze activation patterns in FRN layers."""
    model.eval()
    activations = []

    def hook_fn(module, input, output):
        activations.append(output.detach())

    # Register hooks
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, FilterResponseNormalization):
            hook = module.register_forward_hook(hook_fn)
            hooks.append(hook)

    # Forward pass
    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x = x.to(device)
            _ = model(x)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    # Analyze activations
    layer_stats = []
    for i, act in enumerate(activations):
        act_mean = act.mean().item()
        act_std = act.std().item()
        act_max = act.max().item()
        act_min = act.min().item()

        layer_stats.append({
            'layer': i,
            'mean': act_mean,
            'std': act_std,
            'max': act_max,
            'min': act_min,
            'range': act_max - act_min
        })

    return layer_stats
'''

    def _get_frn_config_template(self) -> str:
        """Get FRN configuration template."""
        return '''# FRN Configuration

# Model Architecture
model:
  type: "frn"
  num_classes: 10  # Number of classes in your dataset
  in_channels: 3   # Input channels (1 for grayscale, 3 for RGB)
  base_channels: 64 # Base number of channels

# Filter Response Normalization
frn:
  eps: 1e-6
  learnable: true

# Training
training:
  batch_size: 32
  epochs: 100
  learning_rate: 0.001
  optimizer: "adam"
  weight_decay: 0.0001
  scheduler:
    type: "reduce_on_plateau"
    patience: 5
    factor: 0.1

# Data
data:
  dataset: "cifar10"  # or "imagenet", "custom"
  train_split: 0.8
  val_split: 0.1
  test_split: 0.1
  augmentation: true
  normalization: true
  resize_size: 224

# Architecture
architecture:
  pooling: "max"
  activation: "relu"
  dropout: 0.5
  residual_blocks: 3

# Evaluation
evaluation:
  metrics:
    - "accuracy"
    - "f1_score"
    - "precision"
    - "recall"
    - "top5_accuracy"
  save_predictions: true
  save_confusion_matrix: true
  save_feature_visualization: true

# Logging
logging:
  log_dir: "logs/frn"
  save_model: true
  save_best_only: true
  checkpoint_interval: 10
  tensorboard: true

# Hardware
hardware:
  device: "cuda"  # or "cpu"
  num_workers: 4
  pin_memory: true
  mixed_precision: true

# Experiment
experiment:
  name: "FRN_Baseline"
  description: "Filter Response Network baseline experiment"
  tags: ["FRN", "Normalization", "Computer Vision"]
  seed: 42
'''