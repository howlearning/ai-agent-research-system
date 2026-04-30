"""
FRN (Filter Response Network) Experiment Example.

Demonstrates setting up an FRN image classification experiment
using the AI Agent Research System.
"""

import asyncio
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.message_bus import RedisMessageBus
from src.agents.code_generation import CodeGenerationAgent
from src.agents.experiment_orchestration import ExperimentOrchestrationAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def run_frn_experiment():
    """
    Run a complete FRN experiment workflow:
    1. Generate FRN model code
    2. Create experiment with image classification config
    3. Set up evaluation pipeline
    """
    print("=" * 60)
    print("FRN Image Classification Experiment")
    print("=" * 60)

    # Step 1: Generate FRN model code
    print("\n[Step 1] Generating FRN model code...")
    code_agent = CodeGenerationAgent(
        agent_id="frn_code_gen",
        message_bus=RedisMessageBus(),
    )
    code_agent.setup()

    model_code = code_agent._generate_model_code({
        "model_type": "frn",
        "framework": "pytorch",
        "parameters": {
            "num_classes": 10,
            "in_channels": 3,
            "base_channels": 64,
        },
    })
    print(f"  [OK] FRN architecture: {model_code.get('architecture_file', 'N/A')}")

    # Step 2: Create FRN experiment
    print("\n[Step 2] Creating FRN experiment...")
    exp_agent = ExperimentOrchestrationAgent(
        agent_id="frn_exp",
        message_bus=RedisMessageBus(),
    )
    exp_agent.setup()

    experiment = exp_agent._create_experiment({
        "name": "frn_cifar10",
        "type": "frn",
        "description": "FRN image classification on CIFAR-10",
        "config": {
            "epochs": 200,
            "batch_size": 64,
            "learning_rate": 0.001,
            "optimizer": "adam",
            "scheduler": "reduce_on_plateau",
            "early_stopping_patience": 15,
        },
    })
    print(f"  [OK] Experiment: {experiment.get('experiment_id', 'N/A')}")

    # Step 3: Generate evaluation script
    print("\n[Step 3] Generating evaluation script...")
    eval_code = code_agent._generate_evaluation_script({
        "model_type": "frn",
        "framework": "pytorch",
        "metrics": ["accuracy", "f1_score", "precision", "recall"],
    })
    print(f"  [OK] Evaluation script: {eval_code.get('evaluation_file', 'N/A')}")

    # Step 4: Random search hyperparameter optimization
    print("\n[Step 4] Running hyperparameter optimization (random search)...")
    best_params = exp_agent._optimize_hyperparameters({
        "experiment_id": experiment["experiment_id"],
        "strategy": "random_search",
        "param_space": {
            "learning_rate": [0.0001, 0.001, 0.01],
            "batch_size": [16, 32, 64],
            "dropout_rate": [0.0, 0.3, 0.5],
        },
        "n_trials": 10,
    })
    print(f"  [OK] Best hyperparameters: {best_params.get('best_hyperparameters', {})}")

    print("\n" + "=" * 60)
    print("FRN experiment setup complete!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - FRN model architecture (with FilterResponseNormalization)")
    print("  - Training script with learning rate scheduling")
    print("  - Evaluation script with comprehensive metrics")
    print("  - Hyperparameter optimization results")
    print("\nKey features:")
    print("  - Filter Response Normalization layers")
    print("  - Residual blocks with FRN")
    print("  - t-SNE feature visualization")
    print("  - Activation pattern analysis")


if __name__ == "__main__":
    asyncio.run(run_frn_experiment())
