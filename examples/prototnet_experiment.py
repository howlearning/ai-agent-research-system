"""
ProtoTNet Experiment Example.

Demonstrates setting up and running a ProtoTNet few-shot learning experiment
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
from src.agents.log_analysis import LogAnalysisAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def run_prototnet_experiment():
    """
    Run a complete ProtoTNet experiment workflow:
    1. Generate ProtoTNet model code
    2. Create experiment configuration
    3. Start experiment tracking
    """
    print("=" * 60)
    print("ProtoTNet Few-Shot Learning Experiment")
    print("=" * 60)

    # Step 1: Generate model code
    print("\n[Step 1] Generating ProtoTNet model code...")
    code_agent = CodeGenerationAgent(
        agent_id="prototnet_code_gen",
        message_bus=RedisMessageBus(),
    )
    code_agent.setup()

    model_code = code_agent._generate_model_code({
        "model_type": "prototnet",
        "framework": "pytorch",
        "parameters": {
            "input_dim": 784,
            "prototype_dim": 64,
            "num_classes": 10,
            "num_prototypes": 5,
        },
    })
    print(f"  [OK] Generated: {model_code.get('architecture_file', 'N/A')}")

    # Step 2: Create experiment
    print("\n[Step 2] Creating experiment configuration...")
    exp_agent = ExperimentOrchestrationAgent(
        agent_id="prototnet_exp",
        message_bus=RedisMessageBus(),
    )
    exp_agent.setup()

    experiment = exp_agent._create_experiment({
        "name": "prototnet_5way_5shot",
        "type": "prototnet",
        "description": "5-way 5-shot few-shot learning with ProtoTNet",
        "config": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.001,
            "optimizer": "adam",
        },
    })
    print(f"  [OK] Experiment: {experiment.get('experiment_id', 'N/A')}")
    print(f"  [OK] Status: {experiment.get('status', 'N/A')}")

    # Step 3: Hyperparameter optimization
    print("\n[Step 3] Running hyperparameter optimization...")
    best_params = exp_agent._optimize_hyperparameters({
        "experiment_id": experiment["experiment_id"],
        "strategy": "grid_search",
        "param_space": {
            "learning_rate": [0.0001, 0.001, 0.01],
            "prototype_dim": [32, 64, 128],
        },
        "n_trials": 5,
    })
    print(f"  [OK] Best hyperparameters: {best_params.get('best_hyperparameters', {})}")

    # Step 4: Generate training script
    print("\n[Step 4] Generating training script...")
    training_code = code_agent._generate_training_script({
        "model_type": "prototnet",
        "framework": "pytorch",
        "training_params": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.001,
        },
    })
    print(f"  [OK] Training script: {training_code.get('training_file', 'N/A')}")

    print("\n" + "=" * 60)
    print("ProtoTNet experiment setup complete!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - Model architecture code")
    print("  - Training script")
    print("  - Experiment configuration")
    print("  - Hyperparameter optimization results")


if __name__ == "__main__":
    asyncio.run(run_prototnet_experiment())
