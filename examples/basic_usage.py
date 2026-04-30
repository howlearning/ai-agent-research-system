"""
Basic usage example for AI Agent Research System.

Demonstrates how to initialize the system, create agents, and submit tasks.
"""

import asyncio
import logging
import sys
import os

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.message_bus import RedisMessageBus
from src.core.config.manager import ConfigManager
from src.core.utils.models import (
    TaskStatus, AgentType, Task, Context, Result
)
from src.agents.code_generation import CodeGenerationAgent
from src.agents.experiment_orchestration import ExperimentOrchestrationAgent
from src.agents.log_analysis import LogAnalysisAgent
from src.agents.research_assistant import ResearchAssistantAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def demonstrate_code_generation():
    """Demonstrate using the Code Generation Agent."""
    print("\n" + "=" * 60)
    print("Code Generation Agent Demo")
    print("=" * 60)

    message_bus = RedisMessageBus()
    config_manager = ConfigManager("configs")

    agent = CodeGenerationAgent(
        agent_id="code_gen_demo",
        name="CodeGenerationAgent",
        message_bus=message_bus,
    )
    agent.setup()

    # Generate a ProtoTNet model
    print("\nGenerating ProtoTNet model code...")
    task = {
        "model_type": "prototnet",
        "framework": "pytorch",
        "parameters": {
            "input_dim": 784,
            "prototype_dim": 64,
            "num_classes": 10,
        },
    }

    result = agent._generate_model_code(task)
    if result:
        print(f"  [OK] Architecture file: {result.get('architecture_file', 'N/A')}")
        print(f"  [OK] Model type: {result.get('model_type', 'N/A')}")
    else:
        print("  [FAIL] Generation failed")

    return agent


async def demonstrate_experiment_orchestration():
    """Demonstrate using the Experiment Orchestration Agent."""
    print("\n" + "=" * 60)
    print("Experiment Orchestration Agent Demo")
    print("=" * 60)

    message_bus = RedisMessageBus()
    agent = ExperimentOrchestrationAgent(
        agent_id="exp_demo",
        name="ExperimentOrchestrationAgent",
        message_bus=message_bus,
    )
    agent.setup()

    # Create an experiment
    print("\nCreating experiment...")
    result = agent._create_experiment({
        "name": "prototnet_demo_exp",
        "type": "prototnet",
        "config": {
            "epochs": 10,
            "batch_size": 32,
            "learning_rate": 0.001,
        },
        "description": "Demo experiment for ProtoTNet",
    })
    print(f"  [OK] Experiment created: {result.get('experiment_id', 'N/A')}")

    # List experiments
    experiments = agent._list_experiments({})
    print(f"  [OK] Active experiments: {experiments.get('total', 0)}")

    return agent


async def main():
    """Main demonstration function."""
    print("=" * 60)
    print("AI Agent Research System - Basic Usage Demo")
    print("=" * 60)
    print("\nNote: Redis must be running for full functionality.")
    print("This demo shows agent capabilities without Redis dependency.\n")

    # Run demos
    code_agent = await demonstrate_code_generation()
    exp_agent = await demonstrate_experiment_orchestration()

    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Start Redis: docker run -d -p 6379:6379 redis:7-alpine")
    print("  2. Run API: uvicorn src.api.main:app --reload")
    print("  3. Visit API docs: http://localhost:8000/docs")
    print("  4. Check examples/prototnet_experiment.py for a full experiment example")


if __name__ == "__main__":
    asyncio.run(main())
