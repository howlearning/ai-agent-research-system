#!/usr/bin/env python3
"""
Test script to verify all imports work correctly.
"""

def test_imports():
    """Test importing all core modules."""
    try:
        # Test direct import of utils module
        from src.core.utils import (
            Message,
            MessageType,
            AgentMessage,
            TaskStatus
        )
        print("Utils imports successful")

        # Test creating a message
        msg = Message(
            message_type=MessageType.TASK,
            sender_id="test_agent",
            content={"test": "data"}
        )
        print(f"Message creation successful: {msg}")

        # Test core.utils module directly
        import src.core.utils as utils_module
        print("Core utils module import successful")

        print("\nAll core utils tests passed!")
        return True

    except ImportError as e:
        print(f"Import error: {e}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    test_imports()