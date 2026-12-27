"""Reference adapters and model-family interface implementations for src/apto_memory."""

from src.apto_adapters.jepa_sensor_adapter import (
    JEPASensorAdapter,
    embedding_distance,
    fsq_quantize,
    is_visual_noise,
)
from src.apto_adapters.llm_proposer import (
    HTTPModelTransport,
    LLMProposer,
    UniversalLLMProposer,
    extract_json_object,
)
from src.apto_adapters.mock_proposer import MockProposer, SymbolicSandboxAdapter
from src.apto_adapters.vlm_goal_adapter import GoalFalsifier, VLMGoalAdapter
from src.apto_adapters.workspace_cli_adapter import WORKSPACE_OPS, WorkspaceCLIAdapter

__all__ = [
    "GoalFalsifier",
    "HTTPModelTransport",
    "JEPASensorAdapter",
    "LLMProposer",
    "MockProposer",
    "SymbolicSandboxAdapter",
    "UniversalLLMProposer",
    "VLMGoalAdapter",
    "WORKSPACE_OPS",
    "WorkspaceCLIAdapter",
    "embedding_distance",
    "extract_json_object",
    "fsq_quantize",
    "is_visual_noise",
]
