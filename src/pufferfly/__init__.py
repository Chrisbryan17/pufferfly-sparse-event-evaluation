"""PufferFly: biologically constrained MaleCNS control experiments."""

from .artifact import GraphArtifact, GraphArrays
from .config import BrainConfig, ArenaConfig, ExperimentConfig
from .roles import Role

__all__ = [
    "GraphArtifact",
    "GraphArrays",
    "BrainConfig",
    "ArenaConfig",
    "ExperimentConfig",
    "Role",
]

__version__ = "0.1.0"
