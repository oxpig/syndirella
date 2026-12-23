#!/usr/bin/env python3
"""
Constants module containing enumerators and constants used throughout syndirella.
"""

from enum import Enum, auto


class DatabaseSearchTool(Enum):
    """Enumerator for database search tools."""
    MANIFOLD = "manifold"
    ARTHOR = "arthor"
    HIPPO = "hippo"
    
    @classmethod
    def from_string(cls, value: str) -> 'DatabaseSearchTool':
        """Create DatabaseSearchTool from string value."""
        try:
            return cls(value.lower())
        except ValueError:
            raise ValueError(f"Invalid database search tool: {value}. Valid options: {[tool.value for tool in cls]}")
    
    def __str__(self) -> str:
        return self.value


class RetrosynthesisTool(Enum):
    """Enumerator for retrosynthesis tools."""
    MANIFOLD = "manifold"
    AIZYNTHFINDER = "aizynthfinder"
    
    @classmethod
    def from_string(cls, value: str) -> 'RetrosynthesisTool':
        """Create RetrosynthesisTool from string value."""
        try:
            return cls(value.lower())
        except ValueError:
            raise ValueError(f"Invalid retrosynthesis tool: {value}. Valid options: {[tool.value for tool in cls]}")
    
    def __str__(self) -> str:
        return self.value


# Default values
DEFAULT_DATABASE_SEARCH_TOOL = DatabaseSearchTool.ARTHOR
DEFAULT_RETROSYNTHESIS_TOOL = RetrosynthesisTool.AIZYNTHFINDER

# Default bounds of the atom-difference window (signed: product - scaffold).
# Defined here so the CLI can use them as argparse defaults and the pipeline
# can tell a deliberate setting from an untouched one. The window applies only
# to hand-run elaboration; --sampling ignores it entirely.
ATOM_DIFF_MIN_DEFAULT = 0
ATOM_DIFF_MAX_DEFAULT = 10
