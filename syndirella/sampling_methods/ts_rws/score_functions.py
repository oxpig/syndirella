#!/usr/bin/env python3
"""
Score functions for evaluating molecules based on descriptors.

This module provides various scoring functions that take molecular descriptors
and return scores. Functions can handle both single molecules and lists of molecules.
"""

import logging
from typing import Union, List, Dict, Any, Optional
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def simple_sum_score(descriptors: Union[NDArray, List[NDArray]]) -> Union[float, NDArray]:
    """
    Simple score function: sum of descriptor values.
    
    Args:
        descriptors: Single descriptor array or list of descriptor arrays
        
    Returns:
        Score(s) as float or array of floats
    """
    if isinstance(descriptors, list):
        return np.array([np.sum(desc) for desc in descriptors])
    return float(np.sum(descriptors))

# Dictionary mapping function names to functions for easy access
SCORE_FUNCTIONS: Dict[str, callable] = {
    'sum': simple_sum_score,
}

def get_score_function(name: str) -> callable:
    """
    Get a score function by name.
    
    Args:
        name: Name of the score function
        
    Returns:
        Score function callable
        
    Raises:
        ValueError: If function name is not found
    """
    if name not in SCORE_FUNCTIONS:
        raise ValueError(f"Unknown score function: {name}. Available: {list(SCORE_FUNCTIONS.keys())}")
    return SCORE_FUNCTIONS[name]

