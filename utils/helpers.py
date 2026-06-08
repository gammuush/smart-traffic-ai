"""
utils/helpers.py
----------------
Helper functions for paths, SUMO checks, seeds, and computations.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Optional
import numpy as np

def set_seed(seed: int = 42) -> None:
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch seeds are configured inside agent if torch is available
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def check_sumo() -> Optional[str]:
    """
    Checks if SUMO_HOME is configured and returns the path to SUMO tools directory.
    Returns None if SUMO is not found.
    """
    if "SUMO_HOME" in os.environ:
        sumo_tools = Path(os.environ["SUMO_HOME"]) / "tools"
        if sumo_tools.exists():
            if str(sumo_tools) not in sys.path:
                sys.path.append(str(sumo_tools))
            return str(sumo_tools)
    
    # Try typical paths
    typical_paths = [
        Path("C:/Program Files (x86)/DLR/SUMO/tools"),
        Path("C:/Program Files/DLR/SUMO/tools"),
        Path("/usr/share/sumo/tools"),
        Path("/usr/local/share/sumo/tools")
    ]
    for path in typical_paths:
        if path.exists():
            os.environ["SUMO_HOME"] = str(path.parent)
            if str(path) not in sys.path:
                sys.path.append(str(path))
            return str(path)

    return None


def get_sumo_binary(use_gui: bool = False) -> str:
    """Returns the executable name/path for SUMO depending on GUI preference."""
    if check_sumo() is not None:
        binary = "sumo-gui" if use_gui else "sumo"
        # On Windows, add .exe extension if needed
        if sys.platform.startswith("win"):
            return f"{binary}.exe"
        return binary
    raise RuntimeError("SUMO is not installed or SUMO_HOME is not set.")
