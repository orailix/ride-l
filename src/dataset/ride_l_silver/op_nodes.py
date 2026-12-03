"""Select operational points in the RIDE-L context network."""

from __future__ import annotations

import pandas as pd

from src.dataset.ride_l_silver.selection import CONTEXT_OP_IDS


def build_op_nodes(op_nodes: pd.DataFrame) -> pd.DataFrame:
    """Keep the operational points in C, preserving source fields."""
    return op_nodes.loc[op_nodes["op_id"].isin(CONTEXT_OP_IDS)].reset_index(drop=True)
