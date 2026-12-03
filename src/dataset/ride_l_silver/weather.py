"""Select weather observations at RIDE-L context points."""

from __future__ import annotations

import pandas as pd

from src.dataset.ride_l_silver.selection import CONTEXT_OP_IDS


def build_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Keep all times for operational points in C."""
    return weather.loc[weather["op_id"].isin(CONTEXT_OP_IDS)].reset_index(drop=True)
