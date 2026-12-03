"""Filter RIDE Silver events to the selected target and context journeys."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.dataset.ride_l_silver.selection import JOURNEY_KEY, context_event_mask


def event_retention_mask(events: pd.DataFrame, selection: pd.DataFrame) -> np.ndarray:
    """Mark events belonging in the RIDE-L Silver events table.

    ``events`` must be the complete, originally ordered monthly table so that
    context adjacency is evaluated before any event is removed.
    """
    roles = events[JOURNEY_KEY].merge(
        selection[JOURNEY_KEY + ["is_target"]],
        on=JOURNEY_KEY,
        how="left",
        sort=False,
        validate="many_to_one",
    )["is_target"]
    keep = roles.eq(True).to_numpy() | (
        roles.eq(False).to_numpy() & context_event_mask(events).to_numpy()
    )
    return keep


def build_events(
    events: pd.DataFrame,
    selection: pd.DataFrame,
    *,
    keep_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Keep all target events and the qualifying context events."""
    if keep_mask is None:
        keep_mask = event_retention_mask(events, selection)
    return events.loc[keep_mask].reset_index(drop=True)
