"""Build RIDE-L journey summaries from selected Silver events."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.dataset.ride_l_silver.selection import JOURNEY_KEY


ERQUELINNES_OP_IDS = frozenset(
    {793, 683, 585, 1139, 744, 745, 412, 664, 1093, 371, 369}
)
COUVIN_OP_IDS = frozenset(
    {612, 133, 514, 288, 147, 976, 1207, 1254, 1295, 961, 2199, 798, 291}
)
def _target_journey_routes(
    events: pd.DataFrame, journeys: pd.DataFrame,
) -> dict[tuple[str, str], str]:
    """Assign each target to one branch using its full event sequence."""
    target_keys = pd.MultiIndex.from_frame(journeys.loc[journeys["is_target"], JOURNEY_KEY])
    event_keys = pd.MultiIndex.from_frame(events[JOURNEY_KEY])
    target_events = events.loc[event_keys.isin(target_keys)]
    op_ids = target_events["op_id"].to_numpy()

    records = {}
    for key, positions in target_events.groupby(JOURNEY_KEY, sort=False).indices.items():
        ops = op_ids[positions]
        visited = set(ops)
        on_erquelinnes = bool(visited & ERQUELINNES_OP_IDS)
        on_couvin = bool(visited & COUVIN_OP_IDS)
        if on_erquelinnes == on_couvin:
            raise ValueError(f"Target journey does not belong to exactly one route: {key}")
        route = "Erquelinnes" if on_erquelinnes else "Couvin"
        records[key] = route
    return records


def _trim_paths(
    original_paths: object,
    original_event_count: int,
    retained_positions: np.ndarray,
    retained_link_ids: set[int],
) -> tuple[list[list[int]], bool]:
    """Keep source path links available between retained event transitions."""
    if len(original_paths) != original_event_count - 1:
        raise ValueError("Original deduced_paths are not aligned with original events.")

    paths: list[list[int]] = []
    was_trimmed = len(retained_positions) != original_event_count
    for left, right in zip(retained_positions[:-1], retained_positions[1:]):
        if right != left + 1:
            # Intervening events were removed; -1 marks an unknown segment.
            paths.append([-1])
            was_trimmed = True
            continue
        original = [int(link_id) for link_id in original_paths[left]]
        kept = [link_id for link_id in original if link_id in retained_link_ids]
        paths.append(kept)
        was_trimmed |= len(kept) != len(original)
    return paths, was_trimmed


def build_journeys(
    journeys: pd.DataFrame,
    original_events: pd.DataFrame,
    ride_l_events: pd.DataFrame,
    selection: pd.DataFrame,
    event_keep_mask: np.ndarray,
    retained_link_ids: set[int],
) -> pd.DataFrame:
    """Summarize selected journeys and add their target route."""
    output = journeys.merge(
        selection[JOURNEY_KEY + ["is_target"]],
        on=JOURNEY_KEY,
        how="inner",
        sort=False,
        validate="one_to_one",
    )
    output["is_trimmed"] = False

    original_positions = original_events[JOURNEY_KEY].copy()
    original_positions["position"] = original_events.groupby(
        JOURNEY_KEY, sort=False
    ).cumcount()
    retained_positions = {
        key: group["position"].to_numpy(dtype="int64")
        for key, group in original_positions.loc[event_keep_mask].groupby(
            JOURNEY_KEY, sort=False
        )
    }
    original_counts = original_events.groupby(JOURNEY_KEY, sort=False).size()
    summaries = ride_l_events.groupby(JOURNEY_KEY, sort=False).agg(
        start_op_id=("op_id", "first"),
        end_op_id=("op_id", "last"),
        start_planned_ts=("planned_ts", "first"),
        end_planned_ts=("planned_ts", "last"),
        start_observed_ts=("observed_ts", "first"),
        end_observed_ts=("observed_ts", "last"),
        events_count=("event_type", "size"),
        max_delay_sec=("delay_sec", "max"),
        min_delay_sec=("delay_sec", "min"),
    )
    summary_columns = list(summaries.columns)

    for idx, row in output.loc[~output["is_target"]].iterrows():
        key = (row["train_id"], row["service_date"])
        for column in summary_columns:
            output.at[idx, column] = summaries.at[key, column]
        paths, was_trimmed = _trim_paths(
            row["deduced_paths"],
            int(original_counts.loc[key]),
            retained_positions[key],
            retained_link_ids,
        )
        output.at[idx, "deduced_paths"] = paths
        output.at[idx, "is_trimmed"] = was_trimmed

    columns = list(output.columns)
    columns.remove("is_target")
    columns.insert(columns.index("service_date") + 1, "is_target")
    output = output[columns]

    records = _target_journey_routes(original_events, selection)
    routes = pd.Series(pd.NA, index=output.index, dtype="string")
    for idx, row in output.loc[output["is_target"]].iterrows():
        routes.at[idx] = records[(row["train_id"], row["service_date"])]
    output.insert(output.columns.get_loc("is_target") + 1, "route", routes)
    return output
