"""Select target and context journeys from the original RIDE Silver tables."""

from __future__ import annotations

import pandas as pd


JOURNEY_KEY = ["train_id", "service_date"]

TARGET_OP_IDS = frozenset(
    {
        259, 1589, 693, 793, 683, 585, 1139, 744, 745, 412, 664, 1093,
        371, 369, 612, 133, 514, 288, 147, 976, 1207, 1254, 1295,
        961, 2199, 798, 291,
    }
)
ADDED_CONTEXT_OP_IDS = frozenset({791, 281, 258, 2027, 1561})
CONTEXT_OP_IDS = TARGET_OP_IDS | ADDED_CONTEXT_OP_IDS
TARGET_RELATIONS = frozenset(
    {"L C4", "L C3-1", "L C3-2", "P", "S64", "S63", "L S63-1", "L S63-2"}
)


def context_event_mask(events: pd.DataFrame) -> pd.Series:
    """Mark T events and added C-point events directly adjacent to a T event.

    Events must retain their original order within each journey. Neighbours are
    determined before any events are removed.
    """
    in_target = events["op_id"].isin(TARGET_OP_IDS)
    in_added_context = events["op_id"].isin(ADDED_CONTEXT_OP_IDS)
    neighbours = events[JOURNEY_KEY].copy()
    neighbours["in_target"] = in_target
    grouped = neighbours.groupby(JOURNEY_KEY, sort=False)["in_target"]
    adjacent_to_target = grouped.shift(1, fill_value=False) | grouped.shift(
        -1, fill_value=False
    )
    return in_target | (in_added_context & adjacent_to_target)


def classify_journeys(events: pd.DataFrame, journeys: pd.DataFrame) -> pd.DataFrame:
    """Return retained journey keys with ``is_target`` set for each one.

    Every recorded event counts, including arrival, departure, and pass events.
    Classification uses the full events table and original relation labels.
    """
    if journeys.duplicated(JOURNEY_KEY).any():
        raise ValueError("Journeys must be unique by (train_id, service_date).")

    in_target = events["op_id"].isin(TARGET_OP_IDS)
    retained_context = context_event_mask(events)
    event_stats = events[JOURNEY_KEY].copy()
    event_stats["in_target"] = in_target
    event_stats["retained_context"] = retained_context
    stats = event_stats.groupby(JOURNEY_KEY, sort=False).agg(
        all_in_target=("in_target", "all"),
        target_events=("in_target", "sum"),
        retained_context_events=("retained_context", "sum"),
    )
    distinct_target_points = (
        events.loc[in_target, JOURNEY_KEY + ["op_id"]]
        .groupby(JOURNEY_KEY, sort=False)["op_id"]
        .nunique()
    )
    stats["distinct_target_points"] = distinct_target_points.reindex(
        stats.index, fill_value=0
    )

    candidates = journeys[JOURNEY_KEY + ["train_relation"]].merge(
        stats.reset_index(), on=JOURNEY_KEY, how="inner", validate="one_to_one"
    )
    if len(candidates) != len(stats):
        raise ValueError("Event journeys and journey summaries do not have the same keys.")

    is_target = (
        candidates["train_relation"].isin(TARGET_RELATIONS)
        & candidates["all_in_target"]
        & (candidates["distinct_target_points"] >= 2)
    )
    is_context = (
        ~is_target
        & (candidates["retained_context_events"] >= 2)
        & (candidates["target_events"] >= 1)
    )
    selected = candidates.loc[is_target | is_context, JOURNEY_KEY].copy()
    selected["is_target"] = is_target.loc[selected.index].to_numpy(dtype=bool)
    return selected.reset_index(drop=True)
