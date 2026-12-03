# Source: https://github.com/orailix/ride/blob/7c197072b374d2ee0ace209a7ec61e165d02d572/src/dataset/gold/core_data.py
# RIDE-L changes: read is_target for Core sampling, export route/timetable metadata,
# and use the local YAML helper.
"""Gold benchmark core construction utilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset.gold.yaml_utils import write_yaml
from src.dataset.ride_l_silver.selection import JOURNEY_KEY
from src.dataset.gold.helpers import (
    TAIL_SAFETY_BUFFER_MIN,
    build_gold_eval_table,
    sample_train_test_snapshots,
)


JOURNEY_METADATA_COLUMNS = ["route", "is_known_timetable"]
TimetablePattern = tuple[tuple[int, str, int], ...]


def _month_range(start_day: str, end_day: str) -> list[str]:
    """Return YYYYMM month ids covering an inclusive day range."""
    start = pd.Timestamp(start_day).to_period("M")
    end = pd.Timestamp(end_day).to_period("M")
    return [p.strftime("%Y%m") for p in pd.period_range(start=start, end=end, freq="M")]


def _timetable_pattern(
    op_ids: np.ndarray, event_types: np.ndarray, planned_times_us: np.ndarray,
) -> TimetablePattern | None:
    """Keep stop events, departure clock time and relative planned timings.

    Input arrays follow the original event order. If the origin departure or
    destination arrival is missing, use the first or last recorded A/D event.
    Passing events and additional arrival/departure events at normal terminals
    do not contribute. Planned times are exact microseconds since midnight
    on the origin event's date, preserving departure time and overnight offsets.
    """
    first_visit_end = 1
    while first_visit_end < len(op_ids) and op_ids[first_visit_end] == op_ids[0]:
        first_visit_end += 1
    last_visit_start = len(op_ids) - 1
    while last_visit_start > 0 and op_ids[last_visit_start - 1] == op_ids[-1]:
        last_visit_start -= 1

    departures = np.flatnonzero(event_types[:first_visit_end] == "D")
    arrivals = np.flatnonzero(event_types[last_visit_start:] == "A")
    stop_events = np.flatnonzero(np.isin(event_types, ["A", "D"]))
    if len(stop_events) == 0:
        return None

    origin = int(departures[0]) if len(departures) else int(stop_events[0])
    destination = last_visit_start + int(arrivals[-1]) if len(arrivals) else int(stop_events[-1])
    stops_start = first_visit_end if len(departures) else origin + 1
    stops_end = last_visit_start if len(arrivals) else destination
    stops = [
        i for i in range(stops_start, stops_end)
        if event_types[i] in {"A", "D"}
    ]
    indices = sorted({origin, *stops, destination})
    departure_time_us = int(planned_times_us[origin] % (86400 * 1_000_000))
    return tuple(
        (int(op_ids[i]), str(event_types[i]), int(planned_times_us[i] - planned_times_us[origin]) + departure_time_us)
        for i in indices
    )


def _target_timetable_patterns(
    events: pd.DataFrame, journeys: pd.DataFrame,
) -> dict[tuple[str, str], TimetablePattern | None]:
    """Compute target timetable signatures in memory from ordered Silver events."""
    target_keys = pd.MultiIndex.from_frame(journeys.loc[journeys["is_target"], JOURNEY_KEY])
    event_keys = pd.MultiIndex.from_frame(events[JOURNEY_KEY])
    target_events = events.loc[event_keys.isin(target_keys)]
    op_ids = target_events["op_id"].to_numpy()
    event_types = target_events["event_type"].to_numpy()
    planned_times_us = target_events["planned_ts"].to_numpy(dtype="datetime64[us]").astype(np.int64)
    patterns = {
        key: _timetable_pattern(op_ids[positions], event_types[positions], planned_times_us[positions])
        for key, positions in target_events.groupby(JOURNEY_KEY, sort=False).indices.items()
    }
    return patterns


def build_journey_metadata(
    *, events_dir: Path, journeys_dir: Path, snapshot_config: dict,
) -> pd.DataFrame:
    """Classify timetables against all target journeys in Core's training dates.

    The reference uses service dates, including both configured boundary days,
    and is independent of sampled snapshots. Signatures remain in memory only.
    """
    months = sorted(set(
        _month_range(snapshot_config["start_train_day"], snapshot_config["end_train_day"])
        + _month_range(snapshot_config["start_test_day"], snapshot_config["end_test_day"])
    ))
    parts = []
    patterns = {}
    for month in months:
        journeys = pd.read_parquet(
            journeys_dir / f"journeys_{month}.parquet",
            columns=JOURNEY_KEY + ["is_target", "route"],
        )
        events = pd.read_parquet(
            events_dir / f"events_{month}.parquet",
            columns=JOURNEY_KEY + ["op_id", "event_type", "planned_ts"],
        )
        parts.append(journeys)
        patterns.update(_target_timetable_patterns(events, journeys))
    metadata = pd.concat(parts, ignore_index=True)
    dates = pd.to_datetime(metadata["service_date"], format="%d%b%Y")
    in_training = dates.between(
        pd.Timestamp(snapshot_config["start_train_day"]),
        pd.Timestamp(snapshot_config["end_train_day"]),
    )
    training_keys = metadata.loc[
        in_training & metadata["is_target"], JOURNEY_KEY
    ].itertuples(index=False, name=None)
    reference = {patterns[key] for key in training_keys if patterns[key] is not None}
    known = pd.Series(pd.NA, index=metadata.index, dtype="boolean")
    for idx, row in metadata.loc[metadata["is_target"]].iterrows():
        pattern = patterns[(row["train_id"], row["service_date"])]
        if pattern is not None:
            known.at[idx] = pattern in reference
    metadata["is_known_timetable"] = known
    return metadata


def add_eval_journey_metadata(
    eval_table: pd.DataFrame, journey_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Add classifications without changing evaluation keys, labels or row order."""
    output = eval_table.merge(
        journey_metadata[JOURNEY_KEY + JOURNEY_METADATA_COLUMNS],
        on=JOURNEY_KEY,
        how="left",
        sort=False,
    )
    columns = list(eval_table.columns)
    position = columns.index("service_date") + 1
    columns[position:position] = JOURNEY_METADATA_COLUMNS
    return output[columns]


def build_core_dataset(
    *,
    start_train_day: str,
    end_train_day: str,
    start_test_day: str,
    end_test_day: str,
    n_train: int,
    n_test: int,
    n_future: int,
    idle_time_beg: int,
    idle_time_end: int,
    output_root: Path,
    seed: int = 42,
    events_dir: Path = Path("data/silver/events"),
    journeys_dir: Path = Path("data/silver/journeys"),
    missing_event_placeholder: int = -1,
    build_train_eval_table: bool = False,
    show_progress: bool = True,
) -> None:
    """Build a Gold benchmark core and write its specification and eval tables.

    Args:
        start_train_day: First calendar day eligible for training snapshots.
        end_train_day: Last calendar day eligible for training snapshots.
        start_test_day: First calendar day eligible for test snapshots.
        end_test_day: Last calendar day eligible for test snapshots.
        n_train: Number of training snapshot timestamps to sample.
        n_test: Number of test snapshot timestamps to sample.
        n_future: Number of future events predicted for each active train.
        idle_time_beg: Minutes before journey start included in activity
            windows.
        idle_time_end: Minutes after journey end included in activity windows.
        output_root: Directory where the core specification, evaluation tables,
            and metadata are written.
        seed: Random seed used for snapshot sampling.
        events_dir: Directory containing monthly Silver event parquet files.
        journeys_dir: Directory containing monthly Silver journey parquet files.
        missing_event_placeholder: Operational point id used to mark padded
            future event slots.
        build_train_eval_table: Whether to also write a train evaluation table.
        show_progress: Whether to display progress bars while building tables.

    Returns:
        None. The function writes files under `output_root`.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_core_spec_output = output_root / "dataset_core_spec.yaml"
    test_eval_output = output_root / "test_eval_table.parquet"
    train_eval_output = output_root / "train_eval_table.parquet"
    metadata_output = output_root / "metadata.yaml"

    # Load journey boundaries for the months needed to sample active train/test
    # snapshot timestamps.
    months = sorted(
        set(
            _month_range(start_train_day, end_train_day)
            + _month_range(start_test_day, end_test_day)
        )
    )
    journeys = pd.concat(
        [
                pd.read_parquet(
                    journeys_dir / f"journeys_{month}.parquet",
                    columns=["service_date", "is_target", "start_observed_ts", "end_observed_ts", "start_planned_ts"],
                )
            for month in months
        ],
        ignore_index=True,
    )

    # Sample fixed snapshot timestamps and persist the core specification used
    # by all model-specific Gold builders.
    splits = sample_train_test_snapshots(
        start_train_day=start_train_day,
        end_train_day=end_train_day,
        start_test_day=start_test_day,
        end_test_day=end_test_day,
        n_train=n_train,
        n_test=n_test,
        seed=seed,
        journeys=journeys,
        idle_time_beg=idle_time_beg,
        idle_time_end=idle_time_end,
    )
    payload = {
        "start_train_day": start_train_day,
        "end_train_day": end_train_day,
        "start_test_day": start_test_day,
        "end_test_day": end_test_day,
        "n_train": n_train,
        "n_test": n_test,
        "n_future": n_future,
        "idle_time_beg": idle_time_beg,
        "idle_time_end": idle_time_end,
        "tail_safety_buffer_min": TAIL_SAFETY_BUFFER_MIN,
        "seed": seed,
        **splits,
    }
    write_yaml(dataset_core_spec_output, payload)
    print(
        f"[gold_core] Wrote dataset core spec to {dataset_core_spec_output} "
        f"(train={len(splits['train_snapshots'])}, test={len(splits['test_snapshots'])})"
    )

    # Materialize the standardized evaluation reference table for the test split
    # and optionally for the train split.
    gold_eval = build_gold_eval_table(
        events_dir=events_dir,
        journeys_dir=journeys_dir,
        snapshot_config=payload,
        missing_event_placeholder=missing_event_placeholder,
        build_train_eval_table=build_train_eval_table,
        show_progress=show_progress,
    )
    journey_metadata = build_journey_metadata(
        events_dir=events_dir, journeys_dir=journeys_dir, snapshot_config=payload,
    )
    add_eval_journey_metadata(gold_eval["test_eval_table"], journey_metadata).to_parquet(
        test_eval_output, index=False
    )
    if build_train_eval_table:
        add_eval_journey_metadata(gold_eval["train_eval_table"], journey_metadata).to_parquet(
            train_eval_output, index=False
        )
    print(f"[gold_core] Wrote gold eval tables to {output_root}")

    # Record the inputs, parameters, outputs, and row counts for reproducibility.
    metadata = {
        "created_at_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        "inputs": {
            "events_dir": str(events_dir),
            "journeys_dir": str(journeys_dir),
        },
        "parameters": {
            "start_train_day": start_train_day,
            "end_train_day": end_train_day,
            "start_test_day": start_test_day,
            "end_test_day": end_test_day,
            "n_train": int(n_train),
            "n_test": int(n_test),
            "n_future": int(n_future),
            "idle_time_beg": int(idle_time_beg),
            "idle_time_end": int(idle_time_end),
            "tail_safety_buffer_min": int(TAIL_SAFETY_BUFFER_MIN),
            "missing_event_placeholder": int(missing_event_placeholder),
            "seed": int(seed),
            "build_train_eval_table": bool(build_train_eval_table),
        },
        "outputs": {
            "dataset_core_spec_path": str(dataset_core_spec_output),
            "test_eval_table_path": str(test_eval_output),
            "train_eval_table_path": str(train_eval_output) if build_train_eval_table else None,
        },
        "counts": {
            "n_train_snapshots": int(len(splits["train_snapshots"])),
            "n_test_snapshots": int(len(splits["test_snapshots"])),
            "n_test_eval_rows": int(len(gold_eval["test_eval_table"])),
            "n_train_eval_rows": int(len(gold_eval["train_eval_table"])) if build_train_eval_table else 0,
        },
    }
    write_yaml(metadata_output, metadata)
    print(f"[gold_core] Wrote metadata to {metadata_output}")
