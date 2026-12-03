"""Build the RIDE-L Silver dataset from the published RIDE Silver release."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.dataset.ride_l_silver.download import downloaded_silver
from src.dataset.ride_l_silver.events import build_events, event_retention_mask
from src.dataset.ride_l_silver.journeys import build_journeys
from src.dataset.ride_l_silver.line_sections import build_line_sections
from src.dataset.ride_l_silver.node_links import build_node_links
from src.dataset.ride_l_silver.op_nodes import build_op_nodes
from src.dataset.ride_l_silver.selection import CONTEXT_OP_IDS, classify_journeys
from src.dataset.ride_l_silver.weather import build_weather


MONTHS = [f"{year}{month:02d}" for year in range(2023, 2026) for month in range(1, 13)]


def build_silver(
    *,
    tmp_root: Path = Path("tmp"),
    output_root: Path = Path("data/silver"),
) -> None:
    """Build all RIDE-L Silver tables from the published RIDE Silver data."""
    with downloaded_silver(tmp_root) as source_dir:
        print(f"[silver] downloaded RIDE Silver to {source_dir}")
        source_static_dir = source_dir / "static"
        ride_l_op_nodes = build_op_nodes(pd.read_parquet(source_static_dir / "op_nodes.parquet"))
        ride_l_line_sections = build_line_sections(
            pd.read_parquet(source_static_dir / "line_sections.parquet")
        )
        ride_l_node_links = build_node_links(
            pd.read_parquet(source_static_dir / "node_links.parquet")
        )
        ride_l_weather = build_weather(
            pd.read_parquet(
                source_static_dir / "weather.parquet",
                filters=[("op_id", "in", sorted(CONTEXT_OP_IDS))],
            )
        )
        retained_link_ids = set(int(link_id) for link_id in ride_l_node_links["link_id"])

        output_static_dir = output_root / "static"
        output_static_dir.mkdir(parents=True, exist_ok=True)
        for name, table in (
            ("op_nodes", ride_l_op_nodes),
            ("line_sections", ride_l_line_sections),
            ("node_links", ride_l_node_links),
            ("weather", ride_l_weather),
        ):
            table.to_parquet(output_static_dir / f"{name}.parquet", index=False)
            print(f"[silver] {name}: {len(table)} rows")

        output_events_dir = output_root / "events"
        output_journeys_dir = output_root / "journeys"
        output_events_dir.mkdir(parents=True, exist_ok=True)
        output_journeys_dir.mkdir(parents=True, exist_ok=True)
        for month in MONTHS:
            events = pd.read_parquet(
                source_dir / "events" / f"events_{month}.parquet",
            )
            journeys = pd.read_parquet(
                source_dir / "journeys" / f"journeys_{month}.parquet",
            )
            selection = classify_journeys(events, journeys)
            target_count = int(selection["is_target"].sum())
            context_count = len(selection) - target_count
            event_keep_mask = event_retention_mask(events, selection)
            ride_l_events = build_events(events, selection, keep_mask=event_keep_mask)
            ride_l_journeys = build_journeys(
                journeys,
                events,
                ride_l_events,
                selection,
                event_keep_mask,
                retained_link_ids,
            )
            ride_l_events.to_parquet(
                output_events_dir / f"events_{month}.parquet", index=False
            )
            ride_l_journeys.to_parquet(
                output_journeys_dir / f"journeys_{month}.parquet", index=False
            )
            print(
                f"[silver] {month}: {target_count} target, "
                f"{context_count} context, {len(ride_l_events)} events, "
                f"{int(ride_l_journeys['is_trimmed'].sum())} trimmed journeys"
            )

    print("[silver] temporary RIDE Silver download removed")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the complete RIDE-L Silver dataset."
    )
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=Path("tmp"),
        help="Directory used for the temporary RIDE Silver download.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/silver"),
        help="Directory for derived RIDE-L Silver tables.",
    )
    args = parser.parse_args()
    build_silver(tmp_root=args.tmp_root, output_root=args.output_root)


if __name__ == "__main__":
    main()
