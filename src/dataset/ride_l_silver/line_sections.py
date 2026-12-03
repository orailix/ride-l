"""Trim line-section geometry to links between context operational points."""

from __future__ import annotations

import json

import pandas as pd

from src.dataset.ride_l_silver.selection import CONTEXT_OP_IDS


def build_line_sections(line_sections: pd.DataFrame) -> pd.DataFrame:
    """Keep each continuous run of successive matched C-to-C links.

    Null matches are geometry vertices, not operational-point boundaries. The
    coordinates and match array are sliced together to preserve their alignment.
    """
    rows: list[dict] = []
    for _, section in line_sections.iterrows():
        geometry = json.loads(section["geoshape"])
        coordinates = geometry["coordinates"]
        matches = list(section["matched_op_node_ids"])
        if geometry["type"] != "LineString" or len(coordinates) != len(matches):
            raise ValueError(
                f"Invalid geometry or match alignment in section {section['line_section_id']}."
            )

        matched = [(idx, int(value)) for idx, value in enumerate(matches) if pd.notna(value)]
        qualifying = [
            left[1] in CONTEXT_OP_IDS and right[1] in CONTEXT_OP_IDS
            for left, right in zip(matched[:-1], matched[1:])
        ]
        first_pair = None
        for pair_idx in range(len(qualifying) + 1):
            valid = pair_idx < len(qualifying) and qualifying[pair_idx]
            if valid and first_pair is None:
                first_pair = pair_idx
            if not valid and first_pair is not None:
                start = matched[first_pair][0]
                end = matched[pair_idx][0]
                new_row = section.to_dict()
                is_trimmed = start != 0 or end != len(coordinates) - 1
                if is_trimmed:
                    clipped = dict(geometry)
                    clipped["coordinates"] = coordinates[start : end + 1]
                    new_row["geoshape"] = json.dumps(clipped)
                    new_row["matched_op_node_ids"] = matches[start : end + 1]
                new_row["op_begin_id"] = matched[first_pair][1]
                new_row["op_end_id"] = matched[pair_idx][1]
                new_row["is_trimmed"] = is_trimmed
                rows.append(new_row)
                first_pair = None

    if not rows:
        empty = line_sections.iloc[0:0].copy()
        empty["is_trimmed"] = pd.Series(dtype=bool)
        return empty

    output = pd.DataFrame(rows, columns=list(line_sections.columns) + ["is_trimmed"])
    for column in ("op_begin_id", "op_end_id", "nb_tracks"):
        output[column] = output[column].astype(line_sections[column].dtype)
    return output.reset_index(drop=True)
