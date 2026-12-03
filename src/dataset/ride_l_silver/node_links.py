"""Select original node links within the RIDE-L context network."""

from __future__ import annotations

import pandas as pd

from src.dataset.ride_l_silver.selection import CONTEXT_OP_IDS


def build_node_links(node_links: pd.DataFrame) -> pd.DataFrame:
    """Keep C-to-C links, including their original link identifiers."""
    keep = node_links["u_node_id"].isin(CONTEXT_OP_IDS) & node_links[
        "v_node_id"
    ].isin(CONTEXT_OP_IDS)
    return node_links.loc[keep].reset_index(drop=True)
