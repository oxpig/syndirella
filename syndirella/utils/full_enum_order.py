"""
Read and report on full-enumeration reactant order JSON.

The JSON is written by SlipperSynthesizer during full-enumeration product generation.
Use this module to map placement chunk indices to (r1, r2) tiles and to validate
that the order file is consistent.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_full_enum_reactant_order(path: str | Path) -> Dict[str, Any]:
    """Load a full_enum_reactant_order.json file. Raises FileNotFoundError or json.JSONDecodeError."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Order file not found: {path}")
    with open(path) as f:
        return json.load(f)


def validate_order_consistent(order: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Check that the order dict is well-formed and self-consistent.
    Returns (ok, list of error messages).
    """
    errors: List[str] = []
    if "tile_size" not in order or not isinstance(order["tile_size"], (int, float)):
        errors.append("Missing or invalid 'tile_size'")
    if "r1_count" not in order or not isinstance(order["r1_count"], (int, float)):
        errors.append("Missing or invalid 'r1_count'")
    if "r2_count" not in order or not isinstance(order["r2_count"], (int, float)):
        errors.append("Missing or invalid 'r2_count'")
    if "r1_order" not in order or not isinstance(order["r1_order"], list):
        errors.append("Missing or invalid 'r1_order'")
    if "r2_order" not in order or not isinstance(order["r2_order"], list):
        errors.append("Missing or invalid 'r2_order'")
    if "tile_order" not in order or not isinstance(order["tile_order"], list):
        errors.append("Missing or invalid 'tile_order'")
    if errors:
        return (False, errors)
    n_r1 = int(order["r1_count"])
    n_r2 = int(order["r2_count"])
    tile_size = int(order["tile_size"])
    if len(order["r1_order"]) != n_r1:
        errors.append(f"r1_order length {len(order['r1_order'])} != r1_count {n_r1}")
    if len(order["r2_order"]) != n_r2:
        errors.append(f"r2_order length {len(order['r2_order'])} != r2_count {n_r2}")
    for t, pair in enumerate(order["tile_order"]):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            errors.append(f"tile_order[{t}] invalid: expected [i, j]")
    return (len(errors) == 0, errors)


def _products_per_tile(order: Dict[str, Any]) -> List[int]:
    """Return number of product rows (r1×r2 combinations) for each tile in tile_order."""
    tile_size = int(order["tile_size"])
    r1_count = int(order["r1_count"])
    r2_count = int(order["r2_count"])
    counts: List[int] = []
    for i, j in order["tile_order"]:
        i, j = int(i), int(j)
        r1_lo = i * tile_size
        r1_hi = min((i + 1) * tile_size, r1_count)
        r2_lo = j * tile_size
        r2_hi = min((j + 1) * tile_size, r2_count)
        counts.append((r1_hi - r1_lo) * (r2_hi - r2_lo))
    return counts


def get_tile_for_product_index(order: Dict[str, Any], product_index: int) -> Optional[Tuple[int, int, int, int, int]]:
    """
    Map a product row index (0-based) to its tile and position within the tile.
    Returns (tile_index, tile_i, tile_j, row_in_tile, total_products_in_tile) or None if out of range.
    """
    counts = _products_per_tile(order)
    total = sum(counts)
    if product_index < 0 or product_index >= total:
        return None
    acc = 0
    for tile_idx, count in enumerate(counts):
        if product_index < acc + count:
            row_in_tile = product_index - acc
            i, j = order["tile_order"][tile_idx]
            return (tile_idx, int(i), int(j), row_in_tile, count)
        acc += count
    return None


def placement_chunk_to_tiles(
    order: Dict[str, Any],
    placement_chunk_size: int,
) -> List[Dict[str, Any]]:
    """
    For each placement chunk index, return which tiles (and tile ranges) it contains.
    Placement chunk c covers product rows [c * placement_chunk_size, (c+1) * placement_chunk_size).
    Returns a list of dicts, one per placement chunk that has at least one product row.
    Each dict has: chunk_index, row_start, row_end, tiles: [(tile_index, i, j, row_start_in_tile, row_end_in_tile), ...]
    """
    counts = _products_per_tile(order)
    total_products = sum(counts)
    if total_products == 0:
        return []
    P = placement_chunk_size
    n_chunks = (total_products + P - 1) // P
    result: List[Dict[str, Any]] = []
    for c in range(n_chunks):
        row_start = c * P
        row_end = min((c + 1) * P, total_products)
        tiles_in_chunk: List[Tuple[int, int, int, int, int]] = []
        acc = 0
        for tile_idx, count in enumerate(counts):
            tile_row_start = acc
            tile_row_end = acc + count
            # Overlap [row_start, row_end) with [tile_row_start, tile_row_end)
            overlap_start = max(row_start, tile_row_start)
            overlap_end = min(row_end, tile_row_end)
            if overlap_start < overlap_end:
                i, j = order["tile_order"][tile_idx]
                tiles_in_chunk.append((
                    tile_idx,
                    int(i),
                    int(j),
                    overlap_start - tile_row_start,
                    overlap_end - tile_row_start,
                ))
            acc += count
        result.append({
            "chunk_index": c,
            "row_start": row_start,
            "row_end": row_end,
            "tiles": tiles_in_chunk,
        })
    return result


def report_placement_chunk_tiles(
    order: Dict[str, Any],
    placement_chunk_size: int,
    *,
    include_r1_r2_smiles: bool = False,
) -> str:
    """
    Produce a human-readable report: which tiles (i, j) correspond to each placement chunk index.
    If include_r1_r2_smiles is True, include first/last r1 and r2 smiles for each chunk (can be long).
    """
    lines: List[str] = []
    tile_size = int(order["tile_size"])
    r1_count = int(order["r1_count"])
    r2_count = int(order["r2_count"])
    total_products = sum(_products_per_tile(order))
    lines.append(f"Full-enumeration order summary")
    lines.append(f"  tile_size: {tile_size}  (tiles are {tile_size}×{tile_size} reactant blocks)")
    lines.append(f"  r1_count: {r1_count}, r2_count: {r2_count}")
    lines.append(f"  total product rows: {total_products}")
    lines.append(f"  tile_order length: {len(order['tile_order'])} tiles (diagonal order)")
    lines.append("")
    chunks_info = placement_chunk_to_tiles(order, placement_chunk_size)
    n_chunks = (total_products + placement_chunk_size - 1) // placement_chunk_size
    lines.append(f"Placement chunk size: {placement_chunk_size}  ->  {n_chunks} placement chunks")
    lines.append("")
    for info in chunks_info:
        c = info["chunk_index"]
        lines.append(f"  Placement chunk {c}: product rows [{info['row_start']}, {info['row_end']})")
        for tile_idx, i, j, start_in_tile, end_in_tile in info["tiles"]:
            lines.append(f"    tile_index={tile_idx}  grid(i={i}, j={j})  rows-in-tile [{start_in_tile}, {end_in_tile})")
        if include_r1_r2_smiles and info["tiles"]:
            # Show r1/r2 index range and sample smiles for the first tile in this chunk
            _, i0, j0, _, _ = info["tiles"][0]
            r1_lo = i0 * tile_size
            r1_hi = min((i0 + 1) * tile_size, r1_count)
            r2_lo = j0 * tile_size
            r2_hi = min((j0 + 1) * tile_size, r2_count)
            r1_smiles = [order["r1_order"][k].get("smiles") for k in range(r1_lo, r1_hi) if order["r1_order"][k].get("smiles") is not None]
            r2_smiles = [order["r2_order"][k].get("smiles") for k in range(r2_lo, r2_hi) if order["r2_order"][k].get("smiles") is not None]
            lines.append(f"    r1 indices [{r1_lo},{r1_hi}) r2 indices [{r2_lo},{r2_hi})")
            if r1_smiles:
                lines.append(f"      r1 smiles (first 3): {r1_smiles[:3]}")
            if r2_smiles:
                lines.append(f"      r2 smiles (first 3): {r2_smiles[:3]}")
        lines.append("")
    return "\n".join(lines)


def report_existing_chunks_in_dir(output_dir: str | Path) -> Tuple[int, List[int]]:
    """
    Scan the top level of a chunk directory for placements_chunk_*.pkl.gz and
    return (num_existing_files, sorted chunk indices).

    Use with placement_chunk_size from config to interpret how many product rows
    are already placed.
    """
    import re
    output_dir = Path(output_dir)
    existing = [str(path) for path in output_dir.glob("placements_chunk_*.pkl.gz")]
    def chunk_index(p: str) -> int:
        m = re.search(r"placements_chunk_(\d+)\.pkl\.gz$", p)
        return int(m.group(1)) if m else -1
    indices = sorted(chunk_index(p) for p in existing if chunk_index(p) >= 0)
    return (len(existing), indices)
