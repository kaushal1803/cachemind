"""Load the CacheMind trace database.

The database is the dict that make_rag_dataset.ipynb pickles to processed_data.pkl:
{trace_id: {"data_frame": DataFrame, "metadata": str, "description": str}}.

For the demo it is stored as one Parquet file per trace plus traces.json
(see build_trace_db.py). Parquet loads faster, uses less memory, and, unlike
a pickle, cannot run code when it is opened. load_trace_db() rebuilds exactly
the dict the notebooks work with.
"""
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

# Columns holding a mix of int, str and None (e.g. reuse distance or "not accessed again").
# They are stored as two typed columns, <name>__int and <name>__str.
MIXED_SUFFIXES = ("__int", "__str")
# Columns holding Python lists; stored as JSON text.
JSON_SUFFIX = "__json"


def _restore(table_df: pd.DataFrame, columns: list) -> pd.DataFrame:
    out = {}
    for col in columns:
        if col in table_df.columns:
            out[col] = table_df[col]
        elif col + JSON_SUFFIX in table_df.columns:
            out[col] = table_df[col + JSON_SUFFIX].map(json.loads)
        else:
            ints = table_df[col + "__int"]
            strs = table_df[col + "__str"]
            values = [None] * len(table_df)
            for i, v in enumerate(ints.to_numpy()):
                if not pd.isna(v):
                    values[i] = int(v)
            for i, v in enumerate(strs.to_numpy()):
                if v is not None:
                    values[i] = v
            out[col] = pd.Series(values, index=table_df.index, dtype=object)
    return pd.DataFrame(out, columns=columns)


def load_trace(db_dir: Path, trace_id: str, meta: dict, lite: bool = False) -> pd.DataFrame:
    """Load one trace. lite=True skips the per-access list columns (cache-set contents,
    access history, eviction scores), which hold most of the memory; Sieve never uses them."""
    path = Path(db_dir) / f"{trace_id}.parquet"
    columns = None
    if lite:
        columns = [c for c in pq.read_schema(path).names if not c.endswith(JSON_SUFFIX)]
    # deduplicate_objects shares repeated strings (assembly, function code), which saves GBs.
    df = pq.read_table(path, columns=columns).to_pandas(deduplicate_objects=True)
    loaded = set(df.columns)
    keep = [c for c in meta["columns"] if loaded & {c, c + "__int", c + JSON_SUFFIX}]
    return _restore(df, keep)


def load_trace_db(db_dir, traces=None, progress=print, lite: bool = False) -> dict:
    """Return {trace_id: {"data_frame", "metadata", "description"}} for all (or the given) traces."""
    db_dir = Path(db_dir)
    index = json.loads((db_dir / "traces.json").read_text())
    data = {}
    for trace_id, meta in index.items():
        if traces and trace_id not in traces:
            continue
        if progress:
            progress(f"loading {trace_id}")
        data[trace_id] = {
            "data_frame": load_trace(db_dir, trace_id, meta, lite=lite),
            "metadata": meta["metadata"],
            "description": meta["description"],
        }
    return data
