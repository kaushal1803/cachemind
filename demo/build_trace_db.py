"""Convert processed_data.pkl into the demo's Parquet trace database, and verify it.

    python demo/build_trace_db.py data/processed_data.pkl data/trace_db

Run this once, in the environment that created the pickle (requirements.txt).
It needs about 45 GB of RAM while the pickle is loaded. Every converted trace
is read back with trace_db.load_trace and compared with the original
DataFrame; the script fails if any value or type differs.
"""
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_db import JSON_SUFFIX, load_trace  # noqa: E402


def classify(series: pd.Series) -> str:
    if series.dtype != object:
        return "native"
    kinds = {type(v) for v in series if v is not None}
    if kinds <= {str}:
        return "native"
    if kinds <= {list}:
        return "json"
    if kinds <= {int, str}:
        return "mixed"
    raise ValueError(f"column {series.name!r} has unsupported value types {kinds}")


def encode(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for col in df.columns:
        kind = classify(df[col])
        if kind == "native":
            out[col] = df[col]
        elif kind == "json":
            out[col + JSON_SUFFIX] = df[col].map(json.dumps)
        else:
            out[col + "__int"] = pd.array([v if isinstance(v, int) else None for v in df[col]], dtype="Int64")
            out[col + "__str"] = pd.Series([v if isinstance(v, str) else None for v in df[col]], dtype=object)
    return pd.DataFrame(out)


def same_types(a: pd.Series, b: pd.Series) -> bool:
    if a.dtype != object:
        return a.dtype == b.dtype
    return all(type(x) is type(y) for x, y in zip(a, b))


def main(pkl_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"loading {pkl_path} (this takes a few minutes)", flush=True)
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    index = {}
    for trace_id, entry in data.items():
        df = entry["data_frame"]
        meta = {
            "columns": list(df.columns),
            "rows": len(df),
            "metadata": entry["metadata"],
            "description": entry["description"],
        }
        table = pa.Table.from_pandas(encode(df), preserve_index=False)
        pq.write_table(table, out / f"{trace_id}.parquet", compression="zstd")

        restored = load_trace(out, trace_id, meta)
        pd.testing.assert_frame_equal(
            restored.reset_index(drop=True), df.reset_index(drop=True), check_dtype=True, check_exact=True
        )
        bad = [c for c in df.columns if not same_types(df[c].reset_index(drop=True), restored[c])]
        if bad:
            sys.exit(f"{trace_id}: value types changed in {bad}")
        size = (out / f"{trace_id}.parquet").stat().st_size / 1e6
        print(f"{trace_id}: {len(df)} rows, {size:.0f} MB, verified", flush=True)
        index[trace_id] = meta

    (out / "traces.json").write_text(json.dumps(index, indent=1))
    print(f"wrote {len(index)} traces to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
