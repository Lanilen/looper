#!/usr/bin/env python3
"""Clone a Pantheon GGUF v3 sidecar and bake calibrated strict_pre / onset thresholds into KV metadata."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-gguf", required=True, type=Path)
    ap.add_argument("--out-gguf", required=True, type=Path)
    ap.add_argument("--pre-thr", required=True, type=float)
    ap.add_argument("--onset-thr", required=True, type=float)
    ap.add_argument("--gguf-py", type=Path, default=Path.home() / "src/llama-loop-9b-v2/gguf-py")
    a = ap.parse_args()

    sys.path.insert(0, str(a.gguf_py))
    import gguf

    r = gguf.GGUFReader(str(a.in_gguf))
    w = gguf.GGUFWriter(str(a.out_gguf), "pantheon")

    skip_keys = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture",
                 "pantheon.strict_pre.thr", "pantheon.onset.thr"}
    for k, f in r.fields.items():
        if k in skip_keys:
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.STRING:
            val = bytes(f.parts[f.data[0]]).decode("utf-8")
            w.add_string(k, val)
        elif vt == gguf.GGUFValueType.UINT32:
            w.add_uint32(k, int(f.parts[f.data[0]][0]))
        elif vt == gguf.GGUFValueType.INT32:
            w.add_int32(k, int(f.parts[f.data[0]][0]))
        elif vt == gguf.GGUFValueType.FLOAT32:
            w.add_float32(k, float(f.parts[f.data[0]][0]))
        elif vt == gguf.GGUFValueType.BOOL:
            w.add_bool(k, bool(f.parts[f.data[0]][0]))
        elif vt == gguf.GGUFValueType.ARRAY:
            et = f.types[1]
            if et == gguf.GGUFValueType.STRING:
                arr = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
                w.add_array(k, arr)
            elif et == gguf.GGUFValueType.INT32:
                arr = [int(f.parts[i][0]) for i in f.data]
                w.add_array(k, arr)
            elif et == gguf.GGUFValueType.FLOAT32:
                arr = [float(f.parts[i][0]) for i in f.data]
                w.add_array(k, arr)
            else:
                raise ValueError(f"Unsupported array elem type {et} for key {k}")
        else:
            raise ValueError(f"Unsupported KV type {vt} for key {k}")

    w.add_float32("pantheon.strict_pre.thr", float(a.pre_thr))
    w.add_float32("pantheon.onset.thr", float(a.onset_thr))

    for t in r.tensors:
        w.add_tensor(t.name, np.array(t.data, copy=True))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # Verify round-trip
    r2 = gguf.GGUFReader(str(a.out_gguf))
    p_v = float(r2.fields["pantheon.strict_pre.thr"].parts[r2.fields["pantheon.strict_pre.thr"].data[0]][0])
    o_v = float(r2.fields["pantheon.onset.thr"].parts[r2.fields["pantheon.onset.thr"].data[0]][0])
    assert len(r2.tensors) == len(r.tensors), f"tensor count mismatch: {len(r2.tensors)} vs {len(r.tensors)}"
    print(f"Wrote {a.out_gguf} ({a.out_gguf.stat().st_size/(1024*1024):.2f} MiB, {len(r2.tensors)} tensors, pre_thr={p_v:.4f}, onset_thr={o_v:.4f})")


if __name__ == "__main__":
    main()
