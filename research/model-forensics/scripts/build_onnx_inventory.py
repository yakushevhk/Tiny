#!/usr/bin/env python3
"""Machine-readable ONNX graph inventory for the pinned Silero VAD artifact."""
import json
import sys
from collections import Counter
from pathlib import Path

import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/model-forensics/inventory/silero-onnx-inventory.json"


def shape_of(value_info):
    t = value_info.type.tensor_type
    dims = []
    for d in t.shape.dim:
        if d.HasField("dim_value"):
            dims.append(d.dim_value)
        elif d.HasField("dim_param"):
            dims.append(d.dim_param)
        else:
            dims.append(None)
    return {"name": value_info.name, "dtype": onnx.TensorProto.DataType.Name(t.elem_type), "shape": dims}


def tensor_stats(init):
    arr = numpy_helper.to_array(init)
    return {
        "name": init.name,
        "dtype": onnx.TensorProto.DataType.Name(init.data_type),
        "shape": list(init.dims),
        "values": int(arr.size),
        "bytes": int(arr.nbytes),
        "min": float(arr.min()) if arr.size else None,
        "max": float(arr.max()) if arr.size else None,
        "mean": float(arr.mean()) if arr.size else None,
    }


def graph_inventory(g, name, path):
    nodes = []
    subgraphs = []
    for idx, n in enumerate(g.node):
        attrs = {}
        for a in n.attribute:
            if a.type == a.GRAPH:
                sub_name = f"{path}/{n.name or n.op_type}:{a.name}"
                subgraphs.append(graph_inventory(a.g, a.name, sub_name))
                attrs[a.name] = f"<subgraph {sub_name}>"
            elif a.type == a.STRING:
                attrs[a.name] = a.s.decode("utf-8", errors="replace")
            elif a.type == a.INT:
                attrs[a.name] = a.i
            elif a.type == a.FLOAT:
                attrs[a.name] = a.f
            elif a.type == a.INTS:
                attrs[a.name] = list(a.ints)
            elif a.type == a.FLOATS:
                attrs[a.name] = list(a.floats)
            else:
                attrs[a.name] = f"<attr type {a.type}>"
        nodes.append({
            "index": idx,
            "op_type": n.op_type,
            "name": n.name,
            "inputs": list(n.input),
            "outputs": list(n.output),
            "attributes": attrs,
        })
    initializers = [tensor_stats(x) for x in g.initializer]
    return {
        "name": name,
        "path": path,
        "inputs": [shape_of(x) for x in g.input],
        "outputs": [shape_of(x) for x in g.output],
        "node_count": len(nodes),
        "initializer_count": len(initializers),
        "op_counts": dict(sorted(Counter(n["op_type"] for n in nodes).items())),
        "operators": sorted(set(n["op_type"] for n in nodes)),
        "initializers": initializers,
        "initializer_values": sum(x["values"] for x in initializers),
        "initializer_bytes": sum(x["bytes"] for x in initializers),
        "nodes": nodes,
        "subgraphs": subgraphs,
    }


def flatten(g):
    out = [g]
    for s in g["subgraphs"]:
        out.extend(flatten(s))
    return out


def main():
    model_path = ROOT / "models/silero_vad.onnx"
    m = onnx.load(str(model_path))
    inv = graph_inventory(m.graph, "silero_vad", "/graph")
    inv.update({
        "path": str(model_path),
        "ir_version": m.ir_version,
        "producer_name": m.producer_name,
        "producer_version": m.producer_version,
        "opset_imports": [{"domain": x.domain or "ai.onnx", "version": x.version} for x in m.opset_import],
        "onnx_python_version": onnx.__version__,
    })
    gs = flatten(inv)
    inv["recursive_summary"] = {
        "graph_count": len(gs),
        "node_count": sum(g["node_count"] for g in gs),
        "initializer_count": sum(g["initializer_count"] for g in gs),
        "initializer_values": sum(g["initializer_values"] for g in gs),
        "initializer_bytes": sum(g["initializer_bytes"] for g in gs),
        "op_counts": dict(sorted(Counter(op for g in gs for op, n in g["op_counts"].items() for _ in range(n)).items())),
    }
    OUT.write_text(json.dumps(inv, ensure_ascii=False, indent=2))
    print(json.dumps({"ok": True, "out": str(OUT), "recursive": inv["recursive_summary"]}, indent=2))


if __name__ == "__main__":
    main()
