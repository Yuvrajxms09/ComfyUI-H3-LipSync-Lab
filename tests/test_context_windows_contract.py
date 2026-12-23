from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GRAPH = json.loads((ROOT / "examples/prod_1.json").read_text(encoding="utf-8"))
CONTEXT_NODE = GRAPH["h3_context_windows"]


def test_production_graph_has_one_official_context_node():
    nodes = [
        node
        for node in GRAPH.values()
        if isinstance(node, dict)
        and node.get("class_type") == "MiniMaxH3ContextWindows"
    ]
    assert len(nodes) == 1


def test_production_graph_uses_official_default_context_settings():
    assert CONTEXT_NODE["inputs"] == {
        "model": ["h3_coupling", 0],
        "context_length": 124,
        "context_overlap": 39,
        "fuse_method": "pyramid",
        "freenoise": True,
        "split_conds_to_windows": False,
        "sequential_steps": 0,
        "carry_frames": 5,
    }


def test_context_node_feeds_the_existing_basic_guider():
    assert GRAPH["126"]["class_type"] == "BasicGuider"
    assert GRAPH["126"]["inputs"]["model"] == ["h3_context_windows", 0]
