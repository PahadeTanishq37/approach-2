"""Tests for head-style smooth full-body capture + multiway pose-graph + TSDF fusion."""

from __future__ import annotations

import json
from pathlib import Path


def test_smooth_scan_end_to_end_and_replay(tmp_path: Path):
    """Verify smooth-scan captures frames without blocking gates and reconstructs via multiway + loop closure + TSDF."""
    from realsense_measure.fullbody.cli import main

    raw_dir = tmp_path / "raw_smooth"
    out_dir = tmp_path / "out_smooth"

    rc = main([
        "smooth-scan",
        "--subject-id", "SUBJ_01",
        "--save-raw", str(raw_dir),
        "--out", str(out_dir),
        "--frames", "6",
        "--voxel", "0.015",
        "--multiway",
        "--loop-closure",
        "--no-viz",
        "--fake",
        "--headless",
    ])
    assert rc == 0
    assert (raw_dir / "meta.json").exists()
    assert len(list(raw_dir.glob("frame_*_color.png"))) == 6
    assert len(list(raw_dir.glob("frame_*_depth.npy"))) == 6
    assert (out_dir / "fused_mesh.ply").exists()
    assert (out_dir / "smooth_report.json").exists()

    report = json.loads((out_dir / "smooth_report.json").read_text(encoding="utf-8"))
    assert report["n_views"] == 6
    assert report["multiway"] is True
    assert report["loop_closure"] is True
    assert report["pose_graph"]["odometry_edges"] == 5
    assert report["pose_graph"]["loop_edges"] >= 0

    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(out_dir / "fused_mesh.ply"))
    assert len(mesh.vertices) > 1000

    # Replay without re-capturing
    replay_out = tmp_path / "out_replay"
    rc_rep = main([
        "smooth-scan",
        "--subject-id", "SUBJ_01",
        "--replay", str(raw_dir),
        "--out", str(replay_out),
        "--voxel", "0.015",
        "--no-viz",
    ])
    assert rc_rep == 0
    assert (replay_out / "fused_mesh.ply").exists()
