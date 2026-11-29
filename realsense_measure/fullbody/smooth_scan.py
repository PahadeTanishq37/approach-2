"""
realsense_measure/fullbody/smooth_scan.py

Head-style smooth full-body capture + Multiway Pose-Graph Registration +
Loop Closure + TSDF Volumetric Fusion.

Completely separate from the head pipeline (pipeline.py, registration.py,
reconstruction.py, targets/head.py remain untouched).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d

from realsense_measure.fullbody.capture_ui import colorize_depth_m
from realsense_measure.fullbody.config import FullBodyConfig
from realsense_measure.fullbody.floor import build_gravity_rotation, fit_floor_plane
from realsense_measure.fullbody.orientation import nominal_angle_deg
from realsense_measure.fullbody.rigid_baseline import (
    StopPointCloud,
    backproject_depth_to_pcd,
    compute_foreground_mask_simple,
    compute_nominal_alignment_matrix,
    estimate_rotation_axis,
    fuse_stops_tsdf,
)

logger = logging.getLogger(__name__)


def smooth_foreground_mask(
    depth_m: np.ndarray,
    bg_depth_m: Optional[np.ndarray],
    dist_min_m: float = 1.20,
    dist_max_m: float = 2.60,
    cfg: Optional[FullBodyConfig] = None,
) -> np.ndarray:
    """
    Extract clean subject foreground mask inside [dist_min_m, dist_max_m]
    so far room walls/furniture do not pollute registration or TSDF fusion.
    """
    cfg_eval = cfg or FullBodyConfig()
    h, w = depth_m.shape[:2]
    in_band = (depth_m >= dist_min_m) & (depth_m <= dist_max_m) & np.isfinite(depth_m)

    if bg_depth_m is not None:
        fg = compute_foreground_mask_simple(depth_m, bg_depth_m, cfg_eval)
        fg_band = fg & in_band
        if int(np.count_nonzero(fg_band)) >= 500:
            mask = fg_band
        else:
            mask = in_band
    else:
        mask = in_band

    if not np.any(mask):
        return np.zeros((h, w), dtype=bool)

    kernel = np.ones((5, 5), np.uint8)
    mask_u8 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros((h, w), dtype=bool)
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_label


def _pairwise_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_coarse: float = 0.06,
    max_correspondence_fine: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Multi-scale point-to-plane ICP returning (T_source_to_target, information, fitness)."""
    icp_coarse = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_correspondence_coarse,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )
    icp_fine = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_correspondence_fine,
        icp_coarse.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
    )
    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source,
        target,
        max_correspondence_fine,
        icp_fine.transformation,
    )
    return icp_fine.transformation, info, float(icp_fine.fitness)


def multiway_pose_graph_align(
    pcds: List[o3d.geometry.PointCloud],
    voxel_size: float = 0.02,
    loop_closure: bool = True,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """
    Open3D Multiway Pose-Graph Registration with Loop Closure across N views.
    Returns (list of 4x4 refinement transforms per view, stats dict).
    """
    n = len(pcds)
    if n <= 1:
        return [np.eye(4, dtype=np.float64) for _ in range(n)], {
            "n_views": n,
            "odometry_edges": 0,
            "loop_edges": 0,
        }

    pcds_down: List[o3d.geometry.PointCloud] = []
    for pcd in pcds:
        down = pcd.voxel_down_sample(voxel_size)
        if len(down.points) >= 20 and not down.has_normals():
            down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.5, max_nn=30)
            )
        pcds_down.append(down)

    pose_graph = o3d.pipelines.registration.PoseGraph()
    odometry = np.eye(4, dtype=np.float64)
    pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

    odom_edges = 0
    loop_edges = 0

    for source_id in range(n):
        for target_id in range(source_id + 1, n):
            is_adjacent = (target_id == source_id + 1)
            is_loop_wrap = loop_closure and (source_id == 0 and target_id == n - 1)
            is_skip_loop = loop_closure and (target_id == source_id + 2)
            if not (is_adjacent or is_loop_wrap or is_skip_loop):
                continue

            if len(pcds_down[source_id].points) < 30 or len(pcds_down[target_id].points) < 30:
                if is_adjacent:
                    pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))
                continue

            T_st, info, fitness = _pairwise_icp(pcds_down[source_id], pcds_down[target_id])

            if is_adjacent:
                odometry = np.dot(T_st, odometry)
                pose_graph.nodes.append(
                    o3d.pipelines.registration.PoseGraphNode(np.linalg.inv(odometry))
                )
                pose_graph.edges.append(
                    o3d.pipelines.registration.PoseGraphEdge(
                        source_id,
                        target_id,
                        T_st,
                        info,
                        uncertain=False,
                    )
                )
                odom_edges += 1
            elif fitness >= 0.15:
                pose_graph.edges.append(
                    o3d.pipelines.registration.PoseGraphEdge(
                        source_id,
                        target_id,
                        T_st,
                        info,
                        uncertain=True,
                    )
                )
                loop_edges += 1

    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=0.03,
        edge_prune_threshold=0.25,
        reference_node=0,
    )
    o3d.pipelines.registration.global_optimization(
        pose_graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option,
    )

    transforms = [np.array(node.pose, dtype=np.float64) for node in pose_graph.nodes]
    while len(transforms) < n:
        transforms.append(np.eye(4, dtype=np.float64))

    return transforms, {
        "n_views": n,
        "odometry_edges": odom_edges,
        "loop_edges": loop_edges,
    }


def _render_advisory_hud(
    color: np.ndarray,
    depth_m: np.ndarray,
    colorized_depth: Optional[np.ndarray],
    fg_mask: np.ndarray,
    n_captured: int,
    target_frames: int,
    dist_m: Optional[float],
    dist_min_m: float,
    dist_max_m: float,
    auto_interval_s: Optional[float],
    next_auto_s: Optional[float],
    flash_msg: Optional[str],
) -> np.ndarray:
    """Render clean advisory-only capture HUD (never blocks capture)."""
    h, w = color.shape[:2]
    depth_vis = colorized_depth if colorized_depth is not None else colorize_depth_m(depth_m)
    if depth_vis.shape[:2] != (h, w):
        depth_vis = cv2.resize(depth_vis, (w, h))

    comp = np.hstack([color.copy(), depth_vis])
    comp_w = comp.shape[1]

    if np.any(fg_mask):
        contours, _ = cv2.findContours(fg_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(comp[:, :w], contours, -1, (0, 255, 0), 2)

    overlay = comp.copy()
    cv2.rectangle(overlay, (0, 0), (comp_w, 85), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.78, comp, 0.22, 0, comp)

    cv2.putText(
        comp,
        f"SMOOTH FULL-BODY CAPTURE  |  Frames: {n_captured}/{target_frames}",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2,
    )

    if dist_m is not None:
        d_ok = dist_min_m <= dist_m <= dist_max_m
        d_col = (0, 255, 0) if d_ok else (0, 165, 255)
        d_txt = f"Dist: {dist_m:.2f}m (Advisory: {dist_min_m:.1f}-{dist_max_m:.1f}m)"
    else:
        d_col = (180, 180, 180)
        d_txt = "Dist: -- (Advisory)"
    cv2.putText(comp, d_txt, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, d_col, 2)

    if auto_interval_s and next_auto_s is not None:
        mode_txt = f"AUTO CAPTURE every {auto_interval_s:.1f}s (next in {max(0.0, next_auto_s):.1f}s)"
    else:
        mode_txt = "MANUAL: Turn & press [SPACE] at each angle"
    (mw, _), _ = cv2.getTextSize(mode_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(comp, mode_txt, (max(w + 10, comp_w - mw - 20), 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    if flash_msg:
        cv2.putText(comp, flash_msg, (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    cv2.putText(
        comp,
        "[SPACE] Capture Frame  |  [ENTER / F] Finish & Reconstruct 3D  |  [Q / ESC] Abort",
        (20, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
    )
    return comp


def run_smooth_capture(
    save_raw_dir: Path,
    subject_id: str = "SUBJ_01",
    target_frames: int = 8,
    auto_interval_s: Optional[float] = None,
    dist_min_m: float = 1.20,
    dist_max_m: float = 2.60,
    portrait: str = "none",
    resolution: str = "1280x720",
    bg_dir: Optional[Path] = None,
    cam_height_m: float = 0.85,
    turn_direction: str = "cw",
    fake: bool = False,
    headless: bool = False,
) -> Optional[Path]:
    """
    Capture N frames smoothly with an advisory HUD (no blocking gates).
    Returns save_raw_dir on success, or None if aborted with <2 frames.
    """
    save_raw_dir = Path(save_raw_dir)
    save_raw_dir.mkdir(parents=True, exist_ok=True)

    if fake:
        from tests.fullbody.fake_camera import FakeCamera
        w_c, h_c = [int(v) for v in resolution.lower().split("x")] if "x" in resolution else (1280, 720)
        if portrait in ("cw", "ccw"):
            w_c, h_c = h_c, w_c
        cam = FakeCamera(width=w_c, height=h_c, depth_scale=0.001, depth_units="sensor_units", fps=30.0)
    else:
        from realsense_measure.fullbody.capture_camera import RealSenseCaptureAdapter, full_body_camera_config
        cam_cfg = full_body_camera_config(portrait_rotation=portrait, resolution=resolution, raw_only=True)
        cam = RealSenseCaptureAdapter(camera_config=cam_cfg, portrait_rotation=portrait)

    cam.start()
    bg_depth_m: Optional[np.ndarray] = None
    if bg_dir and (bg_dir / "background_depth.npy").exists():
        raw_bg = np.load(str(bg_dir / "background_depth.npy")).astype(np.float32)
        if raw_bg.shape[:2] == (int(cam.intrinsics.get("height", 720)), int(cam.intrinsics.get("width", 1280))):
            scale = cam.depth_scale if cam.depth_units == "sensor_units" else 1.0
            bg_depth_m = raw_bg * scale

    cfg = FullBodyConfig()
    captured_count = 0
    aborted = False
    flash_msg: Optional[str] = None
    flash_until = 0.0
    last_auto_t = time.time()

    window_name = "Smooth Full-Body Capture (Advisory Mode)"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while captured_count < target_frames:
            c, r, _, _ = cam.read_raw_filtered()
            if c is None or r is None:
                time.sleep(0.01)
                continue

            now = time.time()
            scale = cam.depth_scale if cam.depth_units == "sensor_units" else 1.0
            d_m = r.astype(np.float32) * scale
            fg = smooth_foreground_mask(d_m, bg_depth_m, dist_min_m, dist_max_m, cfg)
            dist_m = float(np.median(d_m[fg])) if np.any(fg) else None

            do_capture = False
            if headless:
                do_capture = True
            elif auto_interval_s is not None and (now - last_auto_t) >= auto_interval_s:
                do_capture = True

            if not headless:
                next_auto = (auto_interval_s - (now - last_auto_t)) if auto_interval_s else None
                cur_flash = flash_msg if now < flash_until else None
                disp = _render_advisory_hud(
                    c,
                    d_m,
                    getattr(cam, "last_colorized", None),
                    fg,
                    captured_count,
                    target_frames,
                    dist_m,
                    dist_min_m,
                    dist_max_m,
                    auto_interval_s,
                    next_auto,
                    cur_flash,
                )
                if disp.shape[1] > 1200:
                    s = 1200.0 / disp.shape[1]
                    disp = cv2.resize(disp, (1200, int(round(disp.shape[0] * s))), interpolation=cv2.INTER_AREA)
                cv2.imshow(window_name, disp)

                key = cv2.waitKey(1) & 0xFF
                if key == 32:  # SPACE
                    do_capture = True
                elif key in (13, 10, ord("f"), ord("F")):  # ENTER or F
                    if captured_count >= 2:
                        break
                    flash_msg = "Capture at least 2 frames before finishing!"
                    flash_until = now + 2.0
                elif key in (ord("q"), ord("Q"), 27):  # Q or ESC
                    aborted = True
                    break

            if do_capture:
                cv2.imwrite(str(save_raw_dir / f"frame_{captured_count:03d}_color.png"), c)
                np.save(str(save_raw_dir / f"frame_{captured_count:03d}_depth.npy"), r)
                captured_count += 1
                last_auto_t = now
                flash_msg = f"Captured frame {captured_count}/{target_frames}!"
                flash_until = now + 1.2
                print(f"[smooth-scan] Captured frame {captured_count}/{target_frames} (Dist: {dist_m or 0.0:.2f}m)")
    finally:
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        cam.stop()

    if aborted or captured_count < 2:
        print(f"[smooth-scan] Capture ended early ({captured_count} frames).")
        return None

    meta = {
        "format": "smooth_scan_v1",
        "subject_id": subject_id,
        "n_frames": captured_count,
        "turn_direction": turn_direction,
        "intrinsics": cam.intrinsics,
        "depth_scale": cam.depth_scale,
        "depth_units": cam.depth_units,
        "rig_metadata": {"cam_height_m": cam_height_m},
        "dist_min_m": dist_min_m,
        "dist_max_m": dist_max_m,
    }
    with open(save_raw_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return save_raw_dir


def reconstruct_smooth_session(
    capture_dir: Path,
    out_dir: Path,
    bg_dir: Optional[Path] = None,
    voxel_size_m: float = 0.006,
    loop_closure: bool = True,
    multiway: bool = True,
    no_viz: bool = False,
) -> Dict[str, Any]:
    """
    Reconstruct 3D body mesh from a smooth_scan_v1 directory using:
    - Depth-band + floor-plane / background segmentation
    - Gravity-aligned coordinate frame
    - Nominal yaw initialization + Open3D Multiway Pose-Graph Registration & Loop Closure
    - Volumetric TSDF fusion + largest connected component cleanup
    """
    capture_dir = Path(capture_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(capture_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    intr = meta.get("intrinsics", {})
    w = int(intr.get("width", 1280))
    h = int(intr.get("height", 720))
    fx = float(intr.get("fx", 640.0))
    fy = float(intr.get("fy", fx))
    cx = float(intr.get("cx", w / 2.0))
    cy = float(intr.get("cy", h / 2.0))
    o3d_intr = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)

    scale = float(meta.get("depth_scale", 0.001))
    units = str(meta.get("depth_units", "sensor_units"))
    turn_dir = str(meta.get("turn_direction", "cw")).lower()
    dist_min_m = float(meta.get("dist_min_m", 1.20))
    dist_max_m = float(meta.get("dist_max_m", 2.60))
    cam_height_m = float(meta.get("rig_metadata", {}).get("cam_height_m") or 0.85)
    cfg = FullBodyConfig()

    bg_depth_m: Optional[np.ndarray] = None
    if bg_dir and (bg_dir / "background_depth.npy").exists():
        raw_bg = np.load(str(bg_dir / "background_depth.npy")).astype(np.float32)
        if raw_bg.shape[:2] == (h, w):
            bg_depth_m = raw_bg * scale if units == "sensor_units" else raw_bg

    c_files = sorted(capture_dir.glob("frame_*_color.png"))
    d_files = sorted(capture_dir.glob("frame_*_depth.npy"))
    n_views = min(len(c_files), len(d_files))
    if n_views == 0:
        raise RuntimeError(f"No frames found in {capture_dir}")

    # Gravity alignment from background floor plane or default level camera
    floor_plane = fit_floor_plane(bg_depth_m, o3d_intr, cfg) if bg_depth_m is not None else None
    if floor_plane is not None:
        R_grav = build_gravity_rotation(floor_plane.normal)
        y_floor = float((R_grav @ floor_plane.point_on_plane)[1])
        T_cam_to_grav = np.eye(4, dtype=np.float64)
        T_cam_to_grav[:3, :3] = R_grav
        T_cam_to_grav[1, 3] = -y_floor
    else:
        T_cam_to_grav = np.array([
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, cam_height_m],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

    colors: List[np.ndarray] = []
    depths_m: List[np.ndarray] = []
    fg_masks: List[np.ndarray] = []
    grav_pcds: List[o3d.geometry.PointCloud] = []

    for i in range(n_views):
        col = cv2.imread(str(c_files[i]))
        raw_d = np.load(str(d_files[i])).astype(np.float32)
        d_m = raw_d * scale if units == "sensor_units" else raw_d
        fg = smooth_foreground_mask(d_m, bg_depth_m, dist_min_m, dist_max_m, cfg)

        pcd_cam = backproject_depth_to_pcd(d_m, col, fg, fx, fy, cx, cy)
        if len(pcd_cam.points) >= 30:
            pcd_cam.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.03, max_nn=25))
            pcd_cam.orient_normals_towards_camera_location([0.0, 0.0, 0.0])
        pcd_grav = o3d.geometry.PointCloud(pcd_cam)
        pcd_grav.transform(T_cam_to_grav)

        colors.append(col)
        depths_m.append(d_m)
        fg_masks.append(fg)
        grav_pcds.append(pcd_grav)

    axis_x, axis_z, spread_mm = estimate_rotation_axis(grav_pcds)
    nom_pcds: List[o3d.geometry.PointCloud] = []
    nom_transforms: List[np.ndarray] = []
    for i in range(n_views):
        T_nom, _ = compute_nominal_alignment_matrix(i, n_views, turn_dir, axis_x, axis_z)
        p_nom = o3d.geometry.PointCloud(grav_pcds[i])
        p_nom.transform(T_nom)
        nom_pcds.append(p_nom)
        nom_transforms.append(T_nom)

    if multiway and n_views > 1:
        ref_transforms, pg_stats = multiway_pose_graph_align(
            nom_pcds, voxel_size=0.02, loop_closure=loop_closure
        )
    else:
        ref_transforms = [np.eye(4, dtype=np.float64) for _ in range(n_views)]
        pg_stats = {"n_views": n_views, "odometry_edges": 0, "loop_edges": 0}

    stop_pcds: List[StopPointCloud] = []
    for i in range(n_views):
        stop_pcds.append(
            StopPointCloud(
                stop_index=i,
                nominal_yaw_deg=nominal_angle_deg(i, n_views),
                pcd_cam=grav_pcds[i],
                pcd_grav=grav_pcds[i],
                pcd_aligned=nom_pcds[i],
                color_rep=colors[i],
                depth_fused=depths_m[i],
                fg_mask=fg_masks[i],
                intrinsics=o3d_intr,
                T_cam_to_grav=T_cam_to_grav,
                T_nom_align=nom_transforms[i],
                T_refined=ref_transforms[i],
            )
        )

    sdf_trunc = max(0.016, 4.0 * voxel_size_m)
    fused_mesh, fused_pcd, comp_stats = fuse_stops_tsdf(
        stop_pcds=stop_pcds,
        voxel_size_m=voxel_size_m,
        sdf_trunc_m=sdf_trunc,
    )

    mesh_path = out_dir / "fused_mesh.ply"
    pcd_path = out_dir / "fused_pcd.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), fused_mesh)
    o3d.io.write_point_cloud(str(pcd_path), fused_pcd)

    report = {
        "subject_id": meta.get("subject_id", "UNKNOWN"),
        "n_views": n_views,
        "multiway": multiway,
        "loop_closure": loop_closure,
        "pose_graph": pg_stats,
        "rotation_axis": {"x0_m": axis_x, "z0_m": axis_z, "spread_mm": spread_mm},
        "tsdf": comp_stats,
        "fused_mesh_path": str(mesh_path),
    }
    with open(out_dir / "smooth_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("SMOOTH FULL-BODY 3D RECONSTRUCTION COMPLETE")
    print("=" * 60)
    print(f"Views Fused:     {n_views}")
    print(f"Pose Graph:      {pg_stats['odometry_edges']} odometry + {pg_stats['loop_edges']} loop-closure edges")
    print(f"Fused Mesh:      {mesh_path}")
    print(f"Vertices/Tris:   {len(fused_mesh.vertices):,} / {len(fused_mesh.triangles):,}")
    print("=" * 60 + "\n")

    if not no_viz and len(fused_mesh.vertices) > 0:
        o3d.visualization.draw_geometries(
            [fused_mesh],
            window_name=f"Full-Body 3D Reconstruction - {meta.get('subject_id', 'SUBJ')}",
        )

    return report
