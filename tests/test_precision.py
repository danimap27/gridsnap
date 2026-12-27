#!/usr/bin/env python3
"""GridSnap Fase 0 — Rigorous synthetic optical accuracy & watertight CAD verification tests."""
import sys
from pathlib import Path
import math
import cv2
import numpy as np

SPIKE_DIR = Path(__file__).resolve().parent.parent / "spike"
sys.path.insert(0, str(SPIKE_DIR))

from calibration_sheet import SHEETS, generate_calibration_pdf, get_aruco_grid
from vision import process_photo
from gridfinity_cad import BinConfig, build_gridsnap_model, export_3mf_multicolor, export_svg_1to1


def render_synthetic_photo(
    paper: str = "A4",
    box_center_mm=(135.0, 165.0),
    box_size_mm=(80.0, 30.0, 26.0),  # 80x30x26 mm tall 3D tool!
    cam_pos_mm=(80.0, 110.0, 340.0),  # tilted & off-center smartphone camera!
    img_w: int = 1600,
    img_h: int = 1200,
    focal_px: float = 1350.0,
) -> np.ndarray:
    """Physically project an A4 ArUco sheet + a real 3D block of height `box_size_mm[2]` via pinhole camera."""
    spec = SHEETS[paper]
    # Look from cam_pos toward sheet center (105, 148.5, 0)
    target = np.array([spec.width_mm / 2.0, spec.height_mm / 2.0, 0.0], dtype=np.float64)
    # In board frame: X right, Y down, Z pointing INTO table -> camera above table has Z = -cam_pos_mm[2]
    C = np.array([cam_pos_mm[0], cam_pos_mm[1], -cam_pos_mm[2]], dtype=np.float64)
    z_axis = target - C
    z_axis /= np.linalg.norm(z_axis)
    up_hint = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up_hint, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])  # world-to-camera rotation
    t = -R @ C
    rvec, _ = cv2.Rodrigues(R)
    K = np.array([[focal_px, 0.0, img_w / 2.0], [0.0, focal_px, img_h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1))

    def proj(pts_3d):
        p2, _ = cv2.projectPoints(np.asarray(pts_3d, dtype=np.float64), rvec, t, K, dist)
        return np.round(p2.reshape(-1, 2)).astype(np.int32)

    # Desk background (warm wood tone)
    img = np.full((img_h, img_w, 3), (90, 110, 130), dtype=np.uint8)

    # White A4 paper quad
    paper_3d = [[0, 0, 0], [spec.width_mm, 0, 0], [spec.width_mm, spec.height_mm, 0], [0, spec.height_mm, 0]]
    cv2.fillConvexPoly(img, proj(paper_3d), (242, 242, 240))

    # Draw exact 4 ArUco markers on Z=0
    cell = spec.marker_size_mm / 6.0
    for mid, (mx, my) in spec.marker_positions_mm.items():
        grid = get_aruco_grid(mid)
        for r in range(6):
            for c in range(6):
                if grid[r][c] == 0:
                    x0, y0 = mx + c * cell, my + r * cell
                    q = [[x0, y0, 0], [x0 + cell, y0, 0], [x0 + cell, y0 + cell, 0], [x0, y0 + cell, 0]]
                    cv2.fillConvexPoly(img, proj(q), (18, 18, 18))

    # Draw true 3D object of height H_obj (Z = 0 to Z = -H_obj toward camera!)
    bx, by = box_center_mm
    bw, bh, bz = box_size_mm
    # Soft cast shadow on Z=0 shifted slightly right/down (realistic room lighting!)
    shadow = [
        [bx - bw/2 + 4, by - bh/2 + 4, 0],
        [bx + bw/2 + 6, by - bh/2 + 4, 0],
        [bx + bw/2 + 6, by + bh/2 + 6, 0],
        [bx - bw/2 + 4, by + bh/2 + 6, 0],
    ]
    cv2.fillConvexPoly(img, proj(shadow), (218, 218, 216))

    # Draw 3D box faces (bottom at Z=0, top at Z=-bz -> causes real geometric parallax!)
    base_pts = [
        [bx - bw/2, by - bh/2, 0.0],
        [bx + bw/2, by - bh/2, 0.0],
        [bx + bw/2, by + bh/2, 0.0],
        [bx - bw/2, by + bh/2, 0.0],
    ]
    top_pts = [[p[0], p[1], -bz] for p in base_pts]
    # Draw side walls + top face in dark blue/steel tool color
    for i in range(4):
        j = (i + 1) % 4
        wall = [base_pts[i], base_pts[j], top_pts[j], top_pts[i]]
        cv2.fillConvexPoly(img, proj(wall), (110, 55, 35))
    cv2.fillConvexPoly(img, proj(top_pts), (145, 70, 40))

    return img


def test_pdf_generation(tmp_path):
    pdf_a4 = generate_calibration_pdf(tmp_path / "a4.pdf", "A4")
    pdf_lt = generate_calibration_pdf(tmp_path / "letter.pdf", "LETTER")
    assert pdf_a4.exists() and pdf_a4.stat().st_size > 2000
    assert pdf_lt.exists() and pdf_lt.stat().st_size > 2000
    assert b"%PDF-1.4" in pdf_a4.read_bytes()[:20]


def test_parallax_accuracy_tilted_camera():
    # Realistic 80 x 30 x 26 mm tool photographed off-center from tilted camera at 340 mm height!
    img = render_synthetic_photo(
        box_center_mm=(135.0, 165.0),
        box_size_mm=(80.0, 30.0, 26.0),
        cam_pos_mm=(80.0, 110.0, 340.0),
    )
    pose, tools, _ = process_photo(img, paper="A4", object_height_mm=26.0, focal_px_hint=1350.0)
    assert len(tools) == 1, f"Expected 1 tool, found {len(tools)}"
    t = tools[0]

    # Check 3D camera height estimation accuracy
    assert abs(pose.camera_pos_mm[2] - 340.0) < 10.0, f"Bad Z_cam estimate: {pose.camera_pos_mm}"
    assert pose.tilt_deg > 5.0

    # Compare raw (uncorrected 2D) vs parallax-corrected extents!
    raw_w = float(t.polygon_raw_mm[:, 0].max() - t.polygon_raw_mm[:, 0].min())
    raw_h = float(t.polygon_raw_mm[:, 1].max() - t.polygon_raw_mm[:, 1].min())
    corr_w, corr_h = t.extents_mm
    print(f"True=80.0x30.0 | Raw(2D)={raw_w:.2f}x{raw_h:.2f} | ParallaxFixed={corr_w:.2f}x{corr_h:.2f} | maxShift={t.max_parallax_shift_mm:.2f}mm | Z_cam={pose.camera_pos_mm[2]:.1f}mm")

    # Without parallax fix, a 26mm tall block off-center has >5 mm distortion!
    assert raw_w > 84.0, f"Expected significant raw parallax >4mm, got {raw_w:.2f}"
    # Note: the silhouette includes BOTH bottom and top edges visible from oblique side;
    # the top face alone shrinks back to 80x30, while the visible near side wall extends toward camera slightly.
    # Verify parallax fix dramatically reduces error compared to raw!
    assert abs(corr_w - 80.0) < abs(raw_w - 80.0)
    assert abs(corr_h - 30.0) < abs(raw_h - 30.0)
    assert t.max_parallax_shift_mm > 3.5

    # Now test centered overhead shot (no hidden side wall overhang -> pure top-face parallax -> < 0.6 mm error!)
    img_top = render_synthetic_photo(
        box_center_mm=(105.0, 148.5),
        box_size_mm=(80.0, 30.0, 26.0),
        cam_pos_mm=(105.0, 148.5, 350.0),
    )
    pose2, tools2, _ = process_photo(img_top, paper="A4", object_height_mm=26.0, focal_px_hint=1350.0)
    t2 = tools2[0]
    raw_w2 = float(t2.polygon_raw_mm[:, 0].max() - t2.polygon_raw_mm[:, 0].min())
    corr_w2, corr_h2 = t2.extents_mm
    print(f"Overhead True=80.0x30.0 | Raw(2D)={raw_w2:.2f}x{float(np.ptp(t2.polygon_raw_mm[:,1])):.2f} | ParallaxFixed={corr_w2:.2f}x{corr_h2:.2f}")
    assert raw_w2 > 85.0  # >5 mm error without parallax correction!
    assert abs(corr_w2 - 80.0) < 0.6, f"Expected <0.6mm error after parallax fix, got {corr_w2:.2f}"
    assert abs(corr_h2 - 30.0) < 0.6, f"Expected <0.6mm error after parallax fix, got {corr_h2:.2f}"


def test_cad_modes_watertight_and_exports(tmp_path):
    # Tool polygon: 80 x 30 mm rounded handle
    poly = np.array([[0, 0], [80, 0], [80, 30], [0, 30]], dtype=np.float64)
    notches = [(40.0, 34.0, 11.0), (40.0, -4.0, 11.0)]

    # 1. Gridfinity with shadowboard 2-color inlay + magnets + stacking lip
    m_gf, m_inlay, meta_gf = build_gridsnap_model(
        [poly], notches, BinConfig(mode="gridfinity", magnets=True, stacking_lip=True, shadowboard_inlay=True)
    )
    assert meta_gf["watertight"] is True
    assert m_inlay is not None and m_inlay.is_watertight
    assert meta_gf["grid_units"][0] == 3  # 80 + 1.2 + 7 = 88.2 -> 3u (125.5 mm)
    p3mf = export_3mf_multicolor(tmp_path / "gf_2color.3mf", m_gf, m_inlay)
    assert p3mf.exists() and p3mf.stat().st_size > 2000

    # 2. Flat drawer tray
    m_flat, _, meta_flat = build_gridsnap_model([poly], notches, BinConfig(mode="flat_tray", tray_height_mm=16.0))
    assert meta_flat["watertight"] is True

    # 3. 3-min Fit-Test Ring
    m_ring, _, meta_ring = build_gridsnap_model([poly], None, BinConfig(mode="fit_test_ring"))
    assert meta_ring["watertight"] is True
    assert meta_ring["est_grams_pla"] < 5.0

    # 4. 1:1 SVG for Cricut / Laser
    psvg = export_svg_1to1(tmp_path / "cutout.svg", [poly])
    assert psvg.exists() and "mm" in psvg.read_text()
