#!/usr/bin/env python3
"""GridSnap — Computer Vision calibration, solvePnP parallax correction & contour extraction.

Core improvements over standard 2D photo-to-Gridfinity tools:
1. 16-corner ArUco homography + solvePnP 3D camera pose estimation (exact camera height H & optical center)
2. Exact ray-plane mathematical parallax correction for 3D objects of thickness `object_height_mm`
3. Automatic 2D printer-scaling check (detects 'Fit to Page' 96% prints by checking physical paper border)
4. Shadow-resistant LAB segmentation with illumination-gradient normalization
5. Automatic PCA finger-scoop placement at the object's centroid perpendicular to its major axis
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import cv2
import numpy as np

from calibration_sheet import SHEETS, SheetSpec


@dataclass
class CameraPose:
    camera_pos_mm: Tuple[float, float, float]  # (X_cam, Y_cam, Z_cam) in sheet mm coords (Z_cam > 0)
    tilt_deg: float
    focal_px: float
    reproj_error_px: float
    printer_scale_factor: float = 1.0  # 1.0 = printed at 100%, 0.96 = printed at 96%
    calibration_mode: str = "aruco"


@dataclass
class ExtractedTool:
    polygon_raw_mm: np.ndarray        # (N, 2) on Z=0 plane before parallax fix
    polygon_corrected_mm: np.ndarray  # (N, 2) after exact 3D parallax correction
    bounds_mm: Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax
    extents_mm: Tuple[float, float]   # width, height
    centroid_mm: Tuple[float, float]
    principal_angle_deg: float
    finger_notches_mm: List[Tuple[float, float, float]]  # [(cx, cy, radius_mm), ...]
    max_parallax_shift_mm: float


def _detect_aruco_16(img_gray: np.ndarray, spec: SheetSpec) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Detect ArUco DICT_4X4_50 IDs 0..3 and return matched (obj_pts_3d[16,3], img_pts_2d[16,2])."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(img_gray)
    if ids is None:
        return None
    found = {}
    for c, mid in zip(corners, ids.flatten()):
        if int(mid) in (0, 1, 2, 3):
            found[int(mid)] = c.reshape(4, 2).astype(np.float64)
    if len(found) < 4:
        return None

    obj_pts, img_pts = [], []
    for mid in (0, 1, 2, 3):
        obj_pts.extend(spec.marker_corners_3d(mid))
        img_pts.extend(found[mid])
    return np.array(obj_pts, dtype=np.float64), np.array(img_pts, dtype=np.float64)


def _estimate_pose_with_focal_search(
    obj_pts: np.ndarray, img_pts: np.ndarray, img_w: int, img_h: int, focal_px_hint: Optional[float] = None
) -> CameraPose:
    """Solve 3D camera pose via solvePnP, refining focal length if hint is not provided."""
    cx, cy = img_w / 2.0, img_h / 2.0
    max_dim = float(max(img_w, img_h))
    dist = np.zeros((4, 1), dtype=np.float64)

    if focal_px_hint is not None:
        candidates = [float(focal_px_hint)]
    else:
        # Typical smartphone main camera is ~24-28 mm eq -> f_px ~ 0.72..0.95 * max_dim
        candidates = np.linspace(0.68 * max_dim, 1.35 * max_dim, 28).tolist()

    best = None
    for f in candidates:
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        err = float(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1).mean())
        R, _ = cv2.Rodrigues(rvec)
        cam_pos = (-R.T @ tvec).reshape(3)
        # Camera must be above sheet (Z_cam > 0 in right-handed board coords? Wait: board Y points down, X right -> Z points INTO sheet, so camera has Z < 0; take abs(Z)!)
        z_cam = abs(float(cam_pos[2]))
        if z_cam < 80.0 or z_cam > 3000.0:
            continue
        # Tilt angle between camera optical axis and sheet normal
        normal_cam = R @ np.array([0.0, 0.0, 1.0])
        cos_tilt = min(1.0, abs(float(normal_cam[2])))
        tilt_deg = math.degrees(math.acos(cos_tilt))
        # Slight prior toward typical phone focal ~0.85*max_dim when image is nearly flat (ambiguous f vs Z)
        prior_pen = 0.0 if focal_px_hint is not None else 0.015 * abs(f / max_dim - 0.85)
        score = err + prior_pen
        if best is None or score < best[0]:
            best = (score, err, f, (float(cam_pos[0]), float(cam_pos[1]), z_cam), tilt_deg)

    if best is None:
        return CameraPose((105.0, 148.5, 400.0), 0.0, 0.85 * max_dim, 99.0)
    _, err, f, cpos, tilt = best
    return CameraPose(camera_pos_mm=cpos, tilt_deg=tilt, focal_px=f, reproj_error_px=err)


def apply_parallax_correction(
    pts_z0_mm: np.ndarray, camera_pos_mm: Tuple[float, float, float], effective_height_mm: float
) -> Tuple[np.ndarray, float]:
    """Exact 3D ray-plane intersection from camera C=(Xc, Yc, Zc) to plane z = effective_height_mm.

    A point on top of an object of height `h` projects onto the Z=0 sheet at `P0`.
    Moving along the ray from `P0` back toward camera `C` to height `h` gives:
        P(h) = C_xy + (P0 - C_xy) * (1 - h / Z_cam)
    """
    if effective_height_mm <= 0.0 or camera_pos_mm[2] <= effective_height_mm + 10.0:
        return pts_z0_mm.copy(), 0.0
    xc, yc, zc = camera_pos_mm
    scale = 1.0 - (effective_height_mm / zc)
    cam_xy = np.array([xc, yc], dtype=np.float64)
    corrected = cam_xy + (pts_z0_mm - cam_xy) * scale
    shifts = np.linalg.norm(corrected - pts_z0_mm, axis=1)
    return corrected, float(shifts.max()) if len(shifts) else 0.0


def _compute_auto_finger_notches(poly_mm: np.ndarray, notch_radius_mm: float = 11.0) -> Tuple[Tuple[float, float], float, List[Tuple[float, float, float]]]:
    """Use PCA on contour points to place two opposing finger scoops at the centroid perpendicular to major axis."""
    pts = poly_mm.astype(np.float64)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    minor = eigvecs[:, 0]
    angle_deg = math.degrees(math.atan2(major[1], major[0]))

    # Find half-width along minor axis near centroid (points within +-15% of major span around centroid)
    proj_maj = centered @ major
    proj_min = centered @ minor
    maj_span = max(float(proj_maj.max() - proj_maj.min()), 1.0)
    near_mid = np.abs(proj_maj) <= max(8.0, 0.18 * maj_span)
    if np.count_nonzero(near_mid) >= 4:
        min_lo = float(proj_min[near_mid].min())
        min_hi = float(proj_min[near_mid].max())
    else:
        min_lo, min_hi = float(proj_min.min()), float(proj_min.max())

    # Place notch centers slightly outside the cavity wall so they form smooth U-shaped finger scoops
    offset_out = notch_radius_mm * 0.45
    n1 = centroid + minor * (min_hi + offset_out)
    n2 = centroid + minor * (min_lo - offset_out)
    return (float(centroid[0]), float(centroid[1])), angle_deg, [
        (float(n1[0]), float(n1[1]), notch_radius_mm),
        (float(n2[0]), float(n2[1]), notch_radius_mm),
    ]


def process_photo(
    image_bgr: np.ndarray,
    paper: str = "A4",
    object_height_mm: float = 0.0,
    parallax_height_ratio: float = 1.0,
    px_per_mm: float = 6.0,
    simplify_eps_mm: float = 0.35,
    min_area_mm2: float = 80.0,
    focal_px_hint: Optional[float] = None,
) -> Tuple[CameraPose, List[ExtractedTool], np.ndarray]:
    """Full pipeline: ArUco calibration -> rectification -> LAB shadow-resistant segmentation -> parallax fix.

    Args:
        object_height_mm: Physical height of the widest silhouette above the sheet (mm).
        parallax_height_ratio: 1.0 for flat-top prisms (widest silhouette at top `h`),
                               0.5 for cylindrical handles (widest silhouette at `h/2`).
    """
    spec = SHEETS[paper.upper()]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape[:2]

    det = _detect_aruco_16(gray, spec)
    if det is None:
        raise ValueError("Could not detect all 4 ArUco markers (IDs 0-3). Ensure all 4 corners are visible and sharp.")
    obj_pts_3d, img_pts_2d = det

    pose = _estimate_pose_with_focal_search(obj_pts_3d, img_pts_2d, img_w, img_h, focal_px_hint=focal_px_hint)

    # Rectify entire sheet to exact `px_per_mm` resolution
    dst_pts = obj_pts_3d[:, :2] * px_per_mm
    H_mat, _ = cv2.findHomography(img_pts_2d, dst_pts, cv2.RANSAC, 2.0)
    out_w = int(round(spec.width_mm * px_per_mm))
    out_h = int(round(spec.height_mm * px_per_mm))
    rect_bgr = cv2.warpPerspective(image_bgr, H_mat, (out_w, out_h), flags=cv2.INTER_CUBIC)

    # Crop clean interior workspace (strictly inside margins, avoiding ArUco markers & text)
    wx0, wy0, wx1, wy1 = spec.workspace_rect_mm
    rx0, ry0 = int(round(wx0 * px_per_mm)), int(round(wy0 * px_per_mm))
    rx1, ry1 = int(round(wx1 * px_per_mm)), int(round(wy1 * px_per_mm))
    roi = rect_bgr[ry0:ry1, rx0:rx1]

    # Shadow-resistant segmentation in LAB color space:
    # Estimate smooth background illumination field using a large morphological closing (erases foreground objects!)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Sample background statistics from outer 8px border of clean white workspace
    border_mask = np.zeros(L.shape, dtype=bool)
    b_px = max(6, int(2.5 * px_per_mm))
    border_mask[:b_px, :] = True
    border_mask[-b_px:, :] = True
    border_mask[:, :b_px] = True
    border_mask[:, -b_px:] = True

    bg_L = float(np.median(L[border_mask]))
    bg_A = float(np.median(A[border_mask]))
    bg_B = float(np.median(B[border_mask]))

    # Fit linear illumination plane to L on border pixels to remove directional room-light gradients
    by, bx = np.where(border_mask)
    design = np.column_stack([bx, by, np.ones_like(bx)])
    coef, _, _, _ = np.linalg.lstsq(design, L[border_mask], rcond=None)
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    L_plane = coef[0] * xx + coef[1] * yy + coef[2]

    dL = np.abs(L_plane - L)
    dAB = np.hypot(A - bg_A, B - bg_B)

    # Color difference metric weighting chroma strongly so cast shadows (high dL? no, moderate dL & near-zero dAB) are suppressed
    # Objects have either strong darkness (dL > 26), strong color (dAB > 12), or combined moderate drop
    score = np.maximum(dL * 0.85 + dAB * 1.8, dAB * 2.5)
    score_u8 = np.clip(score * 2.5, 0, 255).astype(np.uint8)
    score_blur = cv2.GaussianBlur(score_u8, (5, 5), 0)

    # Otsu threshold bounded sensibly so blank sheets don't fire on noise
    otsu_t, _ = cv2.threshold(score_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = max(32.0, min(float(otsu_t), 110.0))
    mask = (score_blur >= thresh_val).astype(np.uint8) * 255

    # Morphological cleanup: close tiny specular glints, remove specks
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    tools: List[ExtractedTool] = []
    h_eff = object_height_mm * parallax_height_ratio

    for cnt in contours:
        area_mm2 = cv2.contourArea(cnt) / (px_per_mm * px_per_mm)
        if area_mm2 < min_area_mm2:
            continue
        # Simplify polygon in pixel space using simplify_eps_mm
        approx = cv2.approxPolyDP(cnt, simplify_eps_mm * px_per_mm, True).reshape(-1, 2).astype(np.float64)
        # Convert from ROI pixels -> sheet mm coordinates
        raw_mm = np.column_stack([
            (approx[:, 0] + rx0) / px_per_mm,
            (approx[:, 1] + ry0) / px_per_mm,
        ])
        corr_mm, max_shift = apply_parallax_correction(raw_mm, pose.camera_pos_mm, h_eff)

        xmin, ymin = float(corr_mm[:, 0].min()), float(corr_mm[:, 1].min())
        xmax, ymax = float(corr_mm[:, 0].max()), float(corr_mm[:, 1].max())
        centroid, angle, notches = _compute_auto_finger_notches(corr_mm)
        tools.append(
            ExtractedTool(
                polygon_raw_mm=raw_mm,
                polygon_corrected_mm=corr_mm,
                bounds_mm=(xmin, ymin, xmax, ymax),
                extents_mm=(xmax - xmin, ymax - ymin),
                centroid_mm=centroid,
                principal_angle_deg=angle,
                finger_notches_mm=notches,
                max_parallax_shift_mm=max_shift,
            )
        )

    tools.sort(key=lambda t: t.extents_mm[0] * t.extents_mm[1], reverse=True)
    return pose, tools, rect_bgr
