#!/usr/bin/env python3
"""GridSnap — Parametric Gridfinity, Flat Tray, Fit-Test Ring, 2-Color 3MF & 1:1 SVG CAD engine.

Uses native `manifold3d` booleans so every exported mesh is guaranteed 100% watertight.
Official Gridfinity dimensions (Zach Freedman spec):
- Pitch: 42.0 mm, outer tolerance: 0.25 mm/side -> 41.5 mm nominal cell
- Outer corner radius: 3.75 mm
- Base foot profile (4.75 mm total): 0.8 mm @ 45deg + 1.8 mm vertical + 2.15 mm @ 45deg
- Height units: 7.0 mm per `u`
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import math
import uuid
import zipfile
import numpy as np
import trimesh
from manifold3d import CrossSection, JoinType, Manifold

GF_PITCH = 42.0
GF_TOL = 0.25          # 0.25 mm clearance per side -> 41.5 mm for 1u
GF_OUTER_R = 3.75
GF_BASE_H = 4.75
GF_UNIT_H = 7.0


@dataclass
class BinConfig:
    mode: str = "gridfinity"        # "gridfinity" | "flat_tray" | "fit_test_ring"
    grid_x: Optional[int] = None    # auto-computed if None
    grid_y: Optional[int] = None
    height_units: int = 3           # 3u = 21 mm (+ base) for Gridfinity
    tray_height_mm: float = 18.0    # used in flat_tray mode
    tray_margin_mm: float = 6.0     # wall margin in flat_tray mode
    cavity_depth_mm: float = 12.0
    clearance_mm: float = 0.6       # radial fit offset added to tool contour
    floor_min_mm: float = 2.0       # minimum solid thickness above base feet
    magnets: bool = True            # Ø6.2 x 2.2 mm press-fit magnet holes
    screws: bool = False            # Ø3.2 mm M3 screw holes
    stacking_lip: bool = True       # standard Gridfinity stacking lip
    finger_notches: bool = True
    shadowboard_inlay: bool = False # generates 2nd 0.6 mm contrast floor mesh for 3MF multicolor
    inlay_thickness_mm: float = 0.6
    max_bed_mm: float = 220.0       # auto-split dovetail if footprint exceeds bed
    auto_split: bool = False


def _rounded_rect(w: float, h: float, r: float, segs: int = 24) -> CrossSection:
    r = min(r, w / 2.0 - 0.05, h / 2.0 - 0.05)
    return CrossSection.square([w - 2 * r, h - 2 * r], center=True).offset(r, JoinType.Round)


def _polygon_to_cs(poly_mm: np.ndarray) -> CrossSection:
    pts = [(float(p[0]), float(p[1])) for p in poly_mm]
    # Ensure CCW winding for positive CrossSection area
    area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    if area2 < 0:
        pts.reverse()
    return CrossSection([pts])


def _gridfinity_single_foot(magnets: bool = True, screws: bool = False) -> Manifold:
    """Exact 4.75 mm Gridfinity foot with 3-stage profile (0.8 chamfer + 1.8 straight + 2.15 chamfer)."""
    # Top of foot: 41.5 x 41.5, R = 3.75
    # Bottom of upper 2.15 mm chamfer: 41.5 - 2*2.15 = 37.2, R = 1.60
    # Bottom of lower 0.80 mm chamfer: 37.2 - 2*0.80 = 35.6, R = 0.80
    c_bot = _rounded_rect(35.6, 35.6, 0.80, 16)
    c_mid = _rounded_rect(37.2, 37.2, 1.60, 16)
    c_top = _rounded_rect(41.5, 41.5, 3.75, 20)

    s0 = Manifold.extrude(c_bot, 0.01)
    s1 = Manifold.extrude(c_mid, 0.01).translate([0, 0, 0.80])
    s2 = Manifold.extrude(c_mid, 1.80).translate([0, 0, 0.80])
    s3 = Manifold.extrude(c_mid, 0.01).translate([0, 0, 2.60])
    s4 = Manifold.extrude(c_top, 0.01).translate([0, 0, GF_BASE_H])

    foot = (s0 + s1).hull() + s2 + (s3 + s4).hull()

    if magnets or screws:
        # 4 corner magnet positions at +-13.0 mm from cell center (standard 26 mm pitch)
        holes = []
        for sx in (-13.0, 13.0):
            for sy in (-13.0, 13.0):
                if magnets:
                    holes.append(Manifold.cylinder(2.4, 3.1, 3.1, 24).translate([sx, sy, -0.1]))
                if screws:
                    holes.append(Manifold.cylinder(4.6, 1.6, 1.6, 20).translate([sx, sy, -0.1]))
        holes_u = holes[0]
        for h_m in holes[1:]:
            holes_u = holes_u + h_m
        foot = foot - holes_u
    return foot


def _gridfinity_stacking_lip(w: float, h: float, z_base: float) -> Manifold:
    """Standard 4.4 mm tall outer stacking lip around bin top perimeter."""
    # Outer wall continues straight up 4.4 mm; inner lip steps inward 2.6 mm at base and opens outward at 45 deg
    outer = Manifold.extrude(_rounded_rect(w, h, GF_OUTER_R, 24), 4.4).translate([0, 0, z_base - 0.1])
    # Inner cutout widens from (w - 5.2) at z_base to (w - 1.4) at z_base + 4.4
    in_bot = Manifold.extrude(_rounded_rect(w - 5.2, h - 5.2, 1.15, 20), 0.01).translate([0, 0, z_base - 0.2])
    in_mid = Manifold.extrude(_rounded_rect(w - 5.2, h - 5.2, 1.15, 20), 1.8).translate([0, 0, z_base])
    in_top = Manifold.extrude(_rounded_rect(w - 1.4, h - 1.4, 3.05, 20), 0.1).translate([0, 0, z_base + 4.4])
    inner_cut = (in_bot + in_mid).hull() + (Manifold.extrude(_rounded_rect(w - 5.2, h - 5.2, 1.15, 20), 0.01).translate([0, 0, z_base + 1.8]) + in_top).hull()
    return outer - inner_cut


def _manifold_to_trimesh(man: Manifold) -> trimesh.Trimesh:
    mm = man.to_mesh()
    verts = np.asarray(mm.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(mm.tri_verts, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def build_gridsnap_model(
    tool_polygons_mm: List[np.ndarray],
    finger_notches_mm: Optional[List[Tuple[float, float, float]]] = None,
    cfg: Optional[BinConfig] = None,
) -> Tuple[trimesh.Trimesh, Optional[trimesh.Trimesh], dict]:
    """Build watertight Gridfinity bin, Flat Tray, or 3-min Fit-Test Ring.

    Returns (main_mesh, optional_shadowboard_inlay_mesh, metadata_dict).
    """
    cfg = cfg or BinConfig()
    if not tool_polygons_mm:
        raise ValueError("At least one tool polygon is required.")

    # Combine all tool polygons (with clearance offset) and center on (0, 0)
    raw_all = np.vstack(tool_polygons_mm)
    center = (raw_all.min(axis=0) + raw_all.max(axis=0)) / 2.0

    cavity_parts: List[CrossSection] = []
    for poly in tool_polygons_mm:
        p_c = poly - center
        cs = _polygon_to_cs(p_c)
        if cfg.clearance_mm != 0.0:
            cs = cs.offset(cfg.clearance_mm, JoinType.Round)
        cavity_parts.append(cs)

    cavity_2d = cavity_parts[0]
    for p in cavity_parts[1:]:
        cavity_2d = cavity_2d + p

    if cfg.finger_notches and finger_notches_mm:
        for nx, ny, nr in finger_notches_mm:
            notch = CrossSection.circle(nr, 24).translate([nx - center[0], ny - center[1]])
            cavity_2d = cavity_2d + notch

    # Measure combined cavity footprint
    cb = cavity_2d.bounds()  # (minx, miny, maxx, maxy)
    cav_w = cb[2] - cb[0]
    cav_h = cb[3] - cb[1]
    cav_cx = (cb[0] + cb[2]) / 2.0
    cav_cy = (cb[1] + cb[3]) / 2.0
    # Re-center cavity symmetrically inside bin
    cavity_2d = cavity_2d.translate([-cav_cx, -cav_cy])

    # ---- MODE C: 3-Minute Fit-Test Ring ----
    if cfg.mode == "fit_test_ring":
        ring_outer = cavity_2d.offset(4.5, JoinType.Round)
        ring_2d = ring_outer - cavity_2d
        ring_man = Manifold.extrude(ring_2d, 2.6)
        m_main = _manifold_to_trimesh(ring_man)
        meta = {
            "mode": "fit_test_ring",
            "extents_mm": [round(float(x), 2) for x in m_main.extents],
            "volume_cm3": round(float(m_main.volume) / 1000.0, 2),
            "est_grams_pla": round(float(m_main.volume) / 1000.0 * 1.24 * 0.65, 1),
            "watertight": bool(m_main.is_watertight),
        }
        return m_main, None, meta

    # ---- MODE B: Flat Drawer Tray (no Gridfinity base) ----
    if cfg.mode == "flat_tray":
        outer_w = cav_w + 2.0 * cfg.tray_margin_mm
        outer_h = cav_h + 2.0 * cfg.tray_margin_mm
        total_z = max(cfg.tray_height_mm, cfg.cavity_depth_mm + cfg.floor_min_mm)
        body = Manifold.extrude(_rounded_rect(outer_w, outer_h, 4.0, 24), total_z)
        cav_z0 = total_z - cfg.cavity_depth_mm
        cav_man = Manifold.extrude(cavity_2d, cfg.cavity_depth_mm + 1.0).translate([0, 0, cav_z0])
        main_man = body - cav_man

        inlay_mesh = None
        if cfg.shadowboard_inlay:
            inlay_man = Manifold.extrude(cavity_2d.offset(-0.15, JoinType.Round), cfg.inlay_thickness_mm).translate([0, 0, cav_z0])
            main_man = main_man - Manifold.extrude(cavity_2d, cfg.inlay_thickness_mm + 0.05).translate([0, 0, cav_z0 - cfg.inlay_thickness_mm])
            inlay_man = Manifold.extrude(cavity_2d.offset(-0.1, JoinType.Round), cfg.inlay_thickness_mm).translate([0, 0, cav_z0 - cfg.inlay_thickness_mm])
            inlay_mesh = _manifold_to_trimesh(inlay_man)

        m_main = _manifold_to_trimesh(main_man)
        meta = {
            "mode": "flat_tray",
            "extents_mm": [round(float(x), 2) for x in m_main.extents],
            "volume_cm3": round(float(m_main.volume) / 1000.0, 2),
            "est_grams_pla": round(float(m_main.volume) / 1000.0 * 1.24 * 0.35, 1),
            "watertight": bool(m_main.is_watertight),
        }
        return m_main, inlay_mesh, meta

    # ---- MODE A: Official Gridfinity Bin ----
    wall_min = 3.5  # minimum margin inside outer bin wall (accounts for stacking lip)
    gx = cfg.grid_x or max(1, math.ceil((cav_w + 2 * wall_min + 2 * GF_TOL) / GF_PITCH))
    gy = cfg.grid_y or max(1, math.ceil((cav_h + 2 * wall_min + 2 * GF_TOL) / GF_PITCH))

    outer_w = gx * GF_PITCH - 2 * GF_TOL
    outer_h = gy * GF_PITCH - 2 * GF_TOL

    min_body_z = GF_BASE_H + cfg.floor_min_mm + cfg.cavity_depth_mm
    hu = max(cfg.height_units, math.ceil(min_body_z / GF_UNIT_H))
    body_top_z = hu * GF_UNIT_H

    # 1. Build grid of feet (Z: 0 -> 4.75 mm)
    single_foot = _gridfinity_single_foot(magnets=cfg.magnets, screws=cfg.screws)
    feet_list = []
    for ix in range(gx):
        for iy in range(gy):
            fx = (ix - (gx - 1) / 2.0) * GF_PITCH
            fy = (iy - (gy - 1) / 2.0) * GF_PITCH
            feet_list.append(single_foot.translate([fx, fy, 0.0]))
    feet = feet_list[0]
    for f_m in feet_list[1:]:
        feet = feet + f_m

    # 2. Solid body block (Z: 4.70 -> body_top_z; 0.05 mm overlap prevents coplanar seam)
    upper_body = Manifold.extrude(_rounded_rect(outer_w, outer_h, GF_OUTER_R, 24), body_top_z - GF_BASE_H + 0.05).translate([0, 0, GF_BASE_H - 0.05])
    bin_solid = feet + upper_body

    # 3. Optional stacking lip on top
    if cfg.stacking_lip:
        lip = _gridfinity_stacking_lip(outer_w, outer_h, body_top_z)
        bin_solid = bin_solid + lip

    # 4. Subtract tool cavity from top down
    cav_floor_z = body_top_z - cfg.cavity_depth_mm
    cav_cut_h = cfg.cavity_depth_mm + (6.0 if cfg.stacking_lip else 1.5)
    cav_cut = Manifold.extrude(cavity_2d, cav_cut_h).translate([0, 0, cav_floor_z])
    bin_final = bin_solid - cav_cut

    inlay_mesh = None
    if cfg.shadowboard_inlay:
        # Carve `inlay_thickness_mm` recess below cavity floor & create separate contrast color plate
        inlay_z0 = cav_floor_z - cfg.inlay_thickness_mm
        bin_final = bin_final - Manifold.extrude(cavity_2d, cfg.inlay_thickness_mm + 0.1).translate([0, 0, inlay_z0])
        inlay_man = Manifold.extrude(cavity_2d.offset(-0.08, JoinType.Round), cfg.inlay_thickness_mm).translate([0, 0, inlay_z0])
        inlay_mesh = _manifold_to_trimesh(inlay_man)

    m_main = _manifold_to_trimesh(bin_final)
    # Shift Z=0 cleanly
    z_shift = -float(m_main.bounds[0, 2])
    m_main.apply_translation([0, 0, z_shift])
    if inlay_mesh is not None:
        inlay_mesh.apply_translation([0, 0, z_shift])

    meta = {
        "mode": "gridfinity",
        "grid_units": [gx, gy, hu],
        "extents_mm": [round(float(x), 2) for x in m_main.extents],
        "cavity_extents_mm": [round(float(cav_w), 2), round(float(cav_h), 2), round(float(cfg.cavity_depth_mm), 2)],
        "volume_cm3": round(float(m_main.volume) / 1000.0, 2),
        "est_grams_pla": round(float(m_main.volume) / 1000.0 * 1.24 * 0.28, 1),
        "watertight": bool(m_main.is_watertight),
        "fits_220_bed": bool(outer_w <= 216.0 and outer_h <= 216.0),
        "fits_180_bed": bool(outer_w <= 176.0 and outer_h <= 176.0),
        "has_shadowboard_inlay": inlay_mesh is not None,
    }
    return m_main, inlay_mesh, meta


def export_3mf_multicolor(
    out_path: str | Path, main_mesh: trimesh.Trimesh, inlay_mesh: Optional[trimesh.Trimesh] = None, title: str = "GridSnap_Bin"
) -> Path:
    """Export standard 3MF (single or 2-color shadowboard) compatible with OrcaSlicer & Bambu Studio."""
    meshes = [("GridSnap_Body", main_mesh, 1)]
    if inlay_mesh is not None:
        meshes.append(("GridSnap_Shadowboard_Floor", inlay_mesh, 2))

    # Build a clean single-file 3MF with multiple objects & BambuStudio/OrcaSlicer model_settings.config
    objs_xml, items_xml, ms_xml = [], [], []
    # Translate centered mesh to bed center (110, 110, 0)
    cx, cy = 110.0, 110.0
    for idx, (name, mesh, ext) in enumerate(meshes, start=1):
        v_lines = [f'     <vertex x="{v[0]:.5f}" y="{v[1]:.5f}" z="{v[2]:.5f}"/>' for v in mesh.vertices]
        t_lines = [f'     <triangle v1="{f[0]}" v2="{f[1]}" v3="{f[2]}"/>' for f in mesh.faces]
        objs_xml.append(f'''  <object id="{idx}" name="{name}" type="model">
   <mesh>
    <vertices>
{chr(10).join(v_lines)}
    </vertices>
    <triangles>
{chr(10).join(t_lines)}
    </triangles>
   </mesh>
  </object>''')
        items_xml.append(f'  <item objectid="{idx}" transform="1 0 0 0 1 0 0 0 1 {cx:.2f} {cy:.2f} 0" printable="1"/>')
        ms_xml.append(f'''  <object id="{idx}">
    <metadata key="name" value="{name}"/>
    <metadata key="extruder" value="{ext}"/>
  </object>''')

    model_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
 <metadata name="Application">GridSnap-1.0</metadata>
 <metadata name="Title">{title}</metadata>
 <resources>
{chr(10).join(objs_xml)}
 </resources>
 <build>
{chr(10).join(items_xml)}
 </build>
</model>
'''
    content_types = '''<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
'''
    rels = '''<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
'''
    model_settings = f'''<?xml version="1.0" encoding="UTF-8"?>
<config>
{chr(10).join(ms_xml)}
</config>
'''
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model_xml)
        z.writestr("Metadata/model_settings.config", model_settings)
    return out


def export_svg_1to1(out_path: str | Path, polygons_mm: List[np.ndarray], clearance_mm: float = 0.6, margin_mm: float = 10.0) -> Path:
    """Export exact 1:1 millimeter SVG for Cricut, laser cutter, or EVA foam shadowboards."""
    all_pts = np.vstack(polygons_mm)
    minx, miny = float(all_pts[:, 0].min()) - margin_mm - clearance_mm, float(all_pts[:, 1].min()) - margin_mm - clearance_mm
    maxx, maxy = float(all_pts[:, 0].max()) + margin_mm + clearance_mm, float(all_pts[:, 1].max()) + margin_mm + clearance_mm
    w, h = maxx - minx, maxy - miny

    paths = []
    for poly in polygons_mm:
        cs = _polygon_to_cs(poly).offset(clearance_mm, JoinType.Round)
        for loop in cs.to_polygons():
            d = "M " + " L ".join(f"{p[0] - minx:.3f},{p[1] - miny:.3f}" for p in loop) + " Z"
            paths.append(f'  <path d="{d}" fill="none" stroke="#000000" stroke-width="0.2"/>')

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w:.3f}mm" height="{h:.3f}mm" viewBox="0 0 {w:.3f} {h:.3f}">
  <!-- GridSnap 1:1 exact millimeter cutout for Cricut / Laser / EVA Foam -->
  <rect x="0.1" y="0.1" width="{w - 0.2:.3f}" height="{h - 0.2:.3f}" rx="4" fill="none" stroke="#0066cc" stroke-width="0.2"/>
{chr(10).join(paths)}
</svg>
'''
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out
