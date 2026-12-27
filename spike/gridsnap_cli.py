#!/usr/bin/env python3
"""GridSnap CLI (Fase 0) — Turn any smartphone photo on the GridSnap A4 sheet into STL / 2-color 3MF / 1:1 SVG."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2

from vision import process_photo
from gridfinity_cad import BinConfig, build_gridsnap_model, export_3mf_multicolor, export_svg_1to1


def main():
    ap = argparse.ArgumentParser(description="GridSnap photo-to-Gridfinity CLI (with 3D parallax correction)")
    ap.add_argument("photo", help="Input smartphone photo (JPG/PNG) on GridSnap ArUco calibration sheet")
    ap.add_argument("-o", "--outdir", default="./out", help="Output directory")
    ap.add_argument("--paper", default="A4", choices=["A4", "LETTER"])
    ap.add_argument("--height", type=float, default=15.0, help="Object thickness in mm for 3D parallax fix")
    ap.add_argument("--depth", type=float, default=12.0, help="Cavity depth in mm")
    ap.add_argument("--clearance", type=float, default=0.6, help="Fit clearance per side in mm")
    ap.add_argument("--mode", default="gridfinity", choices=["gridfinity", "flat_tray", "fit_test_ring"])
    ap.add_argument("--shadowboard", action="store_true", help="Export 2-color shadowboard 3MF")
    ap.add_argument("--no-magnets", action="store_true")
    ap.add_argument("--no-lip", action="store_true")
    ap.add_argument("--svg", action="store_true", help="Also export 1:1 mm SVG (Cricut / Laser / EVA foam)")
    args = ap.parse_args()

    img = cv2.imread(args.photo)
    if img is None:
        raise SystemExit(f"Could not read image: {args.photo}")

    pose, tools, rect = process_photo(img, paper=args.paper, object_height_mm=args.height)
    if not tools:
        raise SystemExit("No tool contours detected inside workspace.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outdir / "rectified_debug.jpg"), rect)

    polys = [t.polygon_corrected_mm for t in tools]
    notches = [n for t in tools for n in t.finger_notches_mm]
    cfg = BinConfig(
        mode=args.mode,
        cavity_depth_mm=args.depth,
        clearance_mm=args.clearance,
        magnets=not args.no_magnets,
        stacking_lip=not args.no_lip,
        shadowboard_inlay=args.shadowboard,
    )
    m_main, m_inlay, meta = build_gridsnap_model(polys, notches, cfg)
    stem = Path(args.photo).stem
    m_main.export(str(outdir / f"{stem}_{args.mode}.stl"))
    export_3mf_multicolor(outdir / f"{stem}_{args.mode}.3mf", m_main, m_inlay, title=f"GridSnap_{stem}")
    if args.svg:
        export_svg_1to1(outdir / f"{stem}_1to1.svg", polys, clearance_mm=args.clearance)

    report = {
        "camera_height_mm": round(pose.camera_pos_mm[2], 1),
        "camera_tilt_deg": round(pose.tilt_deg, 1),
        "tools_found": len(tools),
        "tool_extents_mm": [[round(x, 2) for x in t.extents_mm] for t in tools],
        "max_parallax_corrected_mm": round(max(t.max_parallax_shift_mm for t in tools), 2),
        "cad": meta,
    }
    (outdir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
