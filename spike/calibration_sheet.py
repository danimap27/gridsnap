#!/usr/bin/env python3
"""GridSnap — Exact-scale A4 / US Letter ArUco calibration sheet generator.

Generates a 100% vector PDF with:
- Pure white unmarked central tool workspace (zero grid noise under objects)
- 4 ArUco DICT_4X4_50 markers (IDs 0, 1, 2, 3) at exact known coordinates
- Exterior 100.0 mm ruler bar + corner crop marks to auto-verify 100% printer scale
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import qrcode

GITHUB_URL = "https://github.com/danimap27/gridsnap"
APP_CAMERA_URL = "https://danimap27.github.io/gridsnap/?camera=1"

MM_TO_PT = 72.0 / 25.4

# Exact 4x4 inner payload bits for OpenCV cv2.aruco.DICT_4X4_50 IDs 0..3
# (1 = white cell, 0 = black cell). Surrounded by a 1-cell black border -> 6x6 grid.
# Verified identically against cv2.aruco.generateImageMarker(DICT_4X4_50, id, 6).
ARUCO_4X4_50_BITS: Dict[int, List[List[int]]] = {
    0: [
        [1, 0, 1, 1],
        [0, 1, 0, 1],
        [0, 0, 1, 1],
        [0, 0, 1, 0],
    ],
    1: [
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        [1, 0, 1, 0],
    ],
    2: [
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 1, 0],
        [1, 1, 0, 1],
    ],
    3: [
        [1, 0, 0, 1],
        [1, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 1, 1, 0],
    ],
}


@dataclass(frozen=True)
class SheetSpec:
    name: str
    width_mm: float
    height_mm: float
    margin_mm: float = 10.0
    marker_size_mm: float = 24.0

    @property
    def marker_positions_mm(self) -> Dict[int, Tuple[float, float]]:
        """Top-left corner (x, y) in mm of each marker in top-left origin sheet coords.

        ID 0: Top-Left
        ID 1: Top-Right
        ID 2: Bottom-Right
        ID 3: Bottom-Left
        """
        m = self.margin_mm
        s = self.marker_size_mm
        return {
            0: (m, m),
            1: (self.width_mm - m - s, m),
            2: (self.width_mm - m - s, self.height_mm - m - s),
            3: (m, self.height_mm - m - s),
        }

    def marker_corners_3d(self, marker_id: int) -> List[Tuple[float, float, float]]:
        """Return the 4 OpenCV-ordered corners (TL, TR, BR, BL) in mm (Z=0, top-left origin)."""
        x, y = self.marker_positions_mm[marker_id]
        s = self.marker_size_mm
        return [
            (x, y, 0.0),
            (x + s, y, 0.0),
            (x + s, y + s, 0.0),
            (x, y + s, 0.0),
        ]

    @property
    def workspace_rect_mm(self) -> Tuple[float, float, float, float]:
        """Clean unmarked interior workspace (x_min, y_min, x_max, y_max) in mm."""
        pad = self.margin_mm + self.marker_size_mm + 4.0
        return (self.margin_mm + 2.0, pad, self.width_mm - self.margin_mm - 2.0, self.height_mm - pad)


SHEETS: Dict[str, SheetSpec] = {
    "A4": SheetSpec("A4", 210.0, 297.0),
    "LETTER": SheetSpec("LETTER", 215.9, 279.4),
}


def get_aruco_grid(marker_id: int) -> List[List[int]]:
    """Return 6x6 grid (0=black, 1=white) using OpenCV if installed, else verified table."""
    try:
        import cv2
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        img = cv2.aruco.generateImageMarker(d, marker_id, 6)
        return [[1 if int(img[r, c]) > 127 else 0 for c in range(6)] for r in range(6)]
    except Exception:
        inner = ARUCO_4X4_50_BITS[marker_id]
        grid = [[0] * 6 for _ in range(6)]
        for r in range(4):
            for c in range(4):
                grid[r + 1][c + 1] = inner[r][c]
        return grid


def generate_calibration_pdf(output_path: str | Path, paper: str = "A4", qr_url: str = APP_CAMERA_URL) -> Path:
    """Write a pure vector PDF 1.4 calibration sheet with exact millimeter dimensions."""
    spec = SHEETS[paper.upper()]
    w_pt = spec.width_mm * MM_TO_PT
    h_pt = spec.height_mm * MM_TO_PT

    def to_pdf_xy(x_mm: float, y_mm_top: float) -> Tuple[float, float]:
        return x_mm * MM_TO_PT, h_pt - (y_mm_top * MM_TO_PT)

    ops: List[str] = []

    # 1. Draw the 4 ArUco markers as exact vector squares
    ops.append("0 0 0 rg")
    cell_mm = spec.marker_size_mm / 6.0
    cell_pt = cell_mm * MM_TO_PT
    for mid, (mx, my) in spec.marker_positions_mm.items():
        grid = get_aruco_grid(mid)
        for r in range(6):
            for c in range(6):
                if grid[r][c] == 0:
                    px, py_top = to_pdf_xy(mx + c * cell_mm, my + r * cell_mm)
                    py = py_top - cell_pt
                    # Slight 0.05pt overlap eliminates hairline subpixel seams on PDF renderers
                    ops.append(f"{px:.3f} {py:.3f} {cell_pt + 0.05:.3f} {cell_pt + 0.05:.3f} re f")

    # 2. Top margin 100.0 mm exact scale verification bar (outside tool area!)
    bar_len = 100.0
    bar_x0 = (spec.width_mm - bar_len) / 2.0
    bar_y = spec.margin_mm + 11.0
    ops.append("0.25 0.25 0.25 RG 0.6 w")
    x0_pt, y0_pt = to_pdf_xy(bar_x0, bar_y)
    x1_pt, _ = to_pdf_xy(bar_x0 + bar_len, bar_y)
    ops.append(f"{x0_pt:.3f} {y0_pt:.3f} m {x1_pt:.3f} {y0_pt:.3f} l S")
    for mm_tick in range(0, 101, 10):
        tx, _ = to_pdf_xy(bar_x0 + mm_tick, bar_y)
        tick_h = 4.0 * MM_TO_PT if mm_tick % 50 == 0 else 2.2 * MM_TO_PT
        ops.append(f"{tx:.3f} {y0_pt - tick_h/2:.3f} m {tx:.3f} {y0_pt + tick_h/2:.3f} l S")

    # 3. Very subtle corner registration ticks around the clean workspace (margin only, zero clutter)
    ops.append("0.75 0.75 0.75 RG 0.4 w")
    wx0, wy0, wx1, wy1 = spec.workspace_rect_mm
    tick = 5.0
    for (cx, cy, dx, dy) in [
        (wx0, wy0, tick, tick),
        (wx1, wy0, -tick, tick),
        (wx0, wy1, tick, -tick),
        (wx1, wy1, -tick, -tick),
    ]:
        p0 = to_pdf_xy(cx, cy)
        px = to_pdf_xy(cx + dx, cy)
        py = to_pdf_xy(cx, cy + dy)
        ops.append(f"{p0[0]:.3f} {p0[1]:.3f} m {px[0]:.3f} {px[1]:.3f} l S")
        ops.append(f"{p0[0]:.3f} {p0[1]:.3f} m {py[0]:.3f} {py[1]:.3f} l S")

    # 4. Vector QR code in bottom margin (strictly outside white workspace & >=50 mm away from bottom ArUco markers)
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=1, border=0)
    qr.add_data(qr_url)
    qr.make(fit=True)
    qr_mat = qr.get_matrix()
    qr_n = len(qr_mat)
    qr_size_mm = 16.0
    qr_mod_mm = qr_size_mm / qr_n
    qr_mod_pt = qr_mod_mm * MM_TO_PT
    # Place QR left-of-center in bottom margin, text right beside it
    qr_x0 = spec.margin_mm + spec.markerSizeMm + 16.0 if hasattr(spec, "markerSizeMm") else spec.margin_mm + spec.marker_size_mm + 16.0
    qr_y0 = spec.height_mm - spec.margin_mm - qr_size_mm - 1.5
    ops.append("0 0 0 rg")
    for r in range(qr_n):
        for c in range(qr_n):
            if qr_mat[r][c]:
                px, py_top = to_pdf_xy(qr_x0 + c * qr_mod_mm, qr_y0 + r * qr_mod_mm)
                py = py_top - qr_mod_pt
                ops.append(f"{px:.3f} {py:.3f} {qr_mod_pt + 0.04:.3f} {qr_mod_pt + 0.04:.3f} re f")

    # 5. Header & footer minimal Helvetica labels (strictly outside workspace!)
    def pdf_text(x_mm: float, y_mm: float, text: str, size_pt: float = 8.5, gray: float = 0.25):
        tx, ty = to_pdf_xy(x_mm, y_mm)
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"{gray:.2f} {gray:.2f} {gray:.2f} rg BT /F1 {size_pt:.1f} Tf {tx:.2f} {ty:.2f} Td ({safe}) Tj ET")

    pdf_text(bar_x0, spec.margin_mm + 5.0, f"GridSnap Calibration Mat ({spec.name} {spec.width_mm:.0f}x{spec.height_mm:.0f} mm) - Print at 100% Scale", 8.0, 0.15)
    pdf_text(bar_x0 + 18.0, bar_y + 6.5, "100.0 mm verify bar (auto-checked against paper edges)", 7.0, 0.35)
    tx_info = qr_x0 + qr_size_mm + 4.5
    pdf_text(tx_info, qr_y0 + 4.5, "GridSnap - Scan QR to shoot photo directly", 8.0, 0.15)
    pdf_text(tx_info, qr_y0 + 9.2, "danimap27.github.io/gridsnap", 7.5, 0.25)
    pdf_text(tx_info, qr_y0 + 13.8, "Keep tool in clean white area | Shoot top-down (30-50 cm)", 6.8, 0.40)

    stream = "\n".join(ops).encode("latin-1")

    # Assemble minimal standards-compliant PDF 1.4
    objs: List[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w_pt:.4f} {h_pt:.4f}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n".encode("latin-1"),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objs) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf)
    return out


if __name__ == "__main__":
    import sys
    paper = sys.argv[1] if len(sys.argv) > 1 else "A4"
    out = sys.argv[2] if len(sys.argv) > 2 else f"gridsnap_calibration_{paper.lower()}.pdf"
    p = generate_calibration_pdf(out, paper)
    print(f"Generated {p} ({p.stat().st_size} bytes)")
