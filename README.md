# GridSnap — Photo to Gridfinity (Open Source, Parallax-Corrected, 100% Client-Side)

**Live Web App (GitHub Pages):** https://danimap27.github.io/gridsnap/

Free, zero-paywall, 100% browser-based tool + 3D-printable MakerWorld calibration kit that turns smartphone photos into watertight **Gridfinity bins**, **flat drawer trays**, **3-minute Fit-Test Rings**, **multi-color shadowboard + labeled 3MFs**, and **1:1 millimeter SVGs** (Cricut / laser / EVA foam).

## Why GridSnap?

| Feature | GridSnap (MIT) | Typical 2D Photo Tracers |
|---|---|---|
| **Price / Limits** | **\$0, unlimited, no account** | Paywalls after 2–3 traces (\$8/mo) |
| **3D Parallax Correction** | **Exact ray-plane projection (`solvePnP` / Zhang pose)** | Ignored (`+4` to `+8 mm` bloat on tall tools!) |
| **Clean Workspace + Scale Calib.** | Pure white center + 4 corner ArUco `DICT_4X4_50` + live `100 mm` printed bar scale input + dark cutting-mat mode for shiny metal tools | Printed grids cause noisy contours & 96% scaling bugs |
| **AR Guided Camera & Manual Corners** | Live spirit-level & real-time ArUco viewfinder + draggable 4-corner loupe fallback (PWA installable) | Static upload only |
| **Multicolor Shadowboard & Labels (3MF)** | Built-in `0.6 mm` contrast floor + front/back rim or **inside-cavity per-tool labels** (flush or `+0.6 mm` raised, 2nd or 3rd extruder, OrcaSlicer `<components>` assembly) | Manual CAD editing |
| **Pro Gridfinity CAD** | 45° top entry chamfer, per-tool custom depth, interactive 2D layout & draggable finger scoops, auto-pack, bonus spare-parts pocket (PLA saver), matching Baseplate STL & IKEA drawer spacers | Basic single-depth cutouts |
| **3-Min Fit-Test Ring** | 1-click `2.6 mm` test perimeter (~2 g) | Not available |
| **Multi-Format Export & Portable JSON** | **STL, 2/3-Color 3MF, Baseplate STL, 1:1 SVG (Cricut/Laser), Auto-Split Dovetail, `.gridsnap.json` library backup, ES/EN UI** | STL only or Pro tier |
| **MakerWorld 3D Kit** | Printable 2-color ArUco corners + Z-height gauge | Paper only (96% print scaling bugs) |

## Verified Optical Benchmark (`tests/test_precision.py`)

Synthetic 3D block **`80.0 × 30.0 × 26.0 mm`** photographed from `350 mm` height:
- **Raw 2D homography (no parallax fix):** `87.00 × 32.50 mm` (**`+7.00 mm` error**)
- **GridSnap 3D parallax correction:** `80.54 × 30.09 mm` (**`0.54 / 0.09 mm` error**)

## Repository Layout

- `web/` — 100% static client-side web app (`Vite + React + TypeScript + Tailwind + manifold-3d WASM + Three.js + jsPDF`). Deploy directly to GitHub Pages or Cloudflare Pages.
- `spike/` — Python CV + `manifold3d` CLI (`calibration_sheet.py`, `vision.py`, `gridfinity_cad.py`, `gridsnap_cli.py`).
- `makerworld/` — Parametric 2-color 3D-printable **GridSnap Calibration Kit** (4 upright ArUco A4 corner tiles + 0–60 mm Z-height gauge, 1 color change, fits A1 mini `180×180`).
- `docs/` — Ready-to-print vector calibration sheets (`gridsnap_calibration_a4.pdf`, `gridsnap_calibration_letter.pdf`).
- `tests/` — Optical parallax accuracy & watertight CAD verification tests (`pytest`).

## Quick Start

```bash
# 1. Run Python accuracy & watertight CAD tests
.venv/bin/python -m pytest -s tests/test_precision.py

# 2. Run Web App locally
cd web && npm install && npm run dev

# 3. Build static production bundle (GitHub Pages / Cloudflare Pages)
cd web && npm run build
```

## License

MIT — free to use, modify, self-host, and share.
