import { jsPDF } from 'jspdf';
import QRCode from 'qrcode';
import { PaperType, SHEETS } from './types';
import { getAruco6x6, getMarkerPositionsMm } from './aruco';

export const GRIDSNAP_GITHUB_URL = 'https://github.com/danimap27/gridsnap';
export const GRIDSNAP_CAMERA_QR_URL = 'https://danimap27.github.io/gridsnap/?camera=1';

/**
 * Generates an exact 100%-scale A4 or US Letter calibration mat PDF right in the browser!
 * Identical coordinates to GridSnap Python calibration_sheet.py & MakerWorld 3D corner kit,
 * including a vector QR code that opens the web app directly in camera capture mode (?camera=1).
 */
export function downloadCalibrationPdf(paper: PaperType = 'A4', qrUrl = GRIDSNAP_CAMERA_QR_URL): void {
  const spec = SHEETS[paper];
  const doc = new jsPDF({
    orientation: 'portrait',
    unit: 'mm',
    format: [spec.widthMm, spec.heightMm],
  });

  // 1. Draw the 4 ArUco DICT_4X4_50 markers (24.0 x 24.0 mm) in corners
  const pos = getMarkerPositionsMm(paper);
  const cell = spec.markerSizeMm / 6;
  doc.setFillColor(0, 0, 0);
  for (const id of [0, 1, 2, 3]) {
    const grid = getAruco6x6(id);
    const { x: mx, y: my } = pos[id];
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        if (grid[r][c] === 0) {
          doc.rect(mx + c * cell, my + r * cell, cell + 0.03, cell + 0.03, 'F');
        }
      }
    }
  }

  // 2. Top margin 100.0 mm verification bar (strictly outside white tool area!)
  const barLen = 100;
  const barX = (spec.widthMm - barLen) / 2;
  const barY = spec.marginMm + 12;
  doc.setDrawColor(60, 60, 60);
  doc.setLineWidth(0.25);
  doc.line(barX, barY, barX + barLen, barY);
  for (let mm = 0; mm <= 100; mm += 10) {
    const th = mm % 50 === 0 ? 4.2 : 2.2;
    doc.line(barX + mm, barY - th / 2, barX + mm, barY + th / 2);
  }

  // 3. Minimal corner workspace ticks (zero lines inside tool region!)
  const wx0 = spec.marginMm + 2;
  const wy0 = spec.marginMm + spec.markerSizeMm + 4;
  const wx1 = spec.widthMm - spec.marginMm - 2;
  const wy1 = spec.heightMm - spec.marginMm - spec.markerSizeMm - 4;
  doc.setDrawColor(190, 190, 190);
  doc.setLineWidth(0.18);
  const t = 5;
  doc.line(wx0, wy0, wx0 + t, wy0); doc.line(wx0, wy0, wx0, wy0 + t);
  doc.line(wx1, wy0, wx1 - t, wy0); doc.line(wx1, wy0, wx1, wy0 + t);
  doc.line(wx0, wy1, wx0 + t, wy1); doc.line(wx0, wy1, wx0, wy1 - t);
  doc.line(wx1, wy1, wx1 - t, wy1); doc.line(wx1, wy1, wx1, wy1 - t);

  // 4. Crisp 16x16 mm vector QR code in bottom margin (outside white area & far from ArUco markers)
  const qr = QRCode.create(qrUrl, { errorCorrectionLevel: 'M' });
  const n = qr.modules.size;
  const qrSizeMm = 16;
  const modMm = qrSizeMm / n;
  const qrX0 = spec.marginMm + spec.markerSizeMm + 16;
  const qrY0 = spec.heightMm - spec.marginMm - qrSizeMm - 1.5;
  doc.setFillColor(0, 0, 0);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      if (qr.modules.get(r, c)) {
        doc.rect(qrX0 + c * modMm, qrY0 + r * modMm, modMm + 0.02, modMm + 0.02, 'F');
      }
    }
  }

  // 5. Crisp technical typography in margins only
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8.5);
  doc.setTextColor(35, 35, 35);
  doc.text(
    `GridSnap Calibration Mat (${spec.name} ${spec.widthMm}x${spec.heightMm} mm) - IMPRIMIR AL 100%`,
    spec.widthMm / 2,
    spec.marginMm + 5.5,
    { align: 'center' }
  );

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(7);
  doc.setTextColor(95, 95, 95);
  doc.text('Regla de control: 100,0 mm exactos', spec.widthMm / 2, barY + 5.5, { align: 'center' });

  const txInfo = qrX0 + qrSizeMm + 4.5;
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8);
  doc.setTextColor(35, 35, 35);
  doc.text('GridSnap - Escanea el QR para hacer la foto', txInfo, qrY0 + 4.5);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(7.5);
  doc.setTextColor(65, 65, 65);
  doc.text('danimap27.github.io/gridsnap', txInfo, qrY0 + 9.2);

  doc.setFontSize(6.8);
  doc.setTextColor(105, 105, 105);
  doc.text('Objeto en zona blanca | Foto cenital (30-50 cm) | MIT', txInfo, qrY0 + 13.8);

  doc.save(`GridSnap_Calibration_${spec.name}.pdf`);
}
