import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { BuiltCadResult, Lang } from '../lib/types';
import { STRINGS } from '../lib/i18n';

interface Props {
  cad: BuiltCadResult | null;
  bodyColor: string;
  inlayColor: string;
  labelColor: string;
  loading: boolean;
  lang?: Lang;
}

export function Viewport3D({ cad, bodyColor, inlayColor, labelColor, loading, lang = 'es' }: Props) {
  const t = STRINGS[lang];
  const containerRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const groupRef = useRef<THREE.Group | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#111110');
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(40, el.clientWidth / Math.max(1, el.clientHeight), 0.5, 2000);
    camera.position.set(130, -140, 145);
    camera.up.set(0, 0, 1);
    cameraRef.current = camera;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    el.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controlsRef.current = controls;

    // Workshop studio lights
    scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.35);
    keyLight.position.set(140, -120, 220);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xbae6fd, 0.55);
    fillLight.position.set(-160, 140, 120);
    scene.add(fillLight);
    const rimLight = new THREE.DirectionalLight(0xfbbf24, 0.35);
    rimLight.position.set(0, 180, -80);
    scene.add(rimLight);

    // 42 mm Gridfinity reference floor grid (rotated onto XY plane since Z is up!)
    const grid = new THREE.GridHelper(252, 6, 0x57534e, 0x292524);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -0.05;
    scene.add(grid);

    const group = new THREE.Group();
    scene.add(group);
    groupRef.current = group;

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const ro = new ResizeObserver(() => {
      if (!el) return;
      const w = el.clientWidth;
      const h = Math.max(1, el.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(el);

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, []);

  useEffect(() => {
    const group = groupRef.current;
    if (!group) return;

    // Clear previous meshes cleanly
    while (group.children.length > 0) {
      const child = group.children[0] as THREE.Mesh;
      child.geometry?.dispose();
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material?.dispose();
      group.remove(child);
    }

    if (!cad) return;

    const bodyMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(bodyColor),
      roughness: 0.45,
      metalness: 0.08,
    });
    const inlayMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(inlayColor),
      roughness: 0.38,
      metalness: 0.05,
    });
    const labelMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(labelColor),
      roughness: 0.32,
      metalness: 0.06,
    });

    const addPart = (positions: Float32Array, indices: Uint32Array, mat: THREE.Material, shiftX = 0) => {
      const rawGeo = new THREE.BufferGeometry();
      rawGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      rawGeo.setIndex(new THREE.BufferAttribute(indices, 1));
      // Creased normals keep flat CAD decks razor sharp (no shading streaks around text) while smoothing fillets
      const geo = toCreasedNormals(rawGeo, Math.PI / 6);
      rawGeo.dispose();
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.x = shiftX;
      group.add(mesh);
    };

    cad.mainParts.forEach((p, idx) => {
      const gap = cad.mainParts.length > 1 ? (idx === 0 ? -6 : 6) : 0;
      addPart(p.positions, p.indices, bodyMat, gap);
    });
    cad.inlayParts.forEach((p) => {
      addPart(p.positions, p.indices, inlayMat, 0);
    });
    cad.labelParts.forEach((p) => {
      addPart(p.positions, p.indices, labelMat, 0);
    });

    // Fit camera cleanly to bounding sphere accounting for both vertical and horizontal aspect FOV
    const box = new THREE.Box3().setFromObject(group);
    if (!box.isEmpty() && cameraRef.current && controlsRef.current) {
      const center = new THREE.Vector3();
      const sphere = new THREE.Sphere();
      box.getCenter(center);
      box.getBoundingSphere(sphere);
      const cam = cameraRef.current;
      const vFov = (cam.fov * Math.PI) / 180;
      const hFov = 2 * Math.atan(Math.tan(vFov / 2) * Math.max(0.45, cam.aspect));
      const minFov = Math.min(vFov, hFov);
      const dist = (sphere.radius / Math.sin(minFov / 2)) * 1.12;
      const dir = new THREE.Vector3(0.48, -0.78, 0.64).normalize();
      controlsRef.current.target.copy(center);
      cam.position.copy(center).addScaledVector(dir, dist);
      controlsRef.current.update();
    }
  }, [cad, bodyColor, inlayColor, labelColor]);

  return (
    <div className="relative h-full w-full overflow-hidden rounded-xl border border-stone-800 bg-stone-950">
      <div ref={containerRef} className="h-full w-full" />
      {loading && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-stone-950/70 backdrop-blur-xs">
          <div className="flex items-center gap-2.5 rounded-lg border border-amber-500/40 bg-stone-900 px-4 py-2 text-xs font-mono text-amber-300">
            <span className="h-2 w-2 animate-ping rounded-full bg-amber-400" />
            {t.loadingWasm}
          </div>
        </div>
      )}
      {!cad && !loading && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 text-stone-500">
          <span className="text-sm font-medium">{t.empty3dTitle}</span>
          <span className="text-xs">{t.empty3dDesc}</span>
        </div>
      )}
      {cad && (
        <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-1.5 text-[11px] font-mono">
          <span className="rounded bg-stone-900/90 px-2 py-1 text-stone-200 border border-stone-700/80">
            {cad.stats.extentsMm[0]} × {cad.stats.extentsMm[1]} × {cad.stats.extentsMm[2]} mm
          </span>
          {cad.stats.gridUnits && (
            <span className="rounded bg-amber-500/20 px-2 py-1 text-amber-300 border border-amber-500/40">
              Gridfinity {cad.stats.gridUnits[0]}×{cad.stats.gridUnits[1]}×{cad.stats.gridUnits[2]}u
            </span>
          )}
          <span className="rounded bg-stone-900/90 px-2 py-1 text-stone-300 border border-stone-700/80">
            ~{cad.stats.estGramsPla} g PLA · ~{cad.stats.estMinutes} min · ~{cad.stats.estCostEur.toFixed(2)} €
            {cad.stats.filamentSwaps > 0 ? ` · ${cad.stats.filamentSwaps} ${t.swapsLabel}` : ''}
          </span>
          {cad.stats.bonusPocketActive && (
            <span className="rounded bg-emerald-500/20 px-2 py-1 text-emerald-300 border border-emerald-500/40">
              +Pocket PLA
            </span>
          )}
          {cad.stats.splitPartsCount > 1 && (
            <span className="rounded bg-sky-500/20 px-2 py-1 text-sky-300 border border-sky-500/40">
              Auto-Split ({cad.stats.splitPartsCount}×)
            </span>
          )}
        </div>
      )}
    </div>
  );
}
