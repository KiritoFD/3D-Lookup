import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { renderSensorCanvas, type SteleField } from '../engine/steleField';
import type { DamageFeature, GlyphSlot, RenderMode } from '../engine/types';

export interface CameraPresetTarget {
  id: string;
  yawDeg: number;
  pitchDeg: number;
  distance: number;
  targetY: number;
  targetX?: number;
  nonce: number;
}

interface SteleViewport3DProps {
  field: SteleField;
  renderMode: RenderMode;
  azimuthDeg: number;
  elevationDeg: number;
  sensorYawDeg: number;
  sensorPitchDeg: number;
  focusRect?: [number, number, number, number];
  selectedGlyph: GlyphSlot | null;
  selectedDamage: DamageFeature | null;
  profileLine: [[number, number], [number, number]];
  showFrustum: boolean;
  cameraPreset: CameraPresetTarget | null;
  onSelectSurfacePoint?: (u1000: number, v1000: number) => void;
}

const _desiredCamPos = new THREE.Vector3();
const _desiredTarget = new THREE.Vector3();
const _raycaster = new THREE.Raycaster();
const _pointerNdc = new THREE.Vector2();

function detectSoftwareGl(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function createLimestoneTextures(maxAniso: number): {
  albedo: THREE.CanvasTexture;
  bump: THREE.CanvasTexture;
  roughness: THREE.CanvasTexture;
} {
  const size = 256;
  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const actx = albedoCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bctx = bumpCanvas.getContext('2d')!;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rctx = roughCanvas.getContext('2d')!;

  const aImg = actx.createImageData(size, size);
  const bImg = bctx.createImageData(size, size);
  const rImg = rctx.createImageData(size, size);

  const hash = (x: number, y: number) => {
    const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
    return n - Math.floor(n);
  };
  const vnoise = (x: number, y: number) => {
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    const ux = fx * fx * (3 - 2 * fx);
    const uy = fy * fy * (3 - 2 * fy);
    const a = hash(ix, iy);
    const b = hash(ix + 1, iy);
    const c = hash(ix, iy + 1);
    const d = hash(ix + 1, iy + 1);
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
  };
  const fbm2 = (x: number, y: number) =>
    0.5 * vnoise(x, y) + 0.25 * vnoise(x * 2.05, y * 2.05) + 0.15 * vnoise(x * 4.1, y * 4.1);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const p = (y * size + x) * 4;
      const macro = fbm2(u * 6.5 + 1.2, v * 8.5 + 2.4);
      const grain = vnoise(u * 48, v * 48);
      const strata = 0.5 + 0.5 * Math.sin(v * 22 + u * 2.4 + macro * 3.8);
      const iron = Math.max(0, fbm2(u * 4.0 + 7.2, v * 4.5 + 1.1) - 0.56) * 2.2;

      const base = 78 + (macro - 0.5) * 32 + (strata - 0.5) * 14 + (grain - 0.5) * 18;
      aImg.data[p] = Math.max(24, Math.min(200, Math.round(base * 1.02 + iron * 18)));
      aImg.data[p + 1] = Math.max(24, Math.min(196, Math.round(base * 0.99 + iron * 10)));
      aImg.data[p + 2] = Math.max(22, Math.min(188, Math.round(base * 0.93 - iron * 5)));
      aImg.data[p + 3] = 255;

      const bumpVal = Math.max(0, Math.min(255, Math.round((macro * 0.55 + grain * 0.3 + strata * 0.15) * 255)));
      bImg.data[p] = bumpVal;
      bImg.data[p + 1] = bumpVal;
      bImg.data[p + 2] = bumpVal;
      bImg.data[p + 3] = 255;

      // Roughness strictly in 0.72..0.96 range (authentic matte rough-hewn limestone)
      const roughVal = Math.max(182, Math.min(246, Math.round((0.76 + 0.18 * (1 - macro) + 0.04 * grain) * 255)));
      rImg.data[p] = roughVal;
      rImg.data[p + 1] = roughVal;
      rImg.data[p + 2] = roughVal;
      rImg.data[p + 3] = 255;
    }
  }

  actx.putImageData(aImg, 0, 0);
  bctx.putImageData(bImg, 0, 0);
  rctx.putImageData(rImg, 0, 0);

  const albedo = new THREE.CanvasTexture(albedoCanvas);
  albedo.colorSpace = THREE.SRGBColorSpace;
  albedo.wrapS = THREE.RepeatWrapping;
  albedo.wrapT = THREE.RepeatWrapping;
  albedo.anisotropy = maxAniso;

  const bump = new THREE.CanvasTexture(bumpCanvas);
  bump.wrapS = THREE.RepeatWrapping;
  bump.wrapT = THREE.RepeatWrapping;

  const roughness = new THREE.CanvasTexture(roughCanvas);
  roughness.wrapS = THREE.RepeatWrapping;
  roughness.wrapT = THREE.RepeatWrapping;

  return { albedo, bump, roughness };
}

/**
 * Build a displaced BufferGeometry for the carved stele front face.
 * Every feature is strictly subtractive: carved intaglio strokes, weathered concave troughs,
 * hairline crack fissures, shallow spall basins, and physically absent triangles at chipped voids.
 */
function buildCarvedFaceGeometry(field: SteleField): THREE.BufferGeometry {
  const segX = 116;
  const segY = 144;
  const cols = segX + 1;
  const rows = segY + 1;
  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const validVert = new Uint8Array(cols * rows);

  const { width, height, physW, physH, surfaceZ, baseZ } = field;
  const reliefGain = field.scenario.severeCompound ? 2.85 : 2.5;

  for (let j = 0; j < rows; j++) {
    const v01 = j / segY;
    const fy = Math.min(height - 1, Math.floor(v01 * (height - 1)));
    const wy = (0.5 - v01) * physH;
    for (let i = 0; i < cols; i++) {
      const u01 = i / segX;
      const fx = Math.min(width - 1, Math.floor(u01 * (width - 1)));
      const wx = (u01 - 0.5) * physW;
      const idx = j * cols + i;
      const sIdx = fy * width + fx;
      const z = surfaceZ[sIdx];
      const ok = Number.isFinite(z);
      validVert[idx] = ok ? 1 : 0;

      const bz = baseZ[sIdx];
      const zExag = ok ? bz + (z - bz) * reliefGain : bz - 0.08;

      positions[idx * 3] = wx;
      positions[idx * 3 + 1] = wy;
      positions[idx * 3 + 2] = 0.12 + zExag;

      uvs[idx * 2] = u01;
      uvs[idx * 2 + 1] = 1 - v01;
    }
  }

  const indices: number[] = [];
  for (let j = 0; j < segY; j++) {
    for (let i = 0; i < segX; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      if (validVert[a] && validVert[c] && validVert[b]) {
        indices.push(a, c, b);
      }
      if (validVert[b] && validVert[c] && validVert[d]) {
        indices.push(b, c, d);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Build the solid stone slab backing matching any fractured corners so missing-stone corners
 * physically cut through the stele silhouette rather than exposing an intact rectangular box.
 */
function buildStoneSlabBackingGeometry(field: SteleField): THREE.BufferGeometry {
  const hw = field.physW * 0.5 - 0.008;
  const hh = field.physH * 0.5 - 0.008;
  const shape = new THREE.Shape();

  if (field.scenario.severeCompound) {
    // Fractured upper-left corner & broken lower-right corner strictly recessed inside field.voidMask
    shape.moveTo(-hw + 0.04, -hh);
    shape.lineTo(hw - 0.54, -hh);
    shape.lineTo(hw - 0.48, -hh + 0.16);
    shape.lineTo(hw - 0.36, -hh + 0.34);
    shape.lineTo(hw - 0.18, -hh + 0.52);
    shape.lineTo(hw, -hh + 0.68);
    shape.lineTo(hw, hh - 0.64);
    shape.lineTo(hw - 0.08, hh - 0.52);
    shape.lineTo(hw, hh - 0.36);
    shape.lineTo(hw, hh);
    shape.lineTo(-hw + 0.56, hh);
    shape.lineTo(-hw + 0.42, hh - 0.22);
    shape.lineTo(-hw + 0.26, hh - 0.44);
    shape.lineTo(-hw + 0.14, hh - 0.60);
    shape.lineTo(-hw, hh - 0.72);
    shape.lineTo(-hw, -0.06);
    shape.lineTo(-hw + 0.06, -0.24);
    shape.lineTo(-hw, -0.44);
    shape.closePath();
  } else {
    // Lightly weathered chamfered slab silhouette
    const c = 0.035;
    shape.moveTo(-hw + c, -hh);
    shape.lineTo(hw - c, -hh);
    shape.lineTo(hw, -hh + c);
    shape.lineTo(hw, hh - c);
    shape.lineTo(hw - c, hh);
    shape.lineTo(-hw + 0.09, hh);
    shape.lineTo(-hw, hh - 0.09);
    shape.lineTo(-hw, -hh + c);
    shape.closePath();
  }

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.21,
    bevelEnabled: true,
    bevelThickness: 0.018,
    bevelSize: 0.014,
    bevelSegments: 2,
  });
  geo.translate(0, 0, -0.15);
  return geo;
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(128, 128, 18, 128, 128, 122);
  grad.addColorStop(0, 'rgba(0,0,0,0.72)');
  grad.addColorStop(0.55, 'rgba(0,0,0,0.34)');
  grad.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 256);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createScaleBarTexture(maxAniso: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#24211d';
  ctx.fillRect(0, 0, 128, 512);

  for (let i = 0; i <= 40; i++) {
    const y = 24 + (i / 40) * 464;
    const major = i % 5 === 0;
    ctx.fillStyle = major ? '#c8924a' : '#736c62';
    ctx.fillRect(14, y, major ? 44 : 24, major ? 2.5 : 1.5);
    if (major) {
      ctx.fillStyle = '#d6cfc4';
      ctx.font = '600 15px monospace';
      ctx.fillText(`${200 - i * 5}`, 66, y + 5);
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAniso;
  return tex;
}

export const SteleViewport3D: React.FC<SteleViewport3DProps> = ({
  field,
  renderMode,
  azimuthDeg,
  elevationDeg,
  sensorYawDeg,
  sensorPitchDeg,
  focusRect,
  selectedGlyph,
  selectedDamage,
  profileLine,
  showFrustum,
  cameraPreset,
  onSelectSurfacePoint,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);

  const sceneStateRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    keyLight: THREE.DirectionalLight;
    monumentGroup: THREE.Group;
    stoneTextures: {
      albedo: THREE.CanvasTexture;
      bump: THREE.CanvasTexture;
      roughness: THREE.CanvasTexture;
    };
    carvedFaceMesh: THREE.Mesh | null;
    carvedFaceTex: THREE.CanvasTexture | null;
    carvedCanvas: HTMLCanvasElement;
    backingMesh: THREE.Mesh | null;
    cavityInnerMesh: THREE.Mesh | null;
    crownMesh: THREE.Mesh | null;
    overlayGroup: THREE.Group;
    frustumGroup: THREE.Group;
    requestRender: () => void;
    transitionActive: boolean;
    targetCamPos: THREE.Vector3;
    targetLookAt: THREE.Vector3;
    isSoftwareGl: boolean;
  } | null>(null);

  const onSelectRef = useRef(onSelectSurfacePoint);
  onSelectRef.current = onSelectSurfacePoint;

  // 1. Initialize Three.js WebGL context once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();
    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x11100f);
    scene.fog = new THREE.FogExp2(0x11100f, 0.082);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envRT = pmremGenerator.fromScene(new RoomEnvironment(), 0.04);
    scene.environment = envRT.texture;
    pmremGenerator.dispose();

    const camera = new THREE.PerspectiveCamera(
      36,
      (container.clientWidth || 800) / Math.max(1, container.clientHeight || 600),
      0.1,
      40,
    );
    camera.position.set(1.04, 1.54, 4.88);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.minDistance = 1.35;
    controls.maxDistance = 8.5;
    controls.maxPolarAngle = Math.PI * 0.56;
    controls.target.set(0, 1.24, 0.12);
    controls.update();

    // 3-Point Conservation Gallery Studio Lighting (warm raking tungsten + cool gallery fill)
    const hemi = new THREE.HemisphereLight(0xbcc6d4, 0x241f1a, 0.58);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffecd0, 1.92);
    keyLight.position.set(2.4, 2.5, 2.2);
    keyLight.castShadow = !isSoftwareGl;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 12;
    keyLight.shadow.camera.left = -2.4;
    keyLight.shadow.camera.right = 2.4;
    keyLight.shadow.camera.top = 2.8;
    keyLight.shadow.camera.bottom = -1.2;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x8fa8c7, 0.78);
    rimLight.position.set(-2.6, 2.8, -2.5);
    scene.add(rimLight);

    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const stoneTextures = createLimestoneTextures(maxAniso);

    // Gallery stone floor + subtle metrology reference grid + radial contact shadow
    const floorGeo = new THREE.PlaneGeometry(24, 24);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x161412,
      roughness: 0.93,
      metalness: 0.03,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = 0;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(10, 20, 0x332e28, 0x1f1d1a);
    grid.position.y = 0.004;
    const gridMats = Array.isArray(grid.material) ? grid.material : [grid.material];
    gridMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.45;
    });
    scene.add(grid);

    const shadowTex = createContactShadowTexture();
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(3.3, 2.3),
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        depthWrite: false,
        opacity: 0.7,
      }),
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.set(0, 0.012, 0.05);
    scene.add(shadowPlane);

    // Composite Monument Group rooted at bottom-center (y = 0)
    const monumentGroup = new THREE.Group();
    scene.add(monumentGroup);

    // Two-tiered weathered limestone pedestal (grounded flush at y = 0)
    const plinthLowerMat = new THREE.MeshStandardMaterial({
      map: stoneTextures.albedo,
      bumpMap: stoneTextures.bump,
      bumpScale: 0.014,
      roughnessMap: stoneTextures.roughness,
      roughness: 0.92,
      metalness: 0.03,
      color: 0x7c7872,
    });
    const plinthLower = new THREE.Mesh(new THREE.BoxGeometry(2.16, 0.16, 0.74), plinthLowerMat);
    plinthLower.position.set(0, 0.08, 0);
    plinthLower.castShadow = true;
    plinthLower.receiveShadow = true;
    monumentGroup.add(plinthLower);

    const plinthUpperMat = new THREE.MeshStandardMaterial({
      map: stoneTextures.albedo,
      bumpMap: stoneTextures.bump,
      bumpScale: 0.012,
      roughnessMap: stoneTextures.roughness,
      roughness: 0.88,
      metalness: 0.04,
      color: 0x8f8a82,
    });
    const plinthUpper = new THREE.Mesh(new THREE.BoxGeometry(1.86, 0.14, 0.54), plinthUpperMat);
    plinthUpper.position.set(0, 0.23, 0);
    plinthUpper.castShadow = true;
    plinthUpper.receiveShadow = true;
    monumentGroup.add(plinthUpper);

    // Brushed bronze-anodized metrology calibration scale rail
    const scaleTex = createScaleBarTexture(maxAniso);
    const scalePost = new THREE.Mesh(
      new THREE.BoxGeometry(0.11, 2.02, 0.04),
      new THREE.MeshStandardMaterial({
        map: scaleTex,
        roughness: 0.36,
        metalness: 0.76,
      }),
    );
    scalePost.position.set(-1.14, 1.32, 0.1);
    scalePost.castShadow = true;
    monumentGroup.add(scalePost);

    const scaleFoot = new THREE.Mesh(
      new THREE.CylinderGeometry(0.09, 0.11, 0.06, 20),
      new THREE.MeshStandardMaterial({ color: 0x2c2824, roughness: 0.3, metalness: 0.84 }),
    );
    scaleFoot.position.set(-1.14, 0.03, 0.1);
    monumentGroup.add(scaleFoot);

    const overlayGroup = new THREE.Group();
    overlayGroup.position.set(0, 1.32, 0);
    monumentGroup.add(overlayGroup);

    const frustumGroup = new THREE.Group();
    frustumGroup.position.set(0, 1.32, 0);
    monumentGroup.add(frustumGroup);

    const carvedCanvas = document.createElement('canvas');
    carvedCanvas.width = 448;
    carvedCanvas.height = 560;

    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let disposed = false;
    let lastTime = performance.now();

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) return;
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 70);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    function requestRender() {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame(() => {
        if (disposed) return;
        renderDirty = false;
        const now = performance.now();
        const dt = Math.min(0.08, Math.max(0.001, (now - lastTime) / 1000));
        lastTime = now;

        const st = sceneStateRef.current;
        let stillMoving = false;
        if (st && st.transitionActive) {
          const lambda = isSoftwareGl ? 18 : 7.5;
          camera.position.x = THREE.MathUtils.damp(camera.position.x, st.targetCamPos.x, lambda, dt);
          camera.position.y = THREE.MathUtils.damp(camera.position.y, st.targetCamPos.y, lambda, dt);
          camera.position.z = THREE.MathUtils.damp(camera.position.z, st.targetCamPos.z, lambda, dt);
          controls.target.x = THREE.MathUtils.damp(controls.target.x, st.targetLookAt.x, lambda, dt);
          controls.target.y = THREE.MathUtils.damp(controls.target.y, st.targetLookAt.y, lambda, dt);
          controls.target.z = THREE.MathUtils.damp(controls.target.z, st.targetLookAt.z, lambda, dt);
          if (
            camera.position.distanceTo(st.targetCamPos) < 0.015 &&
            controls.target.distanceTo(st.targetLookAt) < 0.015
          ) {
            camera.position.copy(st.targetCamPos);
            controls.target.copy(st.targetLookAt);
            st.transitionActive = false;
          } else {
            stillMoving = true;
          }
        }

        const dampingMoved = controls.update();
        renderer.render(scene, camera);

        const done = () => {
          renderBusy = false;
          if (stillMoving || (dampingMoved && !isSoftwareGl) || renderDirty) {
            requestRender();
          }
        };
        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    }

    controls.addEventListener('start', () => {
      if (sceneStateRef.current) sceneStateRef.current.transitionActive = false;
    });
    controls.addEventListener('change', requestRender);

    let downX = 0;
    let downY = 0;
    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };
    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      const st = sceneStateRef.current;
      if (!st || !st.carvedFaceMesh) return;
      const rect = renderer.domElement.getBoundingClientRect();
      _pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      _pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      _raycaster.setFromCamera(_pointerNdc, camera);
      const hits = _raycaster.intersectObject(st.carvedFaceMesh, false);
      if (hits.length > 0 && hits[0].uv) {
        const u1000 = Math.round(hits[0].uv.x * 1000);
        const v1000 = Math.round((1 - hits[0].uv.y) * 1000);
        onSelectRef.current?.(u1000, v1000);
      }
    };
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
      requestRender();
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const resizeObserver = new ResizeObserver(() => {
      if (!container || disposed) return;
      const w = container.clientWidth || 800;
      const h = Math.max(1, container.clientHeight || 600);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      requestRender();
    });
    resizeObserver.observe(container);

    sceneStateRef.current = {
      renderer,
      scene,
      camera,
      controls,
      keyLight,
      monumentGroup,
      stoneTextures,
      carvedFaceMesh: null,
      carvedFaceTex: null,
      carvedCanvas,
      backingMesh: null,
      cavityInnerMesh: null,
      crownMesh: null,
      overlayGroup,
      frustumGroup,
      requestRender,
      transitionActive: false,
      targetCamPos: camera.position.clone(),
      targetLookAt: controls.target.clone(),
      isSoftwareGl,
    };

    requestRender();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      controls.dispose();
      envRT.dispose();
      shadowTex.dispose();
      scaleTex.dispose();
      stoneTextures.albedo.dispose();
      stoneTextures.bump.dispose();
      stoneTextures.roughness.dispose();
      plinthLowerMat.dispose();
      plinthUpperMat.dispose();
      floorGeo.dispose();
      floorMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneStateRef.current = null;
    };
  }, []);

  // 2. Rebuild stele monument geometry per scenario (strictly subtractive, zero floating objects)
  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st) return;

    const removeMesh = (m: THREE.Mesh | null) => {
      if (!m) return;
      st.monumentGroup.remove(m);
      m.geometry.dispose();
      if (Array.isArray(m.material)) m.material.forEach((mm) => mm.dispose());
      else m.material.dispose();
    };
    removeMesh(st.carvedFaceMesh);
    removeMesh(st.backingMesh);
    removeMesh(st.cavityInnerMesh);
    removeMesh(st.crownMesh);
    st.carvedFaceTex?.dispose();

    // Carved & eroded front face with physical void holes omitted
    const faceGeo = buildCarvedFaceGeometry(field);
    renderSensorCanvas(st.carvedCanvas, field, {
      mode: renderMode,
      yawDeg: 0,
      pitchDeg: 0,
      azimuthDeg,
      elevationDeg,
    });
    const faceTex = new THREE.CanvasTexture(st.carvedCanvas);
    faceTex.colorSpace = THREE.SRGBColorSpace;
    faceTex.anisotropy = st.renderer.capabilities.getMaxAnisotropy();

    const isStoneShadedMode = renderMode === 'neutral' || renderMode === 'raking_light';
    const faceMat = new THREE.MeshStandardMaterial({
      map: faceTex,
      bumpMap: isStoneShadedMode ? st.stoneTextures.bump : null,
      bumpScale: isStoneShadedMode ? 0.008 : 0,
      roughnessMap: isStoneShadedMode ? st.stoneTextures.roughness : null,
      roughness: 0.9,
      metalness: 0.02,
      side: field.scenario.openSingleSurface ? THREE.DoubleSide : THREE.FrontSide,
    });
    const faceMesh = new THREE.Mesh(faceGeo, faceMat);
    faceMesh.position.set(0, 1.32, 0);
    faceMesh.castShadow = true;
    faceMesh.receiveShadow = true;
    st.monumentGroup.add(faceMesh);
    st.carvedFaceMesh = faceMesh;
    st.carvedFaceTex = faceTex;

    // Solid weathered limestone body & sculpted pediment crown (omitted on open-mesh single-surface scan)
    if (!field.scenario.openSingleSurface) {
      const backGeo = buildStoneSlabBackingGeometry(field);
      const backMat = new THREE.MeshStandardMaterial({
        map: st.stoneTextures.albedo,
        bumpMap: st.stoneTextures.bump,
        bumpScale: 0.016,
        roughnessMap: st.stoneTextures.roughness,
        roughness: 0.93,
        metalness: 0.03,
        color: 0x908a80,
      });
      const backing = new THREE.Mesh(backGeo, backMat);
      backing.position.set(0, 1.32, 0);
      backing.castShadow = true;
      backing.receiveShadow = true;
      st.monumentGroup.add(backing);
      st.backingMesh = backing;

      // Dark fractured interior floor inside the bottom-right chipped cavity on non-severe steles
      if (!field.scenario.severeCompound && !field.scenario.halfAbradedLoop) {
        const cavityGeo = new THREE.CircleGeometry(0.18, 24);
        const cavityMat = new THREE.MeshStandardMaterial({
          color: renderMode === 'validity' ? 0xe62c96 : 0x1c1917,
          roughness: 0.96,
          metalness: 0.0,
        });
        const cavity = new THREE.Mesh(cavityGeo, cavityMat);
        cavity.position.set((0.835 - 0.5) * field.physW, 1.32 + (0.5 - 0.825) * field.physH, 0.072);
        st.monumentGroup.add(cavity);
        st.cavityInnerMesh = cavity;
      } else {
        st.cavityInnerMesh = null;
      }

      // Sculpted arched pediment crown (碑首) with weathered left chip on severeCompound
      const crownShape = new THREE.Shape();
      const hw = field.physW * 0.52;
      if (field.scenario.severeCompound) {
        // Partially fractured crown matching the broken upper-left stele corner
        crownShape.moveTo(-hw + 0.42, 0);
        crownShape.lineTo(hw, 0);
        crownShape.lineTo(hw, 0.14);
        crownShape.absarc(0, 0.14, hw, 0, Math.PI * 0.72, false);
        crownShape.lineTo(-hw + 0.36, 0.32);
        crownShape.lineTo(-hw + 0.44, 0.14);
        crownShape.closePath();
      } else {
        crownShape.moveTo(-hw, 0);
        crownShape.lineTo(hw, 0);
        crownShape.lineTo(hw, 0.14);
        crownShape.absarc(0, 0.14, hw, 0, Math.PI, false);
        crownShape.closePath();
      }

      const crownGeo = new THREE.ExtrudeGeometry(crownShape, {
        depth: 0.25,
        bevelEnabled: true,
        bevelThickness: 0.024,
        bevelSize: 0.02,
        bevelSegments: 2,
      });
      crownGeo.translate(0, 0, -0.15);
      crownGeo.scale(1, 0.48, 1);
      const crownMat = new THREE.MeshStandardMaterial({
        map: st.stoneTextures.albedo,
        bumpMap: st.stoneTextures.bump,
        bumpScale: 0.015,
        roughnessMap: st.stoneTextures.roughness,
        roughness: 0.9,
        metalness: 0.03,
        color: 0x8a847b,
      });
      const crown = new THREE.Mesh(crownGeo, crownMat);
      crown.position.set(0, 2.31, 0.0);
      crown.castShadow = true;
      crown.receiveShadow = true;
      st.monumentGroup.add(crown);
      st.crownMesh = crown;
    } else {
      st.backingMesh = null;
      st.cavityInnerMesh = null;
      st.crownMesh = null;
    }

    st.requestRender();
  }, [field]);

  // 3. Update surface mode texture, raking light position, and cavity validity indicator
  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st || !st.carvedFaceTex || !st.carvedFaceMesh) return;

    renderSensorCanvas(st.carvedCanvas, field, {
      mode: renderMode,
      yawDeg: 0,
      pitchDeg: 0,
      azimuthDeg,
      elevationDeg,
    });
    st.carvedFaceTex.needsUpdate = true;

    const faceMat = st.carvedFaceMesh.material as THREE.MeshStandardMaterial;
    const isStoneShadedMode = renderMode === 'neutral' || renderMode === 'raking_light';
    faceMat.bumpMap = isStoneShadedMode ? st.stoneTextures.bump : null;
    faceMat.bumpScale = isStoneShadedMode ? 0.008 : 0;
    faceMat.roughnessMap = isStoneShadedMode ? st.stoneTextures.roughness : null;
    faceMat.needsUpdate = true;

    const azRad = (azimuthDeg * Math.PI) / 180;
    const elRad = (elevationDeg * Math.PI) / 180;
    const dist = 4.2;
    st.keyLight.position.set(
      Math.cos(azRad) * Math.cos(elRad) * dist,
      1.32 + Math.sin(azRad) * Math.cos(elRad) * dist * 0.65 + 0.8,
      Math.max(0.6, Math.sin(elRad) * dist),
    );

    if (st.cavityInnerMesh) {
      const mat = st.cavityInnerMesh.material as THREE.MeshStandardMaterial;
      mat.color.setHex(renderMode === 'validity' ? 0xe62c96 : 0x1c1917);
      mat.emissive.setHex(renderMode === 'validity' ? 0x6a1045 : 0x000000);
      mat.needsUpdate = true;
    }

    st.requestRender();
  }, [field, renderMode, azimuthDeg, elevationDeg]);

  // 4. Update 3D Overlays (Selected glyph, damage contour, 1D profile laser, active camera frustum)
  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st) return;

    const clearGroup = (group: THREE.Group) => {
      while (group.children.length) {
        const child = group.children[0];
        group.remove(child);
        if (child instanceof THREE.Line || child instanceof THREE.Mesh) {
          child.geometry.dispose();
          if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
          else child.material.dispose();
        }
      }
    };

    clearGroup(st.overlayGroup);
    clearGroup(st.frustumGroup);

    const toWorld = (u1000: number, v1000: number, zOff = 0.032) => {
      const u = u1000 / 1000;
      const v = v1000 / 1000;
      const x = (u - 0.5) * field.physW;
      const y = (0.5 - v) * field.physH;
      const fx = Math.min(field.width - 1, Math.max(0, Math.floor(u * (field.width - 1))));
      const fy = Math.min(field.height - 1, Math.max(0, Math.floor(v * (field.height - 1))));
      const bz = field.baseZ[fy * field.width + fx];
      return new THREE.Vector3(x, y, 0.12 + bz + zOff);
    };

    if (selectedGlyph) {
      const [x0, y0, x1, y1] = selectedGlyph.bbox1000;
      const pts = [
        toWorld(x0, y0, 0.042),
        toWorld(x1, y0, 0.042),
        toWorld(x1, y1, 0.042),
        toWorld(x0, y1, 0.042),
        toWorld(x0, y0, 0.042),
      ];
      st.overlayGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({ color: 0xd99b43 }),
        ),
      );
    }

    if (selectedDamage) {
      const col =
        selectedDamage.kind === 'missing_surface'
          ? 0xe62c96
          : selectedDamage.kind === 'suspected_crack'
            ? 0x3fb97f
            : 0x5aa7e8;
      const pts = [
        ...selectedDamage.polygon1000.map(([u, v]) => toWorld(u, v, 0.042)),
        toWorld(selectedDamage.polygon1000[0][0], selectedDamage.polygon1000[0][1], 0.042),
      ];
      st.overlayGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({ color: col }),
        ),
      );
    }

    if (profileLine) {
      const [p0, p1] = profileLine;
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= 24; i++) {
        const t = i / 24;
        pts.push(toWorld(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, 0.04));
      }
      st.overlayGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({ color: 0x60a5fa }),
        ),
      );
    }

    if (showFrustum) {
      const rect = focusRect ?? selectedGlyph?.bbox1000 ?? [505, 310, 695, 690];
      const corners = [
        toWorld(rect[0], rect[1], 0.01),
        toWorld(rect[2], rect[1], 0.01),
        toWorld(rect[2], rect[3], 0.01),
        toWorld(rect[0], rect[3], 0.01),
      ];

      const yawRad = (sensorYawDeg * Math.PI) / 180;
      const pitchRad = (sensorPitchDeg * Math.PI) / 180;
      const rayDist = 1.25;
      const dir = new THREE.Vector3(
        Math.sin(yawRad) * Math.cos(pitchRad),
        Math.sin(pitchRad),
        Math.cos(yawRad) * Math.cos(pitchRad),
      ).normalize();

      const sensorCorners = corners.map((c) => c.clone().addScaledVector(dir, rayDist));
      const frustumColor = sensorYawDeg !== 0 || sensorPitchDeg !== 0 ? 0x3fb97f : 0xd99b43;

      st.frustumGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([...sensorCorners, sensorCorners[0]]),
          new THREE.LineBasicMaterial({ color: frustumColor }),
        ),
      );

      corners.forEach((c, idx) => {
        st.frustumGroup.add(
          new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([sensorCorners[idx], c]),
            new THREE.LineBasicMaterial({
              color: frustumColor,
              transparent: true,
              opacity: 0.55,
            }),
          ),
        );
      });

      const center = sensorCorners
        .reduce((acc, v) => acc.add(v), new THREE.Vector3())
        .multiplyScalar(0.25);
      const camNode = new THREE.Mesh(
        new THREE.BoxGeometry(0.08, 0.055, 0.04),
        new THREE.MeshStandardMaterial({
          color: frustumColor,
          roughness: 0.35,
          metalness: 0.6,
        }),
      );
      camNode.position.copy(center);
      camNode.lookAt(
        corners.reduce((acc, v) => acc.add(v), new THREE.Vector3()).multiplyScalar(0.25),
      );
      st.frustumGroup.add(camNode);
    }

    st.requestRender();
  }, [field, selectedGlyph, selectedDamage, profileLine, showFrustum, focusRect, sensorYawDeg, sensorPitchDeg]);

  // 5. Smoothly damp camera transitions
  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st || !cameraPreset) return;

    const yaw = (cameraPreset.yawDeg * Math.PI) / 180;
    const pitch = (cameraPreset.pitchDeg * Math.PI) / 180;
    const r = cameraPreset.distance;
    const tx = cameraPreset.targetX ?? 0;
    const ty = cameraPreset.targetY;
    const tz = 0.14;

    _desiredTarget.set(tx, ty, tz);
    _desiredCamPos.set(
      tx + Math.sin(yaw) * Math.cos(pitch) * r,
      ty + Math.sin(pitch) * r,
      tz + Math.cos(yaw) * Math.cos(pitch) * r,
    );

    st.targetCamPos.copy(_desiredCamPos);
    st.targetLookAt.copy(_desiredTarget);
    st.transitionActive = true;
    st.requestRender();
  }, [cameraPreset]);

  return (
    <div className="relative h-full w-full overflow-hidden bg-[#11100f]">
      <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
      {contextLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#11100f]/95 p-6 text-center">
          <div className="max-w-sm border border-[#ece7de]/12 bg-[#1a1816] p-5">
            <p className="text-sm font-medium text-[#ece7de]">三维视图上下文已暂停</p>
            <p className="mt-1.5 text-xs text-[#a19a8f]">
              请刷新页面，或在右侧原网格正射采样视图中继续查看。
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
