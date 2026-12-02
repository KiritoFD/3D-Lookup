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
  showCoverFragment: boolean;
  coverGhostMode: boolean;
  cameraPreset: CameraPresetTarget | null;
  onSelectSurfacePoint?: (u1000: number, v1000: number) => void;
}

// Pre-allocated math helpers outside render loop (zero GC)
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

/**
 * Build a displaced BufferGeometry for the carved stele front face, omitting triangles
 * inside missing-surface voids so the cavity is real 3D geometry.
 */
function buildCarvedFaceGeometry(field: SteleField): THREE.BufferGeometry {
  const segX = 112;
  const segY = 140;
  const cols = segX + 1;
  const rows = segY + 1;
  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const validVert = new Uint8Array(cols * rows);

  const { width, height, physW, physH, surfaceZ, baseZ } = field;

  for (let j = 0; j < rows; j++) {
    const v01 = j / segY; // 0 top .. 1 bottom
    const fy = Math.min(height - 1, Math.floor(v01 * (height - 1)));
    const wy = (0.5 - v01) * physH;
    for (let i = 0; i < cols; i++) {
      const u01 = i / segX; // 0 left .. 1 right
      const fx = Math.min(width - 1, Math.floor(u01 * (width - 1)));
      const wx = (u01 - 0.5) * physW;
      const idx = j * cols + i;
      const sIdx = fy * width + fx;
      const z = surfaceZ[sIdx];
      const ok = Number.isFinite(z);
      validVert[idx] = ok ? 1 : 0;

      // Exaggerate carving relief subtly (2.4x) for unmistakable 3D readability at museum viewing distance
      const bz = baseZ[sIdx];
      const zExag = ok ? bz + (z - bz) * 2.3 : bz - 0.06;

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
 * Build a beveled irregular fractured limestone shard for the hovering cover fragment.
 */
function buildCoverShardMesh(field: SteleField): THREE.Mesh {
  const shape = new THREE.Shape();
  const cx = ((496 + 696) * 0.5 / 1000 - 0.5) * field.physW;
  const cy = (0.5 - (304 + 696) * 0.5 / 1000) * field.physH;
  const rx = ((696 - 496) * 0.5 / 1000) * field.physW;
  const ry = ((696 - 304) * 0.5 / 1000) * field.physH;

  const steps = 36;
  for (let i = 0; i <= steps; i++) {
    const ang = (i / steps) * Math.PI * 2;
    const wob = 0.94 + 0.08 * Math.sin(ang * 3 + 0.4) + 0.04 * Math.cos(ang * 5);
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const sx = Math.sign(ca) * Math.pow(Math.abs(ca), 0.72) * rx * wob;
    const sy = Math.sign(sa) * Math.pow(Math.abs(sa), 0.72) * ry * wob;
    if (i === 0) shape.moveTo(cx + sx, cy + sy);
    else shape.lineTo(cx + sx, cy + sy);
  }

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.042,
    bevelEnabled: true,
    bevelThickness: 0.014,
    bevelSize: 0.012,
    bevelSegments: 2,
  });
  geo.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    color: 0x9b8c78,
    roughness: 0.76,
    metalness: 0.06,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.z = 0.345;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Create a procedural radial contact shadow texture so the monument sits grounded on the studio floor.
 */
function createContactShadowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(128, 128, 18, 128, 128, 122);
  grad.addColorStop(0, 'rgba(0,0,0,0.68)');
  grad.addColorStop(0.55, 'rgba(0,0,0,0.32)');
  grad.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 256);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Create a procedural brushed calibration scale texture with crisp mm tick marks.
 */
function createScaleBarTexture(maxAniso: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#242932';
  ctx.fillRect(0, 0, 128, 512);

  for (let i = 0; i <= 40; i++) {
    const y = 24 + (i / 40) * 464;
    const major = i % 5 === 0;
    ctx.fillStyle = major ? '#d99b43' : '#7b8796';
    ctx.fillRect(14, y, major ? 44 : 24, major ? 2.5 : 1.5);
    if (major) {
      ctx.fillStyle = '#cbd5e1';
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
  showCoverFragment,
  coverGhostMode,
  cameraPreset,
  onSelectSurfacePoint,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);

  // Refs holding live Three.js objects so React prop changes never destroy the WebGL context
  const sceneStateRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    keyLight: THREE.DirectionalLight;
    monumentGroup: THREE.Group;
    carvedFaceMesh: THREE.Mesh | null;
    carvedFaceTex: THREE.CanvasTexture | null;
    carvedCanvas: HTMLCanvasElement;
    coverMesh: THREE.Mesh | null;
    backingMesh: THREE.Mesh | null;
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

  // 1. Mount WebGL scene once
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
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0e1115);
    scene.fog = new THREE.FogExp2(0x0e1115, 0.085);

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
    camera.position.set(1.15, 1.55, 3.65);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.minDistance = 1.35;
    controls.maxDistance = 8.0;
    controls.maxPolarAngle = Math.PI * 0.56;
    controls.target.set(0, 1.34, 0.12);
    controls.update();

    // 3-Point Museum Metrology Studio Lighting
    const hemi = new THREE.HemisphereLight(0xb9cce6, 0x22201d, 0.65);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffebd0, 1.85);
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

    const rimLight = new THREE.DirectionalLight(0x88b0dc, 0.85);
    rimLight.position.set(-2.6, 2.8, -2.5);
    scene.add(rimLight);

    // Studio floor + subtle calibrated measurement grid + contact shadow
    const floorGeo = new THREE.PlaneGeometry(24, 24);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x13171d,
      roughness: 0.92,
      metalness: 0.04,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = 0;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(10, 20, 0x2a323e, 0x1b212a);
    grid.position.y = 0.004;
    const gridMats = Array.isArray(grid.material) ? grid.material : [grid.material];
    gridMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.55;
    });
    scene.add(grid);

    const shadowTex = createContactShadowTexture();
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(3.2, 2.2),
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        depthWrite: false,
        opacity: 0.65,
      }),
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.set(0, 0.012, 0.05);
    scene.add(shadowPlane);

    // Monument assembly rooted at bottom-center (y = 0)
    const monumentGroup = new THREE.Group();
    scene.add(monumentGroup);

    // Part 4: Two-tiered beveled stone pedestal (grounded flush at y = 0)
    const plinthLower = new THREE.Mesh(
      new THREE.BoxGeometry(2.14, 0.16, 0.72),
      new THREE.MeshStandardMaterial({ color: 0x3b3e44, roughness: 0.86, metalness: 0.05 }),
    );
    plinthLower.position.set(0, 0.08, 0);
    plinthLower.castShadow = true;
    plinthLower.receiveShadow = true;
    monumentGroup.add(plinthLower);

    const plinthUpper = new THREE.Mesh(
      new THREE.BoxGeometry(1.84, 0.14, 0.52),
      new THREE.MeshStandardMaterial({ color: 0x484b50, roughness: 0.82, metalness: 0.06 }),
    );
    plinthUpper.position.set(0, 0.23, 0);
    plinthUpper.castShadow = true;
    plinthUpper.receiveShadow = true;
    monumentGroup.add(plinthUpper);

    // Part 6: Brushed anodized metrology calibration rail alongside plinth
    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const scaleTex = createScaleBarTexture(maxAniso);
    const scalePost = new THREE.Mesh(
      new THREE.BoxGeometry(0.11, 2.02, 0.04),
      new THREE.MeshStandardMaterial({
        map: scaleTex,
        roughness: 0.34,
        metalness: 0.82,
      }),
    );
    scalePost.position.set(-1.12, 1.32, 0.1);
    scalePost.castShadow = true;
    monumentGroup.add(scalePost);

    const scaleFoot = new THREE.Mesh(
      new THREE.CylinderGeometry(0.09, 0.11, 0.06, 20),
      new THREE.MeshStandardMaterial({ color: 0x2b313a, roughness: 0.28, metalness: 0.88 }),
    );
    scaleFoot.position.set(-1.12, 0.03, 0.1);
    monumentGroup.add(scaleFoot);

    // Dynamic groups for overlays & active camera frustum
    const overlayGroup = new THREE.Group();
    overlayGroup.position.set(0, 1.32, 0);
    monumentGroup.add(overlayGroup);

    const frustumGroup = new THREE.Group();
    frustumGroup.position.set(0, 1.32, 0);
    monumentGroup.add(frustumGroup);

    const carvedCanvas = document.createElement('canvas');
    carvedCanvas.width = 384;
    carvedCanvas.height = 480;

    // On-demand render scheduler with Software WebGL afterDraw pacing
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
      if (sceneStateRef.current) {
        sceneStateRef.current.transitionActive = false;
      }
    });
    controls.addEventListener('change', requestRender);

    // Click picking onto the stele carved surface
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
      carvedFaceMesh: null,
      carvedFaceTex: null,
      carvedCanvas,
      coverMesh: null,
      backingMesh: null,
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
      floorGeo.dispose();
      floorMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneStateRef.current = null;
    };
  }, []);

  // 2. Rebuild procedural monument geometry whenever scenario/field changes
  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st) return;

    // Dispose prior scenario meshes cleanly
    const removeMesh = (m: THREE.Mesh | null) => {
      if (!m) return;
      st.monumentGroup.remove(m);
      m.geometry.dispose();
      if (Array.isArray(m.material)) m.material.forEach((mm) => mm.dispose());
      else m.material.dispose();
    };
    removeMesh(st.carvedFaceMesh);
    removeMesh(st.coverMesh);
    removeMesh(st.backingMesh);
    removeMesh(st.crownMesh);
    st.carvedFaceTex?.dispose();

    // Part 1: Carved front face mesh
    const faceGeo = buildCarvedFaceGeometry(field);
    renderSensorCanvas(st.carvedCanvas, field, {
      mode: renderMode,
      yawDeg: 0,
      pitchDeg: 0,
      azimuthDeg,
      elevationDeg,
      maskCoverToGrey: false,
    });
    const faceTex = new THREE.CanvasTexture(st.carvedCanvas);
    faceTex.colorSpace = THREE.SRGBColorSpace;
    faceTex.anisotropy = st.renderer.capabilities.getMaxAnisotropy();

    const faceMat = new THREE.MeshStandardMaterial({
      map: faceTex,
      roughness: 0.88,
      metalness: 0.03,
      side: field.scenario.openSingleSurface ? THREE.DoubleSide : THREE.FrontSide,
    });
    const faceMesh = new THREE.Mesh(faceGeo, faceMat);
    faceMesh.position.set(0, 1.32, 0);
    faceMesh.castShadow = true;
    faceMesh.receiveShadow = true;
    st.monumentGroup.add(faceMesh);
    st.carvedFaceMesh = faceMesh;
    st.carvedFaceTex = faceTex;

    // Part 2 & 3: Solid stone backing & sculpted stele crown (omitted for open-surface Yuanmi shell!)
    if (!field.scenario.openSingleSurface) {
      const backGeo = new THREE.BoxGeometry(field.physW, field.physH, 0.24);
      const backMat = new THREE.MeshStandardMaterial({
        color: 0x52555b,
        roughness: 0.91,
        metalness: 0.04,
      });
      const backing = new THREE.Mesh(backGeo, backMat);
      backing.position.set(0, 1.32, -0.01);
      backing.castShadow = true;
      backing.receiveShadow = true;
      st.monumentGroup.add(backing);
      st.backingMesh = backing;

      // Sculpted arched pediment crown (碑首)
      const crownShape = new THREE.Shape();
      const hw = field.physW * 0.52;
      crownShape.moveTo(-hw, 0);
      crownShape.lineTo(hw, 0);
      crownShape.lineTo(hw, 0.14);
      crownShape.absarc(0, 0.14, hw, 0, Math.PI, false);
      crownShape.closePath();

      const crownGeo = new THREE.ExtrudeGeometry(crownShape, {
        depth: 0.28,
        bevelEnabled: true,
        bevelThickness: 0.025,
        bevelSize: 0.02,
        bevelSegments: 2,
      });
      crownGeo.translate(0, 0, -0.14);
      crownGeo.scale(1, 0.48, 1);
      const crownMat = new THREE.MeshStandardMaterial({
        color: 0x45484e,
        roughness: 0.86,
        metalness: 0.05,
      });
      const crown = new THREE.Mesh(crownGeo, crownMat);
      crown.position.set(0, 2.31, 0.0);
      crown.castShadow = true;
      crown.receiveShadow = true;
      st.monumentGroup.add(crown);
      st.crownMesh = crown;
    } else {
      st.backingMesh = null;
      st.crownMesh = null;
    }

    // Part 5: Hovering foreground cover fragment
    if (field.scenario.hasCoverFragment) {
      const cover = buildCoverShardMesh(field);
      cover.position.y = 1.32;
      st.monumentGroup.add(cover);
      st.coverMesh = cover;
    } else {
      st.coverMesh = null;
    }

    st.requestRender();
  }, [field]);

  // 3. Update procedural surface sensor texture & raking light direction without rebuilding geometry
  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st || !st.carvedFaceTex) return;

    renderSensorCanvas(st.carvedCanvas, field, {
      mode: renderMode,
      yawDeg: 0,
      pitchDeg: 0,
      azimuthDeg,
      elevationDeg,
      maskCoverToGrey: false,
    });
    st.carvedFaceTex.needsUpdate = true;

    // Move real 3D directional key light to match azimuth/elevation
    const azRad = (azimuthDeg * Math.PI) / 180;
    const elRad = (elevationDeg * Math.PI) / 180;
    const dist = 4.2;
    st.keyLight.position.set(
      Math.cos(azRad) * Math.cos(elRad) * dist,
      1.32 + Math.sin(azRad) * Math.cos(elRad) * dist * 0.65 + 0.8,
      Math.max(0.6, Math.sin(elRad) * dist),
    );

    if (st.coverMesh) {
      st.coverMesh.visible = showCoverFragment;
      const mat = st.coverMesh.material as THREE.MeshStandardMaterial;
      if (renderMode === 'height_layered') {
        mat.color.setHex(0xe89b33);
      } else {
        mat.color.setHex(0x9b8c78);
      }
      mat.transparent = coverGhostMode;
      mat.opacity = coverGhostMode ? 0.34 : 1.0;
      mat.depthWrite = !coverGhostMode;
      mat.needsUpdate = true;
    }

    st.requestRender();
  }, [field, renderMode, azimuthDeg, elevationDeg, showCoverFragment, coverGhostMode]);

  // 4. Update 3D Overlays (Selected glyph, selected damage, 1D profile laser, active camera frustum)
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

    const addBoxOutline = (
      rect: [number, number, number, number],
      color: number,
      zOff = 0.036,
    ) => {
      const [x0, y0, x1, y1] = rect;
      const pts = [
        toWorld(x0, y0, zOff),
        toWorld(x1, y0, zOff),
        toWorld(x1, y1, zOff),
        toWorld(x0, y1, zOff),
        toWorld(x0, y0, zOff),
      ];
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color }));
      st.overlayGroup.add(line);
    };

    if (selectedGlyph) {
      addBoxOutline(selectedGlyph.bbox1000, 0xd99b43, 0.045);
    }

    if (selectedDamage) {
      const col =
        selectedDamage.kind === 'missing_surface'
          ? 0xe62c96
          : selectedDamage.kind === 'suspected_crack'
            ? 0x3fb97f
            : 0x5aa7e8;
      const pts = [
        ...selectedDamage.polygon1000.map(([u, v]) => toWorld(u, v, 0.044)),
        toWorld(selectedDamage.polygon1000[0][0], selectedDamage.polygon1000[0][1], 0.044),
      ];
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      st.overlayGroup.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ color: col })));
    }

    // 1D cross-section profile trace line across stele surface
    if (profileLine) {
      const [p0, p1] = profileLine;
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= 24; i++) {
        const t = i / 24;
        pts.push(toWorld(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, 0.042));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      st.overlayGroup.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ color: 0x60a5fa })));
    }

    // Dynamic 3D Active Camera Frustum & Ray Probe Rig
    if (showFrustum) {
      const rect = focusRect ?? selectedGlyph?.bbox1000 ?? [496, 304, 696, 696];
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

      // Sensor plane rectangle
      const planePts = [...sensorCorners, sensorCorners[0]];
      st.frustumGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(planePts),
          new THREE.LineBasicMaterial({ color: frustumColor }),
        ),
      );

      // 4 projection rays from sensor plane to stele ROI
      corners.forEach((c, idx) => {
        const rayGeo = new THREE.BufferGeometry().setFromPoints([sensorCorners[idx], c]);
        st.frustumGroup.add(
          new THREE.Line(
            rayGeo,
            new THREE.LineBasicMaterial({
              color: frustumColor,
              transparent: true,
              opacity: 0.58,
            }),
          ),
        );
      });

      // Small sensor body indicator at center of sensor plane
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

  // 5. Smoothly animate camera presets using exponential damping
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
    <div className="relative h-full w-full overflow-hidden bg-[#0e1115]">
      <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
      {contextLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#0e1115]/95 p-6 text-center">
          <div className="max-w-sm border border-white/10 bg-[#161b22] p-5">
            <p className="text-sm font-medium text-[#e6eaf0]">WebGL 渲染上下文已暂停</p>
            <p className="mt-1.5 text-xs text-[#94a3b8]">
              请刷新页面或切换右侧 2D 原网格重采样视图继续查验。
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
