import * as THREE from 'three';
import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { ColliderBox, ColliderCircle } from './types';
import { createSkyDome } from './textures';

export interface Waypoint {
  id: number;
  x: number;
  z: number;
  neighbors: number[];
  kind: 'park' | 'sidewalk' | 'plaza';
}

export interface Hydrant {
  x: number;
  z: number;
  used: boolean;
  ring?: THREE.Mesh;
}

export interface CityBlockRect {
  x: number;
  z: number;
  w: number;
  d: number;
  isPark: boolean;
}

export interface CitySpawn {
  x: number;
  z: number;
  yaw: number;
}

export interface CityMeta {
  scale: number;
  gridW: number;
  gridH: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  heightScale: number;
  distScale: number;
  maxStep: number;
  oceanY: number;
  wolfSpawn: CitySpawn;
  showcaseSpawns: CitySpawn[];
  policeSpawn: { x: number; z: number };
  hydrants: { x: number; z: number }[];
  waypoints: Waypoint[];
}

export interface CityAssets {
  gltf: GLTF;
  meta: CityMeta;
  navBuffer: ArrayBuffer;
  minimapImage: HTMLImageElement | null;
}

const FLAG_WALKABLE = 1 << 0;
const FLAG_BUSH = 1 << 1;

function createOceanTexture(): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#305692';
  ctx.fillRect(0, 0, size, size);

  // Subtle stylized low-poly-friendly wave streaks (seamless tiling)
  let seed = 1337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < 160; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const w = 14 + rand() * 34;
    const h = 2 + rand() * 3;
    ctx.fillStyle = i % 3 === 0 ? 'rgba(130, 188, 240, 0.14)' : 'rgba(26, 56, 108, 0.18)';
    for (const ox of [-size, 0, size]) {
      ctx.beginPath();
      ctx.roundRect(x + ox, y, w, h, 2);
      ctx.fill();
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(36, 36);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class City {
  public readonly group = new THREE.Group();
  public readonly boxes: ColliderBox[] = [];
  public readonly circles: ColliderCircle[] = [];
  public readonly waypoints: Waypoint[];
  public readonly hydrants: Hydrant[] = [];
  public readonly blocks: CityBlockRect[] = [];
  public readonly wolfSpawn: CitySpawn;
  public readonly showcaseSpawns: CitySpawn[];
  public readonly policeSpawn: THREE.Vector3;
  public readonly meta: CityMeta;
  public readonly minimapImage: HTMLImageElement | null;

  private readonly gridW: number;
  private readonly gridH: number;
  private readonly minX: number;
  private readonly maxX: number;
  private readonly minZ: number;
  private readonly maxZ: number;
  private readonly invSpanX: number;
  private readonly invSpanZ: number;
  private readonly invH: number;
  private readonly invD: number;
  private readonly maxStep: number;
  private readonly gndI16: Int16Array;
  private readonly topI16: Int16Array;
  private readonly flags: Uint8Array;
  private readonly distU8: Uint8Array;

  private readonly clouds: THREE.Object3D[] = [];
  private oceanTex: THREE.CanvasTexture | null = null;
  private harborWaterMat: THREE.MeshStandardMaterial | null = null;
  private time = 0;

  constructor(assets: CityAssets) {
    const { gltf, meta, navBuffer, minimapImage } = assets;
    this.meta = meta;
    this.minimapImage = minimapImage;
    this.gridW = meta.gridW;
    this.gridH = meta.gridH;
    this.minX = meta.minX;
    this.maxX = meta.maxX;
    this.minZ = meta.minZ;
    this.maxZ = meta.maxZ;
    this.invSpanX = 1 / (meta.maxX - meta.minX);
    this.invSpanZ = 1 / (meta.maxZ - meta.minZ);
    this.invH = 1 / meta.heightScale;
    this.invD = 1 / meta.distScale;
    this.maxStep = meta.maxStep;

    const n = this.gridW * this.gridH;
    let off = 0;
    this.gndI16 = new Int16Array(navBuffer, off, n);
    off += n * 2;
    this.topI16 = new Int16Array(navBuffer, off, n);
    off += n * 2;
    this.flags = new Uint8Array(navBuffer, off, n);
    off += n;
    this.distU8 = new Uint8Array(navBuffer, off, n);

    this.waypoints = meta.waypoints;
    this.wolfSpawn = meta.wolfSpawn;
    this.showcaseSpawns = meta.showcaseSpawns;
    this.policeSpawn = new THREE.Vector3(
      meta.policeSpawn.x,
      this.getGroundY(meta.policeSpawn.x, meta.policeSpawn.z),
      meta.policeSpawn.z
    );

    this.buildSkyAndOcean();
    this.mountCityModel(gltf);
    this.buildHydrants(meta.hydrants);
    this.buildClouds();
  }

  private buildSkyAndOcean(): void {
    const sky = createSkyDome();
    sky.scale.setScalar(1.8);
    this.group.add(sky);

    // Infinite sunlit ocean seamlessly surrounding the floating hex city harbor
    const oceanTex = createOceanTexture();
    this.oceanTex = oceanTex;
    const oceanMat = new THREE.MeshStandardMaterial({
      map: oceanTex,
      color: '#ffffff',
      roughness: 0.22,
      metalness: 0.14,
      envMapIntensity: 1.25,
    });
    const ocean = new THREE.Mesh(new THREE.CircleGeometry(640, 64), oceanMat);
    ocean.rotation.x = -Math.PI / 2;
    ocean.position.y = this.meta.oceanY;
    ocean.receiveShadow = true;
    this.group.add(ocean);
  }

  private mountCityModel(gltf: GLTF): void {
    const root = gltf.scene;
    root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      const mat = mesh.material as THREE.MeshStandardMaterial;
      if (mat && mat.name === 'Water') {
        mesh.castShadow = false;
        mesh.receiveShadow = true;
        mat.envMapIntensity = 1.45;
        mat.roughness = 0.14;
        mat.metalness = 0.12;
        this.harborWaterMat = mat;
      } else {
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        if (mat) {
          mat.envMapIntensity = mat.name === 'PolygonMiniCity_01' ? 0.92 : 0.68;
          mat.side = THREE.DoubleSide;
          if (mat.map) {
            mat.map.anisotropy = 1;
            mat.map.needsUpdate = true;
          }
        }
      }
    });
    this.group.add(root);
  }

  private buildHydrants(list: { x: number; z: number }[]): void {
    const bodyMat = new THREE.MeshStandardMaterial({ color: '#dc2626', roughness: 0.42, metalness: 0.2 });
    const capMat = new THREE.MeshStandardMaterial({ color: '#facc15', roughness: 0.35, metalness: 0.35 });
    const bodyGeo = new THREE.CylinderGeometry(0.16, 0.19, 0.68, 8);
    const domeGeo = new THREE.SphereGeometry(0.16, 8, 6, 0, Math.PI * 2, 0, Math.PI / 2);
    const nozzleGeo = new THREE.CylinderGeometry(0.06, 0.06, 0.42, 6);
    const ringGeo = new THREE.RingGeometry(0.36, 0.56, 20);
    ringGeo.rotateX(-Math.PI / 2);

    for (const item of list) {
      const gy = this.getGroundY(item.x, item.z);
      const g = new THREE.Group();
      g.position.set(item.x, gy, item.z);

      const body = new THREE.Mesh(bodyGeo, bodyMat);
      body.position.y = 0.34;
      body.castShadow = true;
      const dome = new THREE.Mesh(domeGeo, capMat);
      dome.position.y = 0.68;
      const nozzle = new THREE.Mesh(nozzleGeo, capMat);
      nozzle.rotation.z = Math.PI / 2;
      nozzle.position.y = 0.48;
      g.add(body, dome, nozzle);

      const ringMat = new THREE.MeshBasicMaterial({
        color: '#facc15',
        transparent: true,
        opacity: 0.55,
        depthWrite: false,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.position.y = 0.05;
      g.add(ring);

      this.group.add(g);
      this.hydrants.push({ x: item.x, z: item.z, used: false, ring });
    }
  }

  private buildClouds(): void {
    const mat = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.96, metalness: 0 });
    const puffs = [
      new THREE.DodecahedronGeometry(4.2, 0),
      new THREE.DodecahedronGeometry(5.6, 0),
      new THREE.DodecahedronGeometry(3.8, 0),
    ];
    let seed = 4242;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < 16; i++) {
      const c = new THREE.Group();
      const count = 3 + (i % 3);
      for (let j = 0; j < count; j++) {
        const m = new THREE.Mesh(puffs[j % puffs.length], mat);
        m.position.set((j - (count - 1) * 0.5) * 4.4, (rand() - 0.5) * 1.4, (rand() - 0.5) * 2.2);
        m.scale.set(1.25, 0.58, 1.0);
        c.add(m);
      }
      const sc = 0.85 + rand() * 1.15;
      c.scale.setScalar(sc);
      c.position.set((rand() - 0.5) * 320, 42 + rand() * 24, (rand() - 0.5) * 320);
      c.userData.speed = 0.7 + rand() * 1.1;
      this.group.add(c);
      this.clouds.push(c);
    }
  }

  private cellIdx(ix: number, iz: number): number {
    return iz * this.gridW + ix;
  }

  private toCellF(x: number, z: number): [number, number] {
    return [
      (x - this.minX) * this.invSpanX * this.gridW - 0.5,
      (z - this.minZ) * this.invSpanZ * this.gridH - 0.5,
    ];
  }

  private isWalkCell(ix: number, iz: number): boolean {
    if (ix < 0 || ix >= this.gridW || iz < 0 || iz >= this.gridH) return false;
    return (this.flags[iz * this.gridW + ix] & FLAG_WALKABLE) !== 0;
  }

  private sampleDist(x: number, z: number): number {
    const [fx, fz] = this.toCellF(x, z);
    const ix = Math.floor(fx);
    const iz = Math.floor(fz);
    if (ix < 0 || iz < 0 || ix >= this.gridW - 1 || iz >= this.gridH - 1) return 0;
    const tx = fx - ix;
    const tz = fz - iz;
    const i00 = iz * this.gridW + ix;
    const d00 = this.distU8[i00];
    const d10 = this.distU8[i00 + 1];
    const d01 = this.distU8[i00 + this.gridW];
    const d11 = this.distU8[i00 + this.gridW + 1];
    const a = d00 + (d10 - d00) * tx;
    const b = d01 + (d11 - d01) * tx;
    return (a + (b - a) * tz) * this.invD;
  }

  public getGroundY(x: number, z: number): number {
    const [fx, fz] = this.toCellF(x, z);
    const ix = Math.floor(fx);
    const iz = Math.floor(fz);
    if (ix < 0 || iz < 0 || ix >= this.gridW - 1 || iz >= this.gridH - 1) {
      return this.meta.oceanY;
    }
    const i00 = iz * this.gridW + ix;
    const h00 = this.gndI16[i00] * this.invH;
    const h10 = this.gndI16[i00 + 1] * this.invH;
    const h01 = this.gndI16[i00 + this.gridW] * this.invH;
    const h11 = this.gndI16[i00 + this.gridW + 1] * this.invH;
    const mn = Math.min(h00, h10, h01, h11);
    const mx = Math.max(h00, h10, h01, h11);
    // Keep crisp terrace steps snappy (wolf/NPC hop triggers cleanly) while smoothing flat curbs
    if (mx - mn > 0.75) {
      const rx = Math.max(0, Math.min(this.gridW - 1, Math.round(fx)));
      const rz = Math.max(0, Math.min(this.gridH - 1, Math.round(fz)));
      return this.gndI16[rz * this.gridW + rx] * this.invH;
    }
    const tx = fx - ix;
    const tz = fz - iz;
    const a = h00 + (h10 - h00) * tx;
    const b = h01 + (h11 - h01) * tx;
    return a + (b - a) * tz;
  }

  public getObstacleTopY(x: number, z: number): number {
    const [fx, fz] = this.toCellF(x, z);
    const ix = Math.max(0, Math.min(this.gridW - 1, Math.round(fx)));
    const iz = Math.max(0, Math.min(this.gridH - 1, Math.round(fz)));
    return this.topI16[iz * this.gridW + ix] * this.invH;
  }

  public isInBush(x: number, z: number): boolean {
    const [fx, fz] = this.toCellF(x, z);
    const ix = Math.round(fx);
    const iz = Math.round(fz);
    if (ix < 0 || ix >= this.gridW || iz < 0 || iz >= this.gridH) return false;
    return (this.flags[iz * this.gridW + ix] & FLAG_BUSH) !== 0;
  }

  public isValidSpawn(x: number, z: number, radius = 0.6): boolean {
    const [fx, fz] = this.toCellF(x, z);
    const ix = Math.round(fx);
    const iz = Math.round(fz);
    if (!this.isWalkCell(ix, iz)) return false;
    return this.sampleDist(x, z) >= radius * 0.75;
  }

  public resolveCollision(pos: THREE.Vector3, radius: number, _includeCars = true): boolean {
    let collided = false;
    const margin = 1.5;
    if (pos.x < this.minX + margin) { pos.x = this.minX + margin; collided = true; }
    if (pos.x > this.maxX - margin) { pos.x = this.maxX - margin; collided = true; }
    if (pos.z < this.minZ + margin) { pos.z = this.minZ + margin; collided = true; }
    if (pos.z > this.maxZ - margin) { pos.z = this.maxZ - margin; collided = true; }

    // Effective wall clearance tuned so characters fit smoothly past parked cars & park gates
    const targetDist = Math.max(0.28, radius * 0.78);
    const eps = 0.42;

    for (let iter = 0; iter < 4; iter++) {
      const d = this.sampleDist(pos.x, pos.z);
      if (d >= targetDist) break;
      collided = true;
      const gx = this.sampleDist(pos.x + eps, pos.z) - this.sampleDist(pos.x - eps, pos.z);
      const gz = this.sampleDist(pos.x, pos.z + eps) - this.sampleDist(pos.x, pos.z - eps);
      const gl = Math.hypot(gx, gz);
      if (gl > 1e-4) {
        const push = (targetDist - d) + 0.04;
        pos.x += (gx / gl) * push;
        pos.z += (gz / gl) * push;
      } else {
        break;
      }
    }

    // Hard safety net: if still on a non-walkable cell or separated by an un-climbable cliff (> maxStep), snap back cleanly
    const [fx, fz] = this.toCellF(pos.x, pos.z);
    const ix0 = Math.max(0, Math.min(this.gridW - 1, Math.round(fx)));
    const iz0 = Math.max(0, Math.min(this.gridH - 1, Math.round(fz)));
    const curWalk = this.isWalkCell(ix0, iz0);
    const curH = this.gndI16[this.cellIdx(ix0, iz0)] * this.invH;
    const tooSteep = curWalk && Math.abs(curH - pos.y) > this.maxStep + 0.95;

    if (!curWalk || tooSteep) {
      collided = true;
      let bestX = pos.x;
      let bestZ = pos.z;
      let bestScore = Infinity;
      const maxR = 10;
      const cellX = (this.maxX - this.minX) / this.gridW;
      const cellZ = (this.maxZ - this.minZ) / this.gridH;
      for (let r = 1; r <= maxR; r++) {
        for (let dz = -r; dz <= r; dz++) {
          for (let dx = -r; dx <= r; dx++) {
            if (Math.abs(dx) !== r && Math.abs(dz) !== r) continue;
            const nx = ix0 + dx;
            const nz = iz0 + dz;
            if (!this.isWalkCell(nx, nz)) continue;
            const nh = this.gndI16[this.cellIdx(nx, nz)] * this.invH;
            const dy = Math.abs(nh - pos.y);
            if (dy > this.maxStep + 0.95) continue;
            const dm = this.distU8[this.cellIdx(nx, nz)] * this.invD;
            const score = Math.hypot(dx, dz) + dy * 0.6 - Math.min(dm, 1.0) * 0.3;
            if (score < bestScore) {
              bestScore = score;
              bestX = this.minX + (nx + 0.5) * cellX;
              bestZ = this.minZ + (nz + 0.5) * cellZ;
            }
          }
        }
        if (bestScore < Infinity) break;
      }
      if (bestScore < Infinity) {
        pos.x = bestX;
        pos.z = bestZ;
      } else {
        // Fallback: closest waypoint
        let bestW = this.waypoints[0];
        let bestD = Infinity;
        for (const w of this.waypoints) {
          const dd = Math.hypot(w.x - pos.x, w.z - pos.z);
          if (dd < bestD) { bestD = dd; bestW = w; }
        }
        if (bestW) {
          pos.x = bestW.x;
          pos.z = bestW.z;
          pos.y = this.getGroundY(bestW.x, bestW.z);
        }
      }
    }

    return collided;
  }

  public hasLineOfSight(x0: number, z0: number, x1: number, z1: number, eyeOffset = 0.2): boolean {
    const dist = Math.hypot(x1 - x0, z1 - z0);
    if (dist < 1.2) return true;
    const steps = Math.max(2, Math.ceil(dist / 0.95));
    const y0 = this.getGroundY(x0, z0) + 1.55 + eyeOffset;
    const y1 = this.getGroundY(x1, z1) + 0.75 + eyeOffset;
    for (let s = 1; s < steps; s++) {
      const t = s / steps;
      const px = x0 + (x1 - x0) * t;
      const pz = z0 + (z1 - z0) * t;
      const [fx, fz] = this.toCellF(px, pz);
      const ix = Math.round(fx);
      const iz = Math.round(fz);
      if (this.isWalkCell(ix, iz)) continue;
      if (ix < 0 || ix >= this.gridW || iz < 0 || iz >= this.gridH) return false;
      const top = this.topI16[iz * this.gridW + ix] * this.invH;
      const ey = y0 + (y1 - y0) * t;
      if (top > ey + 0.35) return false;
    }
    return true;
  }

  public isBlockedForCamera(x: number, y: number, z: number): boolean {
    const [fx, fz] = this.toCellF(x, z);
    const ix = Math.round(fx);
    const iz = Math.round(fz);
    if (ix < 0 || ix >= this.gridW || iz < 0 || iz >= this.gridH) return false;
    const idx = iz * this.gridW + ix;
    if ((this.flags[idx] & FLAG_WALKABLE) !== 0) return false;
    const top = this.topI16[idx] * this.invH;
    const gnd = this.gndI16[idx] * this.invH;
    // Ignore tiny curbs / low benches for camera pull-in; block on buildings, cars, and cliffs
    return top > gnd + 1.4 && y < top + 0.25;
  }

  public update(dt: number, _wolfPos: THREE.Vector3, _onHorn: () => void): void {
    this.time += dt;

    if (this.oceanTex) {
      this.oceanTex.offset.x = (this.time * 0.018) % 1;
      this.oceanTex.offset.y = (this.time * 0.011) % 1;
    }
    if (this.harborWaterMat) {
      this.harborWaterMat.roughness = 0.13 + Math.sin(this.time * 2.1) * 0.03;
    }

    for (const c of this.clouds) {
      c.position.x += (c.userData.speed as number) * dt;
      if (c.position.x > 180) c.position.x = -180;
    }

    for (let i = 0; i < this.hydrants.length; i++) {
      const h = this.hydrants[i];
      if (!h.ring) continue;
      if (h.used) {
        h.ring.visible = false;
      } else {
        h.ring.visible = true;
        const p = 1 + Math.sin(this.time * 3.8 + i) * 0.14;
        h.ring.scale.setScalar(p);
      }
    }
  }
}
