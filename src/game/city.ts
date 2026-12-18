import * as THREE from 'three';
import { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { ColliderBox, ColliderCircle, WORLD_HALF } from './types';
import {
  createAsphaltTexture,
  createGrassTexture,
  createPlazaTexture,
  createSidewalkTexture,
  createSkyDome,
} from './textures';

export interface KitPrefabInfo {
  kind: 'vehicle' | 'building' | 'prop';
  w: number;
  h: number;
  d: number;
  wheels?: number;
  tris: number;
}

export type CityKitManifest = Record<string, KitPrefabInfo>;

export interface CityLoadBundle {
  gltf: GLTF;
  manifest: CityKitManifest;
}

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
}

export interface TrafficCar {
  mesh: THREE.Group;
  loopId: number;
  loop: THREE.Vector2[];
  segLens: number[];
  totalLen: number;
  dist: number;
  segIdx: number;
  speed: number;
  maxSpeed: number;
  yaw: number;
  halfW: number;
  halfL: number;
  wheelRadius: number;
  honkCd: number;
  color: string;
  wheels: THREE.Object3D[];
  beacons?: [THREE.Mesh, THREE.Mesh];
}

export interface CityBlockRect {
  x: number;
  z: number;
  w: number;
  d: number;
  isPark: boolean;
  isPolice?: boolean;
}

/** Deterministic PRNG so layout is rich, balanced, and reproducible. */
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function wrapAngle(a: number): number {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

const BLOCK_CENTERS = [-54, 0, 54] as const;
const BLOCK_HALF = 20; // 40x40 m city blocks
const ROAD_COORDS = [-81, -27, 27, 81] as const; // 14 m wide avenues
const SIDEWALK_Y = 0.08;

export class City {
  public readonly group = new THREE.Group();
  public readonly boxes: ColliderBox[] = [];
  public readonly circles: ColliderCircle[] = [];
  public readonly waypoints: Waypoint[] = [];
  public readonly hydrants: Hydrant[] = [];
  public readonly blocks: CityBlockRect[] = [];
  public readonly cars: TrafficCar[] = [];

  public readonly wolfSpawn = { x: 0, z: 9.8, yaw: Math.PI };
  public readonly policeSpawn = new THREE.Vector3(0, SIDEWALK_Y, -39.5);
  public readonly showcaseSpawns = [
    { x: -1.8, z: 4.8, yaw: Math.PI * 0.25 },
    { x: 2.3, z: 4.4, yaw: -Math.PI * 0.72 },
  ];

  private readonly prefabs = new Map<string, THREE.Object3D>();
  private readonly manifest: CityKitManifest;
  private readonly skyDome: THREE.Mesh;
  private readonly clouds: THREE.Object3D[] = [];
  private readonly fountainDrops: { mesh: THREE.Mesh; phase: number; angle: number; speed: number }[] = [];
  private waterMeshes: THREE.Mesh[] = [];
  private hqBeacons: THREE.Mesh[] = [];
  private lampArmSign = 1; // +1 if lamp overhang extends toward +X
  private time = 0;

  constructor(bundle: CityLoadBundle) {
    this.manifest = bundle.manifest;
    this.indexPrefabs(bundle.gltf);

    const rand = mulberry32(20261217);
    this.skyDome = createSkyDome();
    this.group.add(this.skyDome);

    this.buildGroundAndRoads();
    this.buildAllBlocks(rand);
    this.buildPerimeterAndSkyline(rand);
    this.buildWaypoints();
    this.buildTraffic(rand);
    this.buildClouds(rand);
  }

  /** Collect every named prefab from city_kit.glb and tune matte Synty PBR shading. */
  private indexPrefabs(gltf: GLTF): void {
    const seenMats = new Set<THREE.Material>();
    gltf.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (m instanceof THREE.MeshStandardMaterial && !seenMats.has(m)) {
            seenMats.add(m);
            m.envMapIntensity = 0.55;
            if (!m.roughnessMap) {
              m.roughness = 0.88;
              m.metalness = 0.04;
            } else {
              m.roughness = 1.0;
              m.metalness = Math.min(m.metalness, 0.35);
            }
            m.side = THREE.DoubleSide;
            m.needsUpdate = true;
          }
        }
      }
      if (obj.name && this.manifest[obj.name]) {
        this.prefabs.set(obj.name, obj);
      }
    });

    // Detect which local X side the streetlight arm reaches toward
    const lamp = this.prefabs.get('prop_lamp');
    if (lamp) {
      let lowX = 0, lowN = 0, highX = 0, highN = 0;
      lamp.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          const p = o.geometry.getAttribute('position');
          for (let i = 0; i < p.count; i++) {
            const y = p.getY(i);
            const x = p.getX(i);
            if (y < 0.8) { lowX += x; lowN++; }
            else if (y > 4.6) { highX += x; highN++; }
          }
        }
      });
      if (lowN > 0 && highN > 0) {
        this.lampArmSign = highX / highN >= lowX / lowN ? 1 : -1;
      }
    }
  }

  /** Clone a named Synty prefab (sharing GPU geometries & materials). */
  private clonePrefab(name: string, castShadow = true, receiveShadow = true): THREE.Group {
    const src = this.prefabs.get(name);
    const wrap = new THREE.Group();
    if (!src) return wrap;
    const inst = src.clone(true);
    inst.position.set(0, 0, 0);
    inst.rotation.set(0, 0, 0);
    inst.scale.set(1, 1, 1);
    inst.traverse((o) => {
      if (o instanceof THREE.Mesh) {
        o.castShadow = castShadow;
        o.receiveShadow = receiveShadow;
      }
    });
    wrap.add(inst);
    return wrap;
  }

  /** Place a static Synty building and register an exact rotated AABB collider. */
  private placeBuilding(
    name: string,
    x: number,
    z: number,
    rotDeg: number,
    scale = 1.0,
    y = SIDEWALK_Y,
    colliderInset = 0.88,
    addCollider = true,
    castShadow = true
  ): THREE.Group {
    const info = this.manifest[name];
    const g = this.clonePrefab(name, castShadow, true);
    const rad = (rotDeg * Math.PI) / 180;
    g.position.set(x, y, z);
    g.rotation.y = rad;
    g.scale.setScalar(scale);
    g.updateMatrix();
    g.matrixAutoUpdate = false;
    this.group.add(g);

    if (addCollider && info) {
      const c = Math.abs(Math.cos(rad));
      const s = Math.abs(Math.sin(rad));
      const rw = (info.w * c + info.d * s) * scale * 0.5 * colliderInset;
      const rd = (info.w * s + info.d * c) * scale * 0.5 * colliderInset;
      this.boxes.push({
        minX: x - rw,
        maxX: x + rw,
        minZ: z - rd,
        maxZ: z + rd,
        height: info.h * scale,
        kind: 'building',
      });
    }
    return g;
  }

  /** Place a static Synty prop with optional circle collider. */
  private placeProp(
    name: string,
    x: number,
    z: number,
    rotY = 0,
    scale = 1.0,
    y = SIDEWALK_Y,
    collider?: { r: number; kind: ColliderCircle['kind']; solid: boolean },
    castShadow = true
  ): THREE.Group {
    const g = this.clonePrefab(name, castShadow, true);
    g.position.set(x, y, z);
    g.rotation.y = rotY;
    g.scale.setScalar(scale);
    g.updateMatrix();
    g.matrixAutoUpdate = false;
    this.group.add(g);
    if (collider) {
      this.circles.push({ x, z, r: collider.r, kind: collider.kind, solid: collider.solid });
    }
    return g;
  }

  private buildGroundAndRoads(): void {
    // Crisp asphalt roadbed covering the entire 176x176m playable city
    const asphaltTex = createAsphaltTexture();
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(WORLD_HALF * 2 + 12, WORLD_HALF * 2 + 12),
      new THREE.MeshStandardMaterial({ map: asphaltTex, roughness: 0.92, metalness: 0.02 })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    ground.matrixAutoUpdate = false;
    ground.updateMatrix();
    this.group.add(ground);

    // Wide outer green lawn matching Synty grass hue so horizon fades softly into sky fog
    const outer = new THREE.Mesh(
      new THREE.RingGeometry(WORLD_HALF + 4, 290, 64),
      new THREE.MeshStandardMaterial({ color: '#6f9c54', roughness: 0.98, metalness: 0.0 })
    );
    outer.rotation.x = -Math.PI / 2;
    outer.position.y = -0.04;
    outer.receiveShadow = true;
    outer.matrixAutoUpdate = false;
    outer.updateMatrix();
    this.group.add(outer);

    // Lane dashes & crisp crosswalks across all 14m wide avenues
    const yellowMat = new THREE.MeshBasicMaterial({ color: '#f3c64f' });
    const whiteMat = new THREE.MeshBasicMaterial({ color: '#f2f3f5' });
    const dashZ = new THREE.PlaneGeometry(0.28, 3.0);
    const dashX = new THREE.PlaneGeometry(3.0, 0.28);
    const isInter = (a: number) => ROAD_COORDS.some((rc) => Math.abs(a - rc) < 8.4);

    // Batch dashes & zebra stripes via InstancedMesh for silky-smooth frame rate
    const zPos: [number, number][] = [];
    const xPos: [number, number][] = [];
    for (const rc of ROAD_COORDS) {
      for (let p = -84; p <= 84; p += 6) {
        if (!isInter(p)) {
          zPos.push([rc, p]);
          xPos.push([p, rc]);
        }
      }
    }
    this.addInstancedFlat(dashZ, yellowMat, zPos, 0.015);
    this.addInstancedFlat(dashX, yellowMat, xPos, 0.015);

    const stripeZ = new THREE.PlaneGeometry(0.72, 2.8);
    const stripeX = new THREE.PlaneGeometry(2.8, 0.72);
    const szPos: [number, number][] = [];
    const sxPos: [number, number][] = [];
    for (const ix of ROAD_COORDS) {
      for (const iz of ROAD_COORDS) {
        for (const off of [-8.2, 8.2]) {
          for (let s = -4.6; s <= 4.6; s += 1.53) {
            if (Math.abs(iz + off) < WORLD_HALF - 1) szPos.push([ix + s, iz + off]);
            if (Math.abs(ix + off) < WORLD_HALF - 1) sxPos.push([ix + off, iz + s]);
          }
        }
      }
    }
    this.addInstancedFlat(stripeZ, whiteMat, szPos, 0.018);
    this.addInstancedFlat(stripeX, whiteMat, sxPos, 0.018);
  }

  private addInstancedFlat(
    geo: THREE.PlaneGeometry,
    mat: THREE.Material,
    pts: [number, number][],
    y: number
  ): void {
    if (pts.length === 0) return;
    const im = new THREE.InstancedMesh(geo, mat, pts.length);
    const dummy = new THREE.Object3D();
    dummy.rotation.x = -Math.PI / 2;
    for (let i = 0; i < pts.length; i++) {
      dummy.position.set(pts[i][0], y, pts[i][1]);
      dummy.updateMatrix();
      im.setMatrixAt(i, dummy.matrix);
    }
    im.instanceMatrix.needsUpdate = true;
    im.matrixAutoUpdate = false;
    im.updateMatrix();
    this.group.add(im);
  }

  private buildAllBlocks(rand: () => number): void {
    const sidewalkTex = createSidewalkTexture();
    const grassTex = createGrassTexture();
    const plazaTex = createPlazaTexture();

    const sidewalkMat = new THREE.MeshStandardMaterial({ map: sidewalkTex, roughness: 0.9, metalness: 0.02 });
    const curbMat = new THREE.MeshStandardMaterial({ color: '#b4ada2', roughness: 0.92 });
    const grassMat = new THREE.MeshStandardMaterial({ map: grassTex, roughness: 0.96, metalness: 0.0 });
    const plazaMat = new THREE.MeshStandardMaterial({ map: plazaTex, roughness: 0.88, metalness: 0.02 });
    const yardMat = new THREE.MeshStandardMaterial({ color: '#6ea152', roughness: 0.96, metalness: 0.0 });

    const slabGeo = new THREE.BoxGeometry(BLOCK_HALF * 2, SIDEWALK_Y, BLOCK_HALF * 2);

    for (const bx of BLOCK_CENTERS) {
      for (const bz of BLOCK_CENTERS) {
        const isPark = bx === 0 && bz === 0;
        const isPolice = bx === 0 && bz === -54;
        this.blocks.push({ x: bx, z: bz, w: BLOCK_HALF * 2, d: BLOCK_HALF * 2, isPark, isPolice });

        const slab = new THREE.Mesh(slabGeo, [curbMat, curbMat, sidewalkMat, curbMat, curbMat, curbMat]);
        slab.position.set(bx, SIDEWALK_Y * 0.5, bz);
        slab.receiveShadow = true;
        slab.matrixAutoUpdate = false;
        slab.updateMatrix();
        this.group.add(slab);

        if (isPark) {
          this.buildCentralPark(grassMat, plazaMat, rand);
        } else {
          this.buildDistrictBlock(bx, bz, yardMat, plazaMat, rand);
        }

        this.addBlockStreetFurniture(bx, bz, isPark);
      }
    }
  }

  private buildCentralPark(
    grassMat: THREE.MeshStandardMaterial,
    plazaMat: THREE.MeshStandardMaterial,
    rand: () => number
  ): void {
    // 4 lush lawn quadrants leaving generous 6.8m wide sunlit cross-walkways
    const lawnGeo = new THREE.PlaneGeometry(13.0, 13.0);
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const lawn = new THREE.Mesh(lawnGeo, grassMat);
        lawn.rotation.x = -Math.PI / 2;
        lawn.position.set(sx * 10.2, SIDEWALK_Y + 0.014, sz * 10.2);
        lawn.receiveShadow = true;
        lawn.matrixAutoUpdate = false;
        lawn.updateMatrix();
        this.group.add(lawn);
      }
    }

    // Central circular stone plaza
    const plaza = new THREE.Mesh(new THREE.CircleGeometry(7.8, 32), plazaMat);
    plaza.rotation.x = -Math.PI / 2;
    plaza.position.y = SIDEWALK_Y + 0.022;
    plaza.receiveShadow = true;
    plaza.matrixAutoUpdate = false;
    plaza.updateMatrix();
    this.group.add(plaza);

    // Real Synty stone fountain centerpiece!
    this.placeProp('prop_fountain', 0, 0, 0, 1.18, SIDEWALK_Y + 0.02, {
      r: 3.1,
      kind: 'fountain',
      solid: true,
    });

    // Shimmering animated water surface inside fountain basin
    const waterMat = new THREE.MeshStandardMaterial({
      color: '#38bdf8',
      emissive: '#0284c7',
      emissiveIntensity: 0.22,
      roughness: 0.14,
      metalness: 0.12,
      transparent: true,
      opacity: 0.86,
    });
    const fWater = new THREE.Mesh(new THREE.CylinderGeometry(2.35, 2.35, 0.08, 12), waterMat);
    fWater.position.set(0, SIDEWALK_Y + 0.62, 0);
    this.group.add(fWater);
    this.waterMeshes.push(fWater);

    // Sparkling water-arc droplets from fountain spout
    const dropGeo = new THREE.SphereGeometry(0.09, 6, 6);
    const dropMat = new THREE.MeshBasicMaterial({ color: '#e0f7ff', transparent: true, opacity: 0.88 });
    for (let i = 0; i < 18; i++) {
      const m = new THREE.Mesh(dropGeo, dropMat);
      this.group.add(m);
      this.fountainDrops.push({
        mesh: m,
        phase: (i / 18) * Math.PI * 2,
        angle: (i / 18) * Math.PI * 2,
        speed: 1.55 + (i % 3) * 0.22,
      });
    }

    // NW quadrant: Synty duck pond with floating tubes + shimmering water
    this.placeProp('prop_pond', -10.5, -10.5, 0.35, 0.92, SIDEWALK_Y + 0.02, {
      r: 2.75,
      kind: 'prop',
      solid: true,
    });
    const pWater = new THREE.Mesh(new THREE.CylinderGeometry(2.35, 2.35, 0.06, 16), waterMat);
    pWater.position.set(-10.5, SIDEWALK_Y + 0.62, -10.5);
    this.group.add(pWater);
    this.waterMeshes.push(pWater);

    // NE quadrant: Synty hot-dog cart with striped umbrella + cozy cafe plaza
    this.placeProp('prop_stall', 9.8, -9.8, -Math.PI * 0.25, 0.95, SIDEWALK_Y + 0.02, {
      r: 1.55,
      kind: 'prop',
      solid: true,
    });

    // SW quadrant: Synty playground (carousel + playhouse)
    this.placeProp('prop_carousel', -8.8, 9.2, 0.2, 0.9, SIDEWALK_Y + 0.02, {
      r: 2.0,
      kind: 'prop',
      solid: true,
    });
    this.placeProp('prop_playhouse', -13.0, 12.6, Math.PI * 0.22, 0.72, SIDEWALK_Y + 0.02, {
      r: 1.45,
      kind: 'prop',
      solid: true,
    });

    // SE quadrant: Synty swing set
    this.placeProp('prop_swings', 10.2, 10.4, -Math.PI * 0.25, 0.86, SIDEWALK_Y + 0.02, {
      r: 2.1,
      kind: 'prop',
      solid: true,
    });

    // Real Synty pine trees & stealth hiding bushes framing every park quadrant
    const trees: [number, number, number][] = [
      [-14.6, -14.6, 1.35], [-6.2, -14.8, 1.15], [-14.8, -6.0, 1.2],
      [14.6, -14.6, 1.4],   [6.2, -14.6, 1.1],   [14.8, -6.2, 1.25],
      [-14.8, 6.2, 1.2],    [-6.2, 14.8, 1.25],
      [14.6, 14.6, 1.4],    [6.2, 14.8, 1.15],   [14.8, 6.2, 1.2],
    ];
    for (const [tx, tz, sc] of trees) {
      const pname = rand() < 0.6 ? 'prop_pine_lg' : 'prop_pine_md';
      this.placeProp(pname, tx, tz, rand() * Math.PI * 2, sc, SIDEWALK_Y + 0.01, {
        r: 0.45 * sc,
        kind: 'tree',
        solid: true,
      });
    }

    // Soft non-blocking stealth bushes (wolf can Lie down inside to hide from police!)
    const bushes: [number, number, number][] = [
      [-11.8, -6.0, 1.05], [-5.8, -11.4, 0.95],
      [13.0, -10.8, 1.05], [6.4, -10.6, 0.95],
      [-12.6, 8.2, 1.0],   [-9.8, 14.2, 1.05],
      [13.4, 9.6, 1.05],   [9.6, 14.2, 0.95],
    ];
    for (const [bx, bz, sc] of bushes) {
      this.placeProp('prop_bush', bx, bz, rand() * Math.PI * 2, sc, SIDEWALK_Y + 0.01, {
        r: 1.25 * sc,
        kind: 'bush',
        solid: false,
      });
    }
  }

  private addYard(bx: number, bz: number, w: number, d: number, mat: THREE.Material): void {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d), mat);
    m.rotation.x = -Math.PI / 2;
    m.position.set(bx, SIDEWALK_Y + 0.014, bz);
    m.receiveShadow = true;
    m.matrixAutoUpdate = false;
    m.updateMatrix();
    this.group.add(m);
  }

  private placeParkedCar(name: string, x: number, z: number, rotDeg: number, scale = 0.84): void {
    const info = this.manifest[name];
    const g = this.clonePrefab(name, true, true);
    const rad = (rotDeg * Math.PI) / 180;
    g.position.set(x, SIDEWALK_Y + 0.01, z);
    g.rotation.y = rad;
    g.scale.setScalar(scale);
    g.updateMatrix();
    g.matrixAutoUpdate = false;
    this.group.add(g);
    if (info) {
      const c = Math.abs(Math.cos(rad));
      const s = Math.abs(Math.sin(rad));
      const rw = (info.w * c + info.d * s) * scale * 0.46;
      const rd = (info.w * s + info.d * c) * scale * 0.46;
      this.boxes.push({
        minX: x - rw,
        maxX: x + rw,
        minZ: z - rd,
        maxZ: z + rd,
        height: info.h * scale,
        kind: 'prop',
      });
    }
  }

  private buildDistrictBlock(
    bx: number,
    bz: number,
    yardMat: THREE.Material,
    plazaMat: THREE.Material,
    rand: () => number
  ): void {
    // Every building is positioned strictly inside [-15.8, +15.8] local so wide 4m sidewalks wrap
    // every block and generous alleys let the wolf sprint through effortlessly.

    if (bx === 0 && bz === -54) {
      // N — Police & Rescue HQ Plaza (helipad HQ + parked cruiser & ambulance!)
      this.addYard(bx, bz, 30.5, 30.5, plazaMat);
      this.placeBuilding('bld_corner_plaza', bx, bz - 5.2, 0, 1.0, SIDEWALK_Y, 0.88);
      this.placeBuilding('bld_shop_teal', bx - 11.4, bz + 8.6, 90, 0.96);
      this.placeBuilding('bld_shop_brick', bx + 11.4, bz + 8.6, -90, 0.96);
      this.placeParkedCar('veh_police', bx - 4.0, bz + 9.2, 0, 0.85);
      this.placeParkedCar('veh_ambulance', bx + 4.0, bz + 9.2, 0, 0.85);
      this.placeProp('prop_cone', bx - 6.8, bz + 13.8, 0, 0.78);
      this.placeProp('prop_cone', bx + 6.8, bz + 13.8, 0, 0.78);

      // Flashing red/blue rooftop beacon on HQ
      const rB = new THREE.Mesh(
        new THREE.BoxGeometry(0.95, 0.36, 0.5),
        new THREE.MeshBasicMaterial({ color: '#ef4444' })
      );
      const bB = new THREE.Mesh(
        new THREE.BoxGeometry(0.95, 0.36, 0.5),
        new THREE.MeshBasicMaterial({ color: '#3b82f6' })
      );
      rB.position.set(bx - 0.65, SIDEWALK_Y + 9.9, bz + 2.2);
      bB.position.set(bx + 0.65, SIDEWALK_Y + 9.9, bz + 2.2);
      this.group.add(rB, bB);
      this.hqBeacons.push(rB, bB);
      return;
    }

    if (bx === -54 && bz === -54) {
      // NW — Burger Diner & Downtown Food Quarter
      this.addYard(bx, bz, 30.0, 30.0, plazaMat);
      this.placeBuilding('bld_diner', bx + 8.5, bz + 8.5, -90, 1.04);
      this.placeBuilding('bld_downtown_south', bx - 4.6, bz - 9.2, 0, 0.96);
      this.placeBuilding('bld_shop_tan', bx + 10.6, bz - 9.0, 0, 0.92);
      this.placeBuilding('bld_shop_brick', bx - 10.2, bz + 9.0, 90, 0.98);
      this.placeProp('prop_stall', bx - 2.0, bz + 9.8, 0, 0.92, SIDEWALK_Y, { r: 1.4, kind: 'prop', solid: true });
      this.placeProp('prop_pine_lg', bx - 14.2, bz + 0.2, 0.4, 1.25, SIDEWALK_Y, { r: 0.5, kind: 'tree', solid: true });
      return;
    }

    if (bx === 54 && bz === -54) {
      // NE — Glass Skyscraper Financial Core
      this.addYard(bx, bz, 30.0, 30.0, plazaMat);
      this.placeBuilding('bld_sky_oct', bx - 8.2, bz - 8.2, 0, 1.06);
      this.placeBuilding('bld_sky_helipad', bx + 8.6, bz - 8.2, 90, 1.06);
      this.placeBuilding('bld_sky_blue', bx + 9.4, bz + 9.0, 180, 1.15);
      this.placeBuilding('bld_sky_glass', bx - 9.2, bz + 8.8, 0, 1.06);
      this.placeProp('prop_bush', bx, bz, 0.3, 1.15, SIDEWALK_Y, { r: 1.2, kind: 'bush', solid: false });
      return;
    }

    if (bx === -54 && bz === 0) {
      // W — Cozy Suburbs & White Church
      this.addYard(bx, bz, 31.5, 31.5, yardMat);
      this.placeBuilding('bld_church', bx - 6.6, bz - 7.0, 90, 0.92, SIDEWALK_Y + 0.01, 0.8);
      this.placeBuilding('bld_house_brown', bx + 8.6, bz - 8.6, 180, 0.96, SIDEWALK_Y + 0.01, 0.88);
      this.placeBuilding('bld_cottage_grey', bx + 8.2, bz + 9.2, 0, 1.0, SIDEWALK_Y + 0.01, 0.88);
      this.placeBuilding('bld_cottage_dark', bx - 9.6, bz + 9.2, 90, 1.05, SIDEWALK_Y + 0.01, 0.88);
      this.addSuburbanGreenery(bx, bz, [[-14.2, 0.5], [14.2, 0.2], [-1.0, 14.0], [1.5, -14.2]], rand);
      return;
    }

    if (bx === 54 && bz === 0) {
      // E — Midtown High-Rises
      this.addYard(bx, bz, 30.0, 30.0, plazaMat);
      this.placeBuilding('bld_downtown_strip', bx - 9.4, bz, 180, 0.98);
      this.placeBuilding('bld_sky_tan', bx + 9.4, bz - 9.2, -90, 1.14);
      this.placeBuilding('bld_sky_glass', bx + 9.2, bz + 8.6, -90, 1.06);
      this.placeProp('prop_bush', bx + 1.2, bz - 10.2, 0.5, 1.05, SIDEWALK_Y, { r: 1.15, kind: 'bush', solid: false });
      this.placeProp('prop_bush', bx + 1.2, bz + 10.2, 1.8, 1.05, SIDEWALK_Y, { r: 1.15, kind: 'bush', solid: false });
      return;
    }

    if (bx === -54 && bz === 54) {
      // SW — Residential Avenue
      this.addYard(bx, bz, 31.5, 31.5, yardMat);
      this.placeBuilding('bld_house_blue', bx - 7.4, bz - 7.2, 90, 0.94, SIDEWALK_Y + 0.01, 0.84);
      this.placeBuilding('bld_house_grey', bx + 6.8, bz + 9.4, 180, 0.94, SIDEWALK_Y + 0.01, 0.86);
      this.placeBuilding('bld_house_brown', bx + 8.8, bz - 8.4, 0, 0.95, SIDEWALK_Y + 0.01, 0.88);
      this.placeBuilding('bld_cottage_dark', bx - 10.2, bz + 9.6, 0, 1.05, SIDEWALK_Y + 0.01, 0.88);
      this.addSuburbanGreenery(bx, bz, [[-14.2, 1.5], [14.2, 1.2], [-3.2, 14.2]], rand);
      return;
    }

    if (bx === 0 && bz === 54) {
      // S — Brick Promenade & Apartments
      this.addYard(bx, bz, 30.0, 30.0, plazaMat);
      this.placeBuilding('bld_apt_corner', bx - 4.6, bz + 7.2, 180, 0.96, SIDEWALK_Y, 0.88);
      this.placeBuilding('bld_diner', bx - 8.6, bz - 8.8, 180, 1.0);
      this.placeBuilding('bld_shop_tan', bx + 9.8, bz - 9.0, 180, 0.96);
      this.placeBuilding('bld_shop_teal', bx + 10.4, bz + 9.2, -90, 0.98);
      return;
    }

    // SE (54, 54) — Downtown South & Towers
    this.addYard(bx, bz, 30.0, 30.0, plazaMat);
    this.placeBuilding('bld_downtown_south', bx + 4.4, bz + 9.0, 180, 0.96);
    this.placeBuilding('bld_sky_oct', bx - 8.6, bz - 8.4, 45, 1.0, SIDEWALK_Y, 0.84);
    this.placeBuilding('bld_sky_blue', bx + 9.4, bz - 8.8, 0, 1.12);
    this.placeBuilding('bld_shop_brick', bx - 10.4, bz + 9.2, 0, 0.98);
  }

  private addSuburbanGreenery(bx: number, bz: number, pts: [number, number][], rand: () => number): void {
    for (const [ox, oz] of pts) {
      this.placeProp('prop_pine_lg', bx + ox, bz + oz, rand() * Math.PI * 2, 1.2 + rand() * 0.25, SIDEWALK_Y + 0.01, {
        r: 0.48,
        kind: 'tree',
        solid: true,
      });
      this.placeProp(
        'prop_bush_sm',
        bx + ox + (ox > 0 ? -1.4 : 1.4),
        bz + oz + (oz > 0 ? -1.0 : 1.0),
        rand() * Math.PI * 2,
        1.1,
        SIDEWALK_Y + 0.01
      );
    }
  }

  private addBlockStreetFurniture(bx: number, bz: number, isPark: boolean): void {
    // Real Synty streetlights tucked right along curb edges, arms reaching toward the avenue
    const edge = BLOCK_HALF - 0.95;
    const arm = this.lampArmSign;
    const lampSpecs: [number, number, number][] = [
      [bx - edge, bz - 11.5, arm > 0 ? Math.PI : 0],
      [bx - edge, bz + 11.5, arm > 0 ? Math.PI : 0],
      [bx + edge, bz - 11.5, arm > 0 ? 0 : Math.PI],
      [bx + edge, bz + 11.5, arm > 0 ? 0 : Math.PI],
      [bx - 11.5, bz - edge, arm > 0 ? Math.PI / 2 : -Math.PI / 2],
      [bx + 11.5, bz - edge, arm > 0 ? Math.PI / 2 : -Math.PI / 2],
      [bx - 11.5, bz + edge, arm > 0 ? -Math.PI / 2 : Math.PI / 2],
      [bx + 11.5, bz + edge, arm > 0 ? -Math.PI / 2 : Math.PI / 2],
    ];
    for (const [lx, lz, rot] of lampSpecs) {
      this.placeProp('prop_lamp', lx, lz, rot, 1.04, SIDEWALK_Y, {
        r: 0.24,
        kind: 'prop',
        solid: true,
      });
    }

    // Real Synty red fire hydrants on corner sidewalks (interactive dog bonus!)
    const hOff = BLOCK_HALF - 1.35;
    const corners: [number, number][] = isPark
      ? [[bx - hOff, bz - hOff], [bx + hOff, bz - hOff], [bx - hOff, bz + hOff], [bx + hOff, bz + hOff]]
      : [[bx - Math.sign(bx || 1) * hOff, bz - Math.sign(bz || 1) * hOff]];
    for (const [hx, hz] of corners) {
      this.placeProp('prop_hydrant', hx, hz, 0, 0.62, SIDEWALK_Y, {
        r: 0.28,
        kind: 'prop',
        solid: true,
      });
      this.hydrants.push({ x: hx, z: hz, used: false });
    }
  }

  private buildPerimeterAndSkyline(rand: () => number): void {
    // Low crisp boundary curb & amber rail at ±WORLD_HALF
    const wallMat = new THREE.MeshStandardMaterial({ color: '#8d96a5', roughness: 0.84 });
    const railMat = new THREE.MeshStandardMaterial({ color: '#f3c64f', roughness: 0.55 });
    const span = WORLD_HALF * 2 + 1.2;
    const sides: [number, number, number, number][] = [
      [0, -WORLD_HALF - 0.5, span, 1.0],
      [0, WORLD_HALF + 0.5, span, 1.0],
      [-WORLD_HALF - 0.5, 0, 1.0, span],
      [WORLD_HALF + 0.5, 0, 1.0, span],
    ];
    for (const [x, z, w, d] of sides) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.95, d), wallMat);
      m.position.set(x, 0.46, z);
      m.matrixAutoUpdate = false;
      m.updateMatrix();
      this.group.add(m);
      const top = new THREE.Mesh(new THREE.BoxGeometry(w, 0.14, d), railMat);
      top.position.set(x, 0.99, z);
      top.matrixAutoUpdate = false;
      top.updateMatrix();
      this.group.add(top);
    }

    // 360° distant skyline built from REAL Synty skyscrapers & pine trees (no fake grey boxes!)
    const towers = [
      'bld_sky_oct',
      'bld_sky_blue',
      'bld_sky_helipad',
      'bld_sky_tan',
      'bld_sky_glass',
      'bld_shop_tan',
      'bld_shop_brick',
      'bld_shop_teal',
      'bld_downtown_south',
    ];
    const placedSky: { minX: number; maxX: number; minZ: number; maxZ: number }[] = [];
    for (let i = 0; i < 48; i++) {
      const a = (i / 48) * Math.PI * 2 + (rand() - 0.5) * 0.05;
      const pname = towers[Math.floor(rand() * towers.length)];
      const info = this.manifest[pname];
      if (!info) continue;
      const rotDeg = Math.floor(rand() * 4) * 90;
      const sc = 1.2 + rand() * 0.72;
      const rad = (rotDeg * Math.PI) / 180;
      const hw = (info.w * Math.abs(Math.cos(rad)) + info.d * Math.abs(Math.sin(rad))) * sc * 0.5;
      const hd = (info.w * Math.abs(Math.sin(rad)) + info.d * Math.abs(Math.cos(rad))) * sc * 0.5;
      const dist = WORLD_HALF + 32 + (i % 3) * 16 + rand() * 10;
      // Push outward along ray onto a square-safe ring outside the outer road & pine belt
      const cx = Math.cos(a);
      const cz = Math.sin(a);
      const minScaleX = Math.abs(cx) > 0.05 ? (WORLD_HALF + 14 + hw) / Math.abs(cx) : Infinity;
      const minScaleZ = Math.abs(cz) > 0.05 ? (WORLD_HALF + 14 + hd) / Math.abs(cz) : Infinity;
      const r = Math.max(dist, Math.min(minScaleX, minScaleZ) + 4);
      const bx = cx * r;
      const bz = cz * r;
      const box = { minX: bx - hw, maxX: bx + hw, minZ: bz - hd, maxZ: bz + hd };
      const hitsOther = placedSky.some(
        (p) => box.minX < p.maxX + 2.5 && box.maxX > p.minX - 2.5 && box.minZ < p.maxZ + 2.5 && box.maxZ > p.minZ - 2.5
      );
      if (hitsOther) continue;
      placedSky.push(box);
      this.placeBuilding(pname, bx, bz, rotDeg, sc, -0.04, 0, false, false);
    }

    // Green border belt of Synty pine trees right outside the perimeter rail
    for (let i = -84; i <= 84; i += 14) {
      for (const side of [-1, 1]) {
        const sc1 = 1.45 + rand() * 0.5;
        const sc2 = 1.45 + rand() * 0.5;
        this.placeProp('prop_pine_lg', i, side * (WORLD_HALF + 5.8 + rand() * 3), rand() * 6.28, sc1, -0.04, undefined, false);
        this.placeProp('prop_pine_lg', side * (WORLD_HALF + 5.8 + rand() * 3), i, rand() * 6.28, sc2, -0.04, undefined, false);
      }
    }
  }

  private buildWaypoints(): void {
    const add = (x: number, z: number, kind: Waypoint['kind']): void => {
      if (!this.isValidSpawn(x, z, 0.55)) return;
      this.waypoints.push({ id: this.waypoints.length, x, z, neighbors: [], kind });
    };

    for (const bx of BLOCK_CENTERS) {
      for (const bz of BLOCK_CENTERS) {
        const o = BLOCK_HALF - 1.9; // 18.1m — squarely centered on the wide 4m sidewalk
        const pts: [number, number][] = [
          [bx - o, bz - o], [bx, bz - o], [bx + o, bz - o],
          [bx + o, bz],     [bx + o, bz + o], [bx, bz + o],
          [bx - o, bz + o], [bx - o, bz],
        ];
        for (const [px, pz] of pts) {
          add(px, pz, bx === 0 && bz === 0 ? 'park' : 'sidewalk');
        }
        // Central alley hub inside outer blocks
        if (!(bx === 0 && bz === 0)) {
          add(bx, bz, 'sidewalk');
          add(bx, bz + 12.2, 'sidewalk');
          add(bx, bz - 12.2, 'sidewalk');
          add(bx + 12.2, bz, 'sidewalk');
          add(bx - 12.2, bz, 'sidewalk');
        }
      }
    }

    // Central Park plaza ring & wide cross-paths
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      add(Math.cos(a) * 5.6, Math.sin(a) * 5.6, 'plaza');
    }
    add(0, -11.8, 'park');
    add(0, 11.8, 'park');
    add(-11.8, 0, 'park');
    add(11.8, 0, 'park');
    add(-5.5, -13.0, 'park');
    add(5.5, -13.0, 'park');
    add(-5.5, 13.0, 'park');
    add(5.5, 13.0, 'park');

    // Connect nearby walkable waypoints with clear line-of-sight
    for (let i = 0; i < this.waypoints.length; i++) {
      const a = this.waypoints[i];
      for (let j = i + 1; j < this.waypoints.length; j++) {
        const b = this.waypoints[j];
        const dist = Math.hypot(a.x - b.x, a.z - b.z);
        if (dist > 3.0 && dist <= 22.5 && this.hasLineOfSight(a.x, a.z, b.x, b.z, 0.45)) {
          a.neighbors.push(j);
          b.neighbors.push(i);
        }
      }
    }
  }

  private makeLoop(corners: [number, number][]): { loop: THREE.Vector2[]; segLens: number[]; totalLen: number } {
    const loop = corners.map(([x, z]) => new THREE.Vector2(x, z));
    const segLens: number[] = [];
    let totalLen = 0;
    for (let i = 0; i < loop.length; i++) {
      const len = loop[i].distanceTo(loop[(i + 1) % loop.length]);
      segLens.push(len);
      totalLen += len;
    }
    return { loop, segLens, totalLen };
  }

  private buildTraffic(rand: () => number): void {
    // Two-way right-hand traffic loops on both the inner avenue (±27) and outer ring road (±81)!
    const loops = [
      // 0: Inner CW lane (±23.6) — hugs Central Park side
      this.makeLoop([[-23.6, -23.6], [23.6, -23.6], [23.6, 23.6], [-23.6, 23.6]]),
      // 1: Inner CCW lane (±30.4) — opposite lane along downtown blocks
      this.makeLoop([[-30.4, -30.4], [-30.4, 30.4], [30.4, 30.4], [30.4, -30.4]]),
      // 2: Outer CW lane (±77.6)
      this.makeLoop([[-77.6, -77.6], [77.6, -77.6], [77.6, 77.6], [-77.6, 77.6]]),
      // 3: Outer CCW lane (±84.4)
      this.makeLoop([[-84.4, -84.4], [-84.4, 84.4], [84.4, 84.4], [84.4, -84.4]]),
    ];

    // ALL 14 authentic Synty vehicles from POLYGON Mini - City Pack!
    const roster: { name: string; color: string; scale: number; speed: number; loopId: number; frac: number }[] = [
      // Inner CW (4 iconic cars right around Central Park)
      { name: 'veh_taxi',       color: '#facc15', scale: 0.84, speed: 9.2,  loopId: 0, frac: 0.12 },
      { name: 'veh_blue_sport', color: '#2563eb', scale: 0.84, speed: 10.6, loopId: 0, frac: 0.37 },
      { name: 'veh_police',     color: '#1e3a8a', scale: 0.84, speed: 9.6,  loopId: 0, frac: 0.62 },
      { name: 'veh_red_van',    color: '#dc2626', scale: 0.84, speed: 8.4,  loopId: 0, frac: 0.87 },

      // Inner CCW (5 varied vehicles cruising the opposite lane)
      { name: 'veh_city_bus',   color: '#f97316', scale: 0.80, speed: 7.4,  loopId: 1, frac: 0.08 },
      { name: 'veh_yellow_suv', color: '#eab308', scale: 0.84, speed: 9.0,  loopId: 1, frac: 0.28 },
      { name: 'veh_pickup',     color: '#fb923c', scale: 0.84, speed: 8.8,  loopId: 1, frac: 0.48 },
      { name: 'veh_ambulance',  color: '#f8fafc', scale: 0.84, speed: 9.4,  loopId: 1, frac: 0.68 },
      { name: 'veh_muscle',     color: '#1f2937', scale: 0.84, speed: 10.2, loopId: 1, frac: 0.88 },

      // Outer CW (5 vehicles)
      { name: 'veh_school_bus', color: '#f59e0b', scale: 0.82, speed: 8.2,  loopId: 2, frac: 0.05 },
      { name: 'veh_garbage',    color: '#16a34a', scale: 0.82, speed: 7.8,  loopId: 2, frac: 0.25 },
      { name: 'veh_blue_suv',   color: '#0284c7', scale: 0.84, speed: 9.6,  loopId: 2, frac: 0.45 },
      { name: 'veh_white_van',  color: '#e2e8f0', scale: 0.84, speed: 9.0,  loopId: 2, frac: 0.65 },
      { name: 'veh_taxi',       color: '#facc15', scale: 0.84, speed: 9.8,  loopId: 2, frac: 0.85 },

      // Outer CCW (5 vehicles)
      { name: 'veh_box_truck',  color: '#94a3b8', scale: 0.82, speed: 8.0,  loopId: 3, frac: 0.10 },
      { name: 'veh_police',     color: '#1e3a8a', scale: 0.84, speed: 10.4, loopId: 3, frac: 0.30 },
      { name: 'veh_blue_sport', color: '#2563eb', scale: 0.84, speed: 11.2, loopId: 3, frac: 0.50 },
      { name: 'veh_red_van',    color: '#dc2626', scale: 0.84, speed: 9.0,  loopId: 3, frac: 0.70 },
      { name: 'veh_city_bus',   color: '#f97316', scale: 0.80, speed: 7.6,  loopId: 3, frac: 0.90 },
    ];

    for (const spec of roster) {
      const info = this.manifest[spec.name];
      if (!info) continue;
      const mesh = this.clonePrefab(spec.name, true, true);
      mesh.scale.setScalar(spec.scale);
      const wheels: THREE.Object3D[] = [];
      mesh.traverse((o) => {
        if (o.name.startsWith('wheel_')) wheels.push(o);
      });

      let beacons: [THREE.Mesh, THREE.Mesh] | undefined;
      if (spec.name === 'veh_police' || spec.name === 'veh_ambulance') {
        const bR = new THREE.Mesh(
          new THREE.BoxGeometry(0.46, 0.22, 0.34),
          new THREE.MeshBasicMaterial({ color: '#ef4444' })
        );
        const bB = new THREE.Mesh(
          new THREE.BoxGeometry(0.46, 0.22, 0.34),
          new THREE.MeshBasicMaterial({ color: '#3b82f6' })
        );
        const by = spec.name === 'veh_police' ? 2.52 : 3.38;
        const bz = spec.name === 'veh_police' ? -0.15 : 0.35;
        bR.position.set(-0.34, by, bz);
        bB.position.set(0.34, by, bz);
        mesh.add(bR, bB);
        beacons = [bR, bB];
      }

      const lp = loops[spec.loopId];
      const dist = ((spec.frac + (rand() - 0.5) * 0.02) % 1 + 1) % 1 * lp.totalLen;
      const car: TrafficCar = {
        mesh,
        loopId: spec.loopId,
        loop: lp.loop,
        segLens: lp.segLens,
        totalLen: lp.totalLen,
        dist,
        segIdx: 0,
        speed: spec.speed * 0.85,
        maxSpeed: spec.speed,
        yaw: 0,
        halfW: info.w * spec.scale * 0.44,
        halfL: info.d * spec.scale * 0.47,
        wheelRadius: 0.42 * spec.scale,
        honkCd: 0,
        color: spec.color,
        wheels,
        beacons,
      };
      this.sampleCarPose(car, true);
      this.group.add(mesh);
      this.cars.push(car);
    }
  }

  private sampleCarPose(car: TrafficCar, snapYaw: boolean, dt = 0.016): { fx: number; fz: number } {
    let rem = ((car.dist % car.totalLen) + car.totalLen) % car.totalLen;
    let seg = 0;
    while (seg < car.segLens.length - 1 && rem >= car.segLens[seg]) {
      rem -= car.segLens[seg];
      seg++;
    }
    car.segIdx = seg;
    const a = car.loop[seg];
    const b = car.loop[(seg + 1) % car.loop.length];
    const len = car.segLens[seg];
    const t = rem / len;
    const px = a.x + (b.x - a.x) * t;
    const pz = a.y + (b.y - a.y) * t;

    // Gentle look-ahead along loop for smooth rounded cornering
    const lookRem = rem + 3.2;
    let lx: number, lz: number;
    if (lookRem <= len) {
      const lt = lookRem / len;
      lx = a.x + (b.x - a.x) * lt;
      lz = a.y + (b.y - a.y) * lt;
    } else {
      const c = car.loop[(seg + 2) % car.loop.length];
      const nextLen = car.segLens[(seg + 1) % car.segLens.length];
      const lt = Math.min(1, (lookRem - len) / nextLen);
      lx = b.x + (c.x - b.x) * lt;
      lz = b.y + (c.y - b.y) * lt;
    }
    const dx = lx - px;
    const dz = lz - pz;
    const dl = Math.hypot(dx, dz) || 1;
    const fx = dx / dl;
    const fz = dz / dl;
    const targetYaw = Math.atan2(fx, fz);

    if (snapYaw) {
      car.yaw = targetYaw;
    } else {
      car.yaw += wrapAngle(targetYaw - car.yaw) * Math.min(1, dt * 8.5);
    }
    car.mesh.position.set(px, 0.01, pz);
    car.mesh.rotation.y = car.yaw;
    return { fx: Math.sin(car.yaw), fz: Math.cos(car.yaw) };
  }

  private buildClouds(rand: () => number): void {
    const mat = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 1.0, flatShading: true });
    for (let i = 0; i < 16; i++) {
      const c = new THREE.Group();
      const puffs = 3 + Math.floor(rand() * 3);
      for (let p = 0; p < puffs; p++) {
        const m = new THREE.Mesh(new THREE.DodecahedronGeometry(3.4 + rand() * 3.0, 1), mat);
        m.position.set((p - puffs / 2) * 3.8, (rand() - 0.5) * 1.3, (rand() - 0.5) * 2.1);
        m.scale.y = 0.52;
        c.add(m);
      }
      c.position.set((rand() - 0.5) * 250, 48 + rand() * 18, (rand() - 0.5) * 250);
      this.group.add(c);
      this.clouds.push(c);
    }
  }

  /** Keep sky dome centered on camera so far clip plane can NEVER clip a circle into the sky. */
  public syncSky(camPos: THREE.Vector3): void {
    this.skyDome.position.copy(camPos);
  }

  public getGroundY(x: number, z: number): number {
    for (const bx of BLOCK_CENTERS) {
      if (Math.abs(x - bx) <= BLOCK_HALF) {
        for (const bz of BLOCK_CENTERS) {
          if (Math.abs(z - bz) <= BLOCK_HALF) return SIDEWALK_Y;
        }
        return 0;
      }
    }
    return 0;
  }

  public isInBush(x: number, z: number): boolean {
    for (const c of this.circles) {
      if (c.kind === 'bush' && Math.hypot(x - c.x, z - c.z) <= c.r) return true;
    }
    return false;
  }

  public isValidSpawn(x: number, z: number, radius = 0.55): boolean {
    if (Math.abs(x) > WORLD_HALF - radius - 0.8 || Math.abs(z) > WORLD_HALF - radius - 0.8) return false;
    for (const b of this.boxes) {
      if (x > b.minX - radius && x < b.maxX + radius && z > b.minZ - radius && z < b.maxZ + radius) {
        return false;
      }
    }
    for (const c of this.circles) {
      if (c.solid && Math.hypot(x - c.x, z - c.z) < c.r + radius) return false;
    }
    return true;
  }

  public hasLineOfSight(x0: number, z0: number, x1: number, z1: number, pad = 0.15): boolean {
    const dx = x1 - x0;
    const dz = z1 - z0;
    const steps = Math.max(4, Math.ceil(Math.hypot(dx, dz) / 1.8));
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const x = x0 + dx * t;
      const z = z0 + dz * t;
      for (const b of this.boxes) {
        if (x > b.minX - pad && x < b.maxX + pad && z > b.minZ - pad && z < b.maxZ + pad) return false;
      }
      if (x * x + z * z < (3.1 + pad) * (3.1 + pad)) return false;
    }
    return true;
  }

  public isBlockedForCamera(x: number, y: number, z: number): boolean {
    for (const b of this.boxes) {
      if (y < b.height + 0.3 && x > b.minX - 0.25 && x < b.maxX + 0.25 && z > b.minZ - 0.25 && z < b.maxZ + 0.25) {
        return true;
      }
    }
    return false;
  }

  /** Smooth circle-vs-city & oriented-box car sliding collision. */
  public resolveCollision(pos: THREE.Vector3, radius: number, includeCars = true): boolean {
    let hit = false;
    const lim = WORLD_HALF - radius - 0.3;
    if (pos.x < -lim) { pos.x = -lim; hit = true; }
    else if (pos.x > lim) { pos.x = lim; hit = true; }
    if (pos.z < -lim) { pos.z = -lim; hit = true; }
    else if (pos.z > lim) { pos.z = lim; hit = true; }

    for (const b of this.boxes) {
      const cx = Math.max(b.minX, Math.min(pos.x, b.maxX));
      const cz = Math.max(b.minZ, Math.min(pos.z, b.maxZ));
      const dx = pos.x - cx;
      const dz = pos.z - cz;
      const d2 = dx * dx + dz * dz;
      if (d2 < radius * radius) {
        hit = true;
        if (d2 > 1e-8) {
          const d = Math.sqrt(d2);
          const push = radius - d;
          pos.x += (dx / d) * push;
          pos.z += (dz / d) * push;
        } else {
          // Deep inside: push out to nearest face
          const pl = Math.abs(pos.x - b.minX);
          const pr = Math.abs(b.maxX - pos.x);
          const pt = Math.abs(pos.z - b.minZ);
          const pb = Math.abs(b.maxZ - pos.z);
          const m = Math.min(pl, pr, pt, pb);
          if (m === pl) pos.x = b.minX - radius;
          else if (m === pr) pos.x = b.maxX + radius;
          else if (m === pt) pos.z = b.minZ - radius;
          else pos.z = b.maxZ + radius;
        }
      }
    }

    for (const c of this.circles) {
      if (!c.solid) continue;
      const dx = pos.x - c.x;
      const dz = pos.z - c.z;
      const minD = c.r + radius;
      const d2 = dx * dx + dz * dz;
      if (d2 < minD * minD) {
        hit = true;
        const d = Math.sqrt(Math.max(d2, 1e-8));
        const push = minD - d;
        pos.x += (dx / d) * push;
        pos.z += (dz / d) * push;
      }
    }

    if (includeCars) {
      for (const car of this.cars) {
        const rx = pos.x - car.mesh.position.x;
        const rz = pos.z - car.mesh.position.z;
        const cy = Math.cos(-car.yaw);
        const sy = Math.sin(-car.yaw);
        const lx = rx * cy + rz * sy;
        const lz = -rx * sy + rz * cy;
        const clx = Math.max(-car.halfW, Math.min(lx, car.halfW));
        const clz = Math.max(-car.halfL, Math.min(lz, car.halfL));
        const dx = lx - clx;
        const dz = lz - clz;
        const d2 = dx * dx + dz * dz;
        if (d2 < radius * radius) {
          hit = true;
          let nlx = lx;
          let nlz = lz;
          if (d2 > 1e-8) {
            const d = Math.sqrt(d2);
            const push = radius - d;
            nlx += (dx / d) * push;
            nlz += (dz / d) * push;
          } else {
            nlx = lx >= 0 ? car.halfW + radius : -car.halfW - radius;
          }
          const wc = Math.cos(car.yaw);
          const ws = Math.sin(car.yaw);
          pos.x = car.mesh.position.x + nlx * wc + nlz * ws;
          pos.z = car.mesh.position.z - nlx * ws + nlz * wc;
        }
      }
    }

    return hit;
  }

  public update(dt: number, wolfPos: THREE.Vector3, onHonk: () => void): void {
    this.time += dt;

    // Shimmering fountain & pond water
    for (let i = 0; i < this.waterMeshes.length; i++) {
      this.waterMeshes[i].position.y = SIDEWALK_Y + 0.62 + Math.sin(this.time * 3.1 + i * 1.4) * 0.025;
    }

    // Animated fountain arcs
    for (const d of this.fountainDrops) {
      const u = ((this.time * 0.85 + d.phase / (Math.PI * 2)) % 1 + 1) % 1;
      const r = 0.16 + u * d.speed * 1.25;
      const y = SIDEWALK_Y + 3.05 + u * 1.75 - u * u * 3.9;
      d.mesh.position.set(Math.cos(d.angle) * r, Math.max(SIDEWALK_Y + 0.65, y), Math.sin(d.angle) * r);
    }

    // Flashing red/blue beacons (HQ + police/ambulance cars)
    const flash = Math.floor(this.time * 5.2) % 2 === 0;
    if (this.hqBeacons.length === 2) {
      this.hqBeacons[0].visible = flash;
      this.hqBeacons[1].visible = !flash;
    }

    // Gentle drifting clouds
    for (const c of this.clouds) {
      c.position.x += dt * 1.15;
      if (c.position.x > 135) c.position.x = -135;
    }

    // Drive all 19 Synty vehicles smoothly along their lanes with wolf braking & car-following
    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      if (car.honkCd > 0) car.honkCd -= dt;
      if (car.beacons) {
        const cf = Math.floor(this.time * 6.5 + i) % 2 === 0;
        car.beacons[0].visible = cf;
        car.beacons[1].visible = !cf;
      }

      const fx = Math.sin(car.yaw);
      const fz = Math.cos(car.yaw);
      let targetSpeed = car.maxSpeed;

      // Brake behind slower/stopped vehicle ahead on the same loop
      for (let j = 0; j < this.cars.length; j++) {
        if (i === j || this.cars[j].loopId !== car.loopId) continue;
        const other = this.cars[j];
        const gap = ((other.dist - car.dist) % car.totalLen + car.totalLen) % car.totalLen - car.halfL - other.halfL;
        if (gap < 9.5) {
          targetSpeed = Math.min(targetSpeed, gap < 3.6 ? 0 : other.speed * ((gap - 3.6) / 5.9));
        }
      }

      // Brake & honk if wolf dashes across the lane in front of the bumper
      const wx = wolfPos.x - car.mesh.position.x;
      const wz = wolfPos.z - car.mesh.position.z;
      const fwdDist = wx * fx + wz * fz - car.halfL;
      const sideDist = Math.abs(wx * fz - wz * fx);
      if (fwdDist > -0.4 && fwdDist < 7.8 && sideDist < car.halfW + 1.15) {
        targetSpeed = 0;
        if (car.honkCd <= 0 && car.speed > 1.8) {
          car.honkCd = 2.6;
          onHonk();
        }
      }

      const accel = targetSpeed < car.speed ? 14.0 : 4.8;
      if (car.speed < targetSpeed) car.speed = Math.min(targetSpeed, car.speed + accel * dt);
      else car.speed = Math.max(targetSpeed, car.speed - accel * dt);

      car.dist = (car.dist + car.speed * dt) % car.totalLen;
      this.sampleCarPose(car, false, dt);

      // Spin all real extracted Synty wheels!
      const spin = (car.speed * dt) / car.wheelRadius;
      for (const w of car.wheels) w.rotation.x += spin;
    }
  }
}
