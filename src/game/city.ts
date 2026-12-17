import * as THREE from 'three';
import { ColliderBox, ColliderCircle, WORLD_HALF } from './types';
import {
  createAsphaltTexture,
  createAwningTexture,
  createFacadeTexture,
  createGrassTexture,
  createPlazaTexture,
  createSidewalkTexture,
  createSignTexture,
  createSkyDome,
} from './textures';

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

interface TrafficCar {
  mesh: THREE.Group;
  loop: THREE.Vector2[];
  segIdx: number;
  t: number;
  speed: number;
  maxSpeed: number;
  honkCd: number;
  wheels: THREE.Object3D[];
}

export interface CityBlockRect {
  x: number;
  z: number;
  w: number;
  d: number;
  isPark: boolean;
}

/** Deterministic PRNG so the city is lush, balanced, and reproducible. */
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

export class City {
  public readonly group = new THREE.Group();
  public readonly boxes: ColliderBox[] = [];
  public readonly circles: ColliderCircle[] = [];
  public readonly waypoints: Waypoint[] = [];
  public readonly hydrants: Hydrant[] = [];
  public readonly blocks: CityBlockRect[] = [];
  public readonly policeSpawn: THREE.Vector3 = new THREE.Vector3(0, 0, -45);

  private readonly cars: TrafficCar[] = [];
  private readonly clouds: THREE.Object3D[] = [];
  private readonly fountainDrops: { mesh: THREE.Mesh; phase: number; angle: number; speed: number }[] = [];
  private waterMesh: THREE.Mesh | null = null;
  private policeBeacons: THREE.Mesh[] = [];
  private time = 0;

  constructor() {
    const rand = mulberry32(20261217);
    this.buildSkyAndGround();
    this.buildRoadNetwork();
    this.buildBlocks(rand);
    this.buildPerimeterAndSkyline(rand);
    this.buildWaypoints();
    this.buildTraffic(rand);
    this.buildClouds(rand);
  }

  private buildSkyAndGround(): void {
    this.group.add(createSkyDome());

    const asphaltTex = createAsphaltTexture();
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(WORLD_HALF * 2 + 16, WORLD_HALF * 2 + 16),
      new THREE.MeshStandardMaterial({ map: asphaltTex, roughness: 0.92, metalness: 0.02 })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    this.group.add(ground);

    // Outer distant lawn ring so horizon never cuts to void
    const outer = new THREE.Mesh(
      new THREE.RingGeometry(WORLD_HALF + 6, 275, 48),
      new THREE.MeshStandardMaterial({ color: '#7ea86e', roughness: 1.0 })
    );
    outer.rotation.x = -Math.PI / 2;
    outer.position.y = -0.05;
    this.group.add(outer);
  }

  private buildRoadNetwork(): void {
    // 3x3 grid of blocks:
    // Block centers at -54, 0, +54; block size = 40x40 (so edges at ±20, ±34..±74)
    // Inner avenues centered at x = ±27, z = ±27 (width 14m: 20..34)
    // Outer ring road centered at x = ±81, z = ±81 (width 14m: 74..88)
    const roadCoords = [-81, -27, 27, 81];
    const yellowMat = new THREE.MeshBasicMaterial({ color: '#f3c64f' });
    const whiteMat = new THREE.MeshBasicMaterial({ color: '#f2f3f5' });
    const dashGeo = new THREE.PlaneGeometry(0.28, 3.0);
    const dashGeoX = new THREE.PlaneGeometry(3.0, 0.28);

    const isIntersection = (a: number) =>
      roadCoords.some((rc) => Math.abs(a - rc) < 8.0);

    for (const rx of roadCoords) {
      for (let z = -WORLD_HALF + 2; z <= WORLD_HALF - 2; z += 6) {
        if (isIntersection(z)) continue;
        const m = new THREE.Mesh(dashGeo, yellowMat);
        m.rotation.x = -Math.PI / 2;
        m.position.set(rx, 0.02, z);
        this.group.add(m);
      }
    }
    for (const rz of roadCoords) {
      for (let x = -WORLD_HALF + 2; x <= WORLD_HALF - 2; x += 6) {
        if (isIntersection(x)) continue;
        const m = new THREE.Mesh(dashGeoX, yellowMat);
        m.rotation.x = -Math.PI / 2;
        m.position.set(x, 0.02, rz);
        this.group.add(m);
      }
    }

    // Crisp zebra crosswalks at every intersection approach
    const stripeZ = new THREE.PlaneGeometry(0.75, 2.8);
    const stripeX = new THREE.PlaneGeometry(2.8, 0.75);
    for (const ix of roadCoords) {
      for (const iz of roadCoords) {
        for (const dir of [-1, 1]) {
          // Along Z sides
          const cz = iz + dir * 7.6;
          if (Math.abs(cz) < WORLD_HALF - 1) {
            for (let s = -4.5; s <= 4.5; s += 1.5) {
              const m = new THREE.Mesh(stripeZ, whiteMat);
              m.rotation.x = -Math.PI / 2;
              m.position.set(ix + s, 0.022, cz);
              this.group.add(m);
            }
          }
          // Along X sides
          const cx = ix + dir * 7.6;
          if (Math.abs(cx) < WORLD_HALF - 1) {
            for (let s = -4.5; s <= 4.5; s += 1.5) {
              const m = new THREE.Mesh(stripeX, whiteMat);
              m.rotation.x = -Math.PI / 2;
              m.position.set(cx, 0.022, iz + s);
              this.group.add(m);
            }
          }
        }
      }
    }
  }

  private buildBlocks(rand: () => number): void {
    const centers = [-54, 0, 54];
    const size = 40;
    const sidewalkTex = createSidewalkTexture();
    const curbMat = new THREE.MeshStandardMaterial({ color: '#b4afa3', roughness: 0.9 });

    const palettes = [
      { wall: '#f2c6a0', trim: '#fff7ec', win: '#5a8fb4', modern: false }, // warm peach
      { wall: '#d97a63', trim: '#f8ede0', win: '#4c7ea3', modern: false }, // terracotta brick
      { wall: '#f5e1a4', trim: '#fffaf0', win: '#5d92b5', modern: false }, // butter yellow
      { wall: '#a8cfbe', trim: '#f6faf8', win: '#4c829e', modern: false }, // mint sage
      { wall: '#e8e2d5', trim: '#ffffff', win: '#568bb0', modern: false }, // cream stone
      { wall: '#b8c4d9', trim: '#f0f4fa', win: '#407096', modern: true },  // pastel glass office
      { wall: '#d6b4c2', trim: '#fdf4f7', win: '#5882a6', modern: false }, // dusty rose
      { wall: '#95b2c9', trim: '#e6eff7', win: '#386387', modern: true },  // modern blue office
      { wall: '#c96f55', trim: '#efe3d5', win: '#4b7a9e', modern: false }, // classic brick
      { wall: '#e2d4b7', trim: '#fbf6ec', win: '#5280a3', modern: false }, // sandstone
    ];
    const awningColors = ['#d94040', '#2b8a6e', '#e59224', '#3867b0', '#c74c7c', '#4a9e48'];
    const shopSigns = [
      { t: 'КАФЕ', bg: '#7c3f2c' },
      { t: 'ПИЦЦА', bg: '#c8372d' },
      { t: 'БУЛОЧНАЯ', bg: '#b87624' },
      { t: 'КОФЕ', bg: '#3e2723' },
      { t: 'ПОНЧИКИ', bg: '#c94b85' },
      { t: 'ЦВЕТЫ', bg: '#2f855a' },
      { t: 'КИНО', bg: '#6b2fa0' },
      { t: 'ЗООМАГ', bg: '#2c7a7b' },
      { t: 'МАРКЕТ', bg: '#2b6cb0' },
      { t: 'БАРБЕР', bg: '#2d3748' },
      { t: 'АПТЕКА', bg: '#2f9e44' },
      { t: 'ПОЧТА', bg: '#1e5aa8' },
      { t: 'БАНК', bg: '#334155' },
      { t: 'ХОТ-ДОГ', bg: '#d97706' },
      { t: 'КНИГИ', bg: '#8b4513' },
      { t: 'СУШИ', bg: '#b91c1c' },
    ];
    let signCursor = 0;

    // Pre-build reusable facade materials
    const facadeMats = palettes.map((p) => {
      const tex = createFacadeTexture(p.wall, p.trim, p.win, p.modern ? 4 : 3, 4, p.modern);
      return {
        mat: new THREE.MeshStandardMaterial({
          map: tex,
          roughness: p.modern ? 0.35 : 0.8,
          metalness: p.modern ? 0.25 : 0.02,
        }),
        pal: p,
      };
    });
    const roofMat = new THREE.MeshStandardMaterial({ color: '#6b7078', roughness: 0.92 });

    for (const bx of centers) {
      for (const bz of centers) {
        const isPark = bx === 0 && bz === 0;
        this.blocks.push({ x: bx, z: bz, w: size, d: size, isPark });

        // Sidewalk slab (slightly raised 0.10m — flat visuals, smooth visual curb)
        const swTex = sidewalkTex.clone();
        swTex.needsUpdate = true;
        swTex.repeat.set(10, 10);
        const slab = new THREE.Mesh(
          new THREE.BoxGeometry(size, 0.12, size),
          [curbMat, curbMat, new THREE.MeshStandardMaterial({ map: swTex, roughness: 0.88 }), curbMat, curbMat, curbMat]
        );
        slab.position.set(bx, 0.04, bz);
        slab.receiveShadow = true;
        this.group.add(slab);

        // Corner lamp posts & fire hydrants
        const half = size / 2 - 1.2;
        for (const sx of [-1, 1]) {
          for (const sz of [-1, 1]) {
            this.addLampPost(bx + sx * half, bz + sz * half);
          }
        }
        // 1 fire hydrant per block on an edge
        if (rand() < 0.85) {
          const hx = bx + (rand() < 0.5 ? -half : half);
          const hz = bz + (rand() - 0.5) * 14;
          this.addHydrant(hx, hz);
        }

        if (isPark) {
          this.buildCentralPark(rand);
          continue;
        }

        // Special Police Station facing south on north-center block (0, -54)
        const isPoliceBlock = bx === 0 && bz === -54;
        // Build 2x2 sub-buildings per block with an open walkway alley through the middle (fun escape route!)
        const subOffsets = [
          [-9.2, -9.2],
          [9.2, -9.2],
          [-9.2, 9.2],
          [9.2, 9.2],
        ];
        // Make some blocks have a cozy mini-plaza with café tables & trees
        const isMiniPlaza = (bx === 54 && bz === 0) || (bx === -54 && bz === 54);

        subOffsets.forEach(([ox, oz], idx) => {
          const cx = bx + ox;
          const cz = bz + oz;

          if (isMiniPlaza && idx === (bx === 54 ? 0 : 1)) {
            // Cozy sunny corner pocket park!
            this.addLawnPatch(cx, cz, 11.5, 11.5);
            this.addTree(cx - 2.6, cz - 2.6, 1.15, rand);
            this.addTree(cx + 2.8, cz + 2.4, 0.95, rand);
            this.addBush(cx + 2.5, cz - 2.8, 1.2);
            this.addBush(cx - 2.5, cz + 2.6, 1.1);
            this.addBench(cx, cz - 4.4, 0);
            this.addBench(cx + 4.4, cz, Math.PI / 2);
            return;
          }

          const isStation = isPoliceBlock && idx >= 2;
          if (isPoliceBlock && idx === 3) return; // merged wide station on south half

          const bw = isStation ? 28 : 11.8 + rand() * 1.8;
          const bd = isStation ? 12.5 : 11.8 + rand() * 1.8;
          const px = isStation ? bx : cx;
          const pz = isStation ? bz + 8.6 : cz;
          const bh = isStation
            ? 10.5
            : 8.5 + Math.floor(rand() * 5) * 3.2 + (Math.abs(bx) + Math.abs(bz) > 60 ? 3.0 : 0);

          const fm = isStation
            ? {
                mat: new THREE.MeshStandardMaterial({
                  map: createFacadeTexture('#2c4f7c', '#e2e8f0', '#7bb3d9', 6, 3, false),
                  roughness: 0.65,
                }),
                pal: { wall: '#2c4f7c', trim: '#e2e8f0', win: '#7bb3d9', modern: false },
              }
            : facadeMats[Math.floor(rand() * facadeMats.length)];

          const body = new THREE.Mesh(
            new THREE.BoxGeometry(bw, bh, bd),
            [fm.mat, fm.mat, roofMat, roofMat, fm.mat, fm.mat]
          );
          body.position.set(px, bh / 2 + 0.1, pz);
          body.castShadow = true;
          body.receiveShadow = true;
          this.group.add(body);

          // Parapet / roof cornice trim
          const trimMat = new THREE.MeshStandardMaterial({ color: fm.pal.trim, roughness: 0.75 });
          const cornice = new THREE.Mesh(new THREE.BoxGeometry(bw + 0.45, 0.5, bd + 0.45), trimMat);
          cornice.position.set(px, bh + 0.25, pz);
          cornice.castShadow = true;
          this.group.add(cornice);

          // Ground floor storefront plinth
          const baseMat = new THREE.MeshStandardMaterial({
            color: isStation ? '#1e3a5f' : '#4a4e57',
            roughness: 0.85,
          });
          const plinth = new THREE.Mesh(new THREE.BoxGeometry(bw + 0.18, 2.7, bd + 0.18), baseMat);
          plinth.position.set(px, 1.45, pz);
          plinth.receiveShadow = true;
          this.group.add(plinth);

          // Add collision box
          this.boxes.push({
            minX: px - bw / 2 - 0.2,
            maxX: px + bw / 2 + 0.2,
            minZ: pz - bd / 2 - 0.2,
            maxZ: pz + bd / 2 + 0.2,
            height: bh,
            kind: 'building',
          });

          // Roof details (HVAC / water tower / skylight / police beacon)
          if (isStation) {
            const sign = new THREE.Mesh(
              new THREE.BoxGeometry(9.5, 1.6, 0.35),
              new THREE.MeshStandardMaterial({ map: createSignTexture('★ ПОЛИЦИЯ ★', '#1d4ed8', '#fef08a') })
            );
            sign.position.set(px, 3.8, pz + bd / 2 + 0.25);
            this.group.add(sign);
            // Flashing red/blue beacons
            for (const s of [-1, 1]) {
              const bMesh = new THREE.Mesh(
                new THREE.CylinderGeometry(0.35, 0.4, 0.55, 10),
                new THREE.MeshStandardMaterial({
                  color: s < 0 ? '#ef4444' : '#3b82f6',
                  emissive: s < 0 ? '#ef4444' : '#3b82f6',
                  emissiveIntensity: 1.5,
                })
              );
              bMesh.position.set(px + s * 5.2, 4.9, pz + bd / 2 + 0.2);
              this.group.add(bMesh);
              this.policeBeacons.push(bMesh);
            }
            this.policeSpawn.set(px, 0, pz + bd / 2 + 3.4);
          } else {
            // Striped awning & Cyrillic storefront sign on the side facing nearest street
            const faceDir =
              Math.abs(oz) > 0 && (oz > 0 ? bz <= 0 : bz >= 0)
                ? oz > 0
                  ? 'S'
                  : 'N'
                : ox > 0
                ? 'E'
                : 'W';
            if (rand() < 0.78) {
              const awCol = awningColors[Math.floor(rand() * awningColors.length)];
              const awMat = new THREE.MeshStandardMaterial({ map: createAwningTexture(awCol), roughness: 0.75 });
              const aw = new THREE.Mesh(new THREE.BoxGeometry(bw * 0.76, 0.16, 1.5), awMat);
              const door = new THREE.Mesh(
                new THREE.BoxGeometry(1.8, 2.3, 0.25),
                new THREE.MeshStandardMaterial({ color: '#9ed0eb', roughness: 0.25, metalness: 0.2 })
              );
              const sg = shopSigns[signCursor++ % shopSigns.length];
              const sign = new THREE.Mesh(
                new THREE.BoxGeometry(4.6, 0.95, 0.22),
                new THREE.MeshStandardMaterial({ map: createSignTexture(sg.t, sg.bg), roughness: 0.5 })
              );
              if (faceDir === 'S') {
                aw.position.set(px, 2.75, pz + bd / 2 + 0.65); aw.rotation.x = 0.28;
                door.position.set(px, 1.25, pz + bd / 2 + 0.1);
                sign.position.set(px, 3.45, pz + bd / 2 + 0.18);
              } else if (faceDir === 'N') {
                aw.position.set(px, 2.75, pz - bd / 2 - 0.65); aw.rotation.x = -0.28;
                door.position.set(px, 1.25, pz - bd / 2 - 0.1);
                sign.position.set(px, 3.45, pz - bd / 2 - 0.18); sign.rotation.y = Math.PI;
              } else if (faceDir === 'E') {
                aw.rotation.y = Math.PI / 2; aw.rotation.x = 0.28;
                aw.position.set(px + bw / 2 + 0.65, 2.75, pz);
                door.rotation.y = Math.PI / 2; door.position.set(px + bw / 2 + 0.1, 1.25, pz);
                sign.rotation.y = Math.PI / 2; sign.position.set(px + bw / 2 + 0.18, 3.45, pz);
              } else {
                aw.rotation.y = -Math.PI / 2; aw.rotation.x = 0.28;
                aw.position.set(px - bw / 2 - 0.65, 2.75, pz);
                door.rotation.y = Math.PI / 2; door.position.set(px - bw / 2 - 0.1, 1.25, pz);
                sign.rotation.y = -Math.PI / 2; sign.position.set(px - bw / 2 - 0.18, 3.45, pz);
              }
              this.group.add(aw, door, sign);
            }
            // Rooftop HVAC box
            if (rand() < 0.7) {
              const hvac = new THREE.Mesh(
                new THREE.BoxGeometry(2.2, 1.1, 1.8),
                new THREE.MeshStandardMaterial({ color: '#9aa1ab', roughness: 0.7 })
              );
              hvac.position.set(px + (rand() - 0.5) * (bw * 0.45), bh + 0.9, pz + (rand() - 0.5) * (bd * 0.45));
              hvac.castShadow = true;
              this.group.add(hvac);
            }
          }
        });

        // Sidewalk street trees (2 per block) + hiding bush + bench
        this.addTree(bx - 17.8, bz, 0.9, rand);
        this.addTree(bx + 17.8, bz, 0.95, rand);
        if (rand() < 0.7) this.addBush(bx, bz - 17.8, 1.05);
        if (rand() < 0.7) this.addBench(bx, bz + 17.5, Math.PI);
      }
    }
  }

  private buildCentralPark(rand: () => number): void {
    // Lush lawn covering inner 33x33 of central block
    const grassTex = createGrassTexture();
    const lawn = new THREE.Mesh(
      new THREE.PlaneGeometry(33.5, 33.5),
      new THREE.MeshStandardMaterial({ map: grassTex, roughness: 0.96 })
    );
    lawn.rotation.x = -Math.PI / 2;
    lawn.position.y = 0.115;
    lawn.receiveShadow = true;
    this.group.add(lawn);

    // Cross stone paths + circular central plaza
    const plazaTex = createPlazaTexture();
    plazaTex.repeat.set(5, 5);
    const plazaMat = new THREE.MeshStandardMaterial({ map: plazaTex, roughness: 0.85 });

    const circle = new THREE.Mesh(new THREE.CylinderGeometry(8.8, 8.8, 0.04, 32), plazaMat);
    circle.position.y = 0.12;
    circle.receiveShadow = true;
    this.group.add(circle);

    const pathNS = new THREE.Mesh(new THREE.PlaneGeometry(4.8, 35.5), plazaMat);
    pathNS.rotation.x = -Math.PI / 2;
    pathNS.position.y = 0.13;
    pathNS.receiveShadow = true;
    const pathEW = pathNS.clone();
    pathEW.rotation.z = Math.PI / 2;
    this.group.add(pathNS, pathEW);

    // Central tiered fountain landmark!
    const stoneMat = new THREE.MeshStandardMaterial({ color: '#e5dfd3', roughness: 0.72 });
    const basin = new THREE.Mesh(new THREE.CylinderGeometry(3.5, 3.8, 0.75, 20), stoneMat);
    basin.position.y = 0.48;
    basin.castShadow = true;
    basin.receiveShadow = true;
    this.group.add(basin);

    const rim = new THREE.Mesh(new THREE.TorusGeometry(3.45, 0.22, 10, 24), stoneMat);
    rim.rotation.x = Math.PI / 2;
    rim.position.y = 0.88;
    rim.castShadow = true;
    this.group.add(rim);

    this.waterMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(3.25, 3.25, 0.1, 20),
      new THREE.MeshStandardMaterial({
        color: '#38bdf8',
        emissive: '#0284c7',
        emissiveIntensity: 0.2,
        roughness: 0.12,
        metalness: 0.15,
        transparent: true,
        opacity: 0.88,
      })
    );
    this.waterMesh.position.y = 0.78;
    this.group.add(this.waterMesh);

    const pillar = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.8, 2.2, 12), stoneMat);
    pillar.position.y = 1.65;
    pillar.castShadow = true;
    this.group.add(pillar);

    const bowl = new THREE.Mesh(new THREE.CylinderGeometry(1.5, 0.45, 0.5, 16), stoneMat);
    bowl.position.y = 2.65;
    bowl.castShadow = true;
    this.group.add(bowl);

    const finial = new THREE.Mesh(new THREE.SphereGeometry(0.32, 12, 10), stoneMat);
    finial.position.y = 3.15;
    this.group.add(finial);

    // Animated water arc droplets
    const dropGeo = new THREE.SphereGeometry(0.09, 6, 6);
    const dropMat = new THREE.MeshBasicMaterial({ color: '#e0f7ff', transparent: true, opacity: 0.85 });
    for (let i = 0; i < 18; i++) {
      const m = new THREE.Mesh(dropGeo, dropMat);
      this.group.add(m);
      this.fountainDrops.push({
        mesh: m,
        phase: (i / 18) * Math.PI * 2,
        angle: (i / 18) * Math.PI * 2,
        speed: 1.45 + (i % 3) * 0.22,
      });
    }

    this.circles.push({ x: 0, z: 0, r: 3.9, kind: 'fountain', solid: true });

    // 4 benches around plaza (facing fountain)
    for (let i = 0; i < 4; i++) {
      const a = Math.PI / 4 + (i * Math.PI) / 2;
      this.addBench(Math.cos(a) * 6.9, Math.sin(a) * 6.9, -a - Math.PI / 2);
    }

    // Lush trees & stealth bushes in the 4 park quadrants
    const quads = [
      [-1, -1],
      [1, -1],
      [-1, 1],
      [1, 1],
    ];
    for (const [sx, sz] of quads) {
      this.addTree(sx * 12.2, sz * 12.0, 1.25, rand);
      this.addTree(sx * 7.8, sz * 13.0, 0.95, rand);
      this.addTree(sx * 13.2, sz * 7.2, 1.0, rand);
      // Hiding bushes (player can Lie inside to lose wanted stars!)
      this.addBush(sx * 9.8, sz * 9.2, 1.45);
      this.addBush(sx * 5.8, sz * 9.8, 1.25);
      this.addFlowerBed(sx * 10.6, sz * 5.4, rand);
    }

    // Hot-dog kiosk in NE park corner
    const kiosk = new THREE.Group();
    const kBody = new THREE.Mesh(
      new THREE.BoxGeometry(3.0, 2.3, 2.2),
      new THREE.MeshStandardMaterial({ color: '#fef3c7', roughness: 0.7 })
    );
    kBody.position.y = 1.2;
    kBody.castShadow = true;
    const kRoof = new THREE.Mesh(
      new THREE.BoxGeometry(3.6, 0.35, 2.8),
      new THREE.MeshStandardMaterial({ map: createAwningTexture('#e11d48'), roughness: 0.65 })
    );
    kRoof.position.y = 2.55;
    kRoof.castShadow = true;
    const kSign = new THREE.Mesh(
      new THREE.BoxGeometry(2.6, 0.6, 0.16),
      new THREE.MeshStandardMaterial({ map: createSignTexture('ХОТ-ДОГИ', '#dc2626', '#fef08a') })
    );
    kSign.position.set(0, 3.05, 1.0);
    kiosk.add(kBody, kRoof, kSign);
    kiosk.position.set(11.5, 0, -10.5);
    kiosk.rotation.y = -Math.PI / 4;
    this.group.add(kiosk);
    this.circles.push({ x: 11.5, z: -10.5, r: 1.9, kind: 'prop', solid: true });
  }

  private addLawnPatch(x: number, z: number, w: number, d: number): void {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(w, d),
      new THREE.MeshStandardMaterial({ color: '#64a84e', roughness: 0.95 })
    );
    m.rotation.x = -Math.PI / 2;
    m.position.set(x, 0.115, z);
    m.receiveShadow = true;
    this.group.add(m);
  }

  private addTree(x: number, z: number, scale: number, rand: () => number): void {
    const g = new THREE.Group();
    const trunk = new THREE.Mesh(
      new THREE.CylinderGeometry(0.24 * scale, 0.34 * scale, 2.4 * scale, 7),
      new THREE.MeshStandardMaterial({ color: '#7a5233', roughness: 0.95 })
    );
    trunk.position.y = 1.2 * scale;
    trunk.castShadow = true;
    g.add(trunk);

    const greens = ['#3f8f3e', '#4ea043', '#357d3b', '#5ca944', '#469449'];
    const col = greens[Math.floor(rand() * greens.length)];
    const leafMat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.85, flatShading: true });

    if (rand() < 0.3) {
      // Stylized layered pine
      for (let i = 0; i < 3; i++) {
        const cone = new THREE.Mesh(
          new THREE.ConeGeometry((1.8 - i * 0.38) * scale, (2.1 - i * 0.2) * scale, 7),
          leafMat
        );
        cone.position.y = (2.6 + i * 1.15) * scale;
        cone.castShadow = true;
        g.add(cone);
      }
    } else {
      // Fluffy multi-puff deciduous tree
      const puffs = [
        [0, 3.2, 0, 1.55],
        [0.85, 2.8, 0.3, 1.05],
        [-0.8, 2.9, -0.25, 1.1],
        [0.1, 2.85, -0.8, 1.0],
        [0.2, 4.1, 0.15, 0.95],
      ];
      for (const [px, py, pz, r] of puffs) {
        const m = new THREE.Mesh(new THREE.DodecahedronGeometry(r * scale, 0), leafMat);
        m.position.set(px * scale, py * scale, pz * scale);
        m.castShadow = true;
        m.receiveShadow = true;
        g.add(m);
      }
    }
    g.position.set(x, 0.08, z);
    g.rotation.y = rand() * Math.PI * 2;
    this.group.add(g);
    this.circles.push({ x, z, r: 0.42 * scale, kind: 'tree', solid: true });
  }

  private addBush(x: number, z: number, scale: number): void {
    const mat = new THREE.MeshStandardMaterial({ color: '#3b8c40', roughness: 0.9, flatShading: true });
    const g = new THREE.Group();
    const offsets = [
      [0, 0.58, 0, 0.78],
      [0.52, 0.42, 0.22, 0.56],
      [-0.48, 0.45, -0.18, 0.58],
    ];
    for (const [ox, oy, oz, r] of offsets) {
      const m = new THREE.Mesh(new THREE.DodecahedronGeometry(r * scale, 0), mat);
      m.position.set(ox * scale, oy * scale, oz * scale);
      m.castShadow = true;
      g.add(m);
    }
    g.position.set(x, 0.08, z);
    this.group.add(g);
    // Soft non-blocking stealth bush!
    this.circles.push({ x, z, r: 1.05 * scale, kind: 'bush', solid: false });
  }

  private addFlowerBed(x: number, z: number, rand: () => number): void {
    const bed = new THREE.Mesh(
      new THREE.CylinderGeometry(1.15, 1.25, 0.22, 10),
      new THREE.MeshStandardMaterial({ color: '#6b4423', roughness: 1.0 })
    );
    bed.position.set(x, 0.16, z);
    this.group.add(bed);
    const cols = ['#f43f5e', '#facc15', '#fb923c', '#a855f7', '#ffffff'];
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2 + rand() * 0.4;
      const d = 0.25 + rand() * 0.65;
      const fl = new THREE.Mesh(
        new THREE.SphereGeometry(0.14, 6, 5),
        new THREE.MeshStandardMaterial({ color: cols[i % cols.length], roughness: 0.6 })
      );
      fl.position.set(x + Math.cos(a) * d, 0.34, z + Math.sin(a) * d);
      this.group.add(fl);
    }
  }

  private addBench(x: number, z: number, rotY: number): void {
    const g = new THREE.Group();
    const wood = new THREE.MeshStandardMaterial({ color: '#a0673a', roughness: 0.85 });
    const iron = new THREE.MeshStandardMaterial({ color: '#2b303a', roughness: 0.6, metalness: 0.5 });
    const seat = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.1, 0.55), wood);
    seat.position.y = 0.46;
    seat.castShadow = true;
    const back = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.48, 0.09), wood);
    back.position.set(0, 0.78, -0.24);
    back.rotation.x = -0.14;
    back.castShadow = true;
    for (const s of [-0.8, 0.8]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.46, 0.5), iron);
      leg.position.set(s, 0.23, 0);
      g.add(leg);
    }
    g.add(seat, back);
    g.position.set(x, 0.08, z);
    g.rotation.y = rotY;
    this.group.add(g);
    this.circles.push({ x, z, r: 0.72, kind: 'prop', solid: true });
  }

  private addLampPost(x: number, z: number): void {
    const iron = new THREE.MeshStandardMaterial({ color: '#2d333d', roughness: 0.55, metalness: 0.55 });
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.11, 4.6, 6), iron);
    pole.position.set(x, 2.38, z);
    pole.castShadow = true;
    const bulb = new THREE.Mesh(
      new THREE.SphereGeometry(0.24, 8, 6),
      new THREE.MeshStandardMaterial({ color: '#fff7d6', emissive: '#fde68a', emissiveIntensity: 0.45 })
    );
    bulb.position.set(x, 4.78, z);
    this.group.add(pole, bulb);
    this.circles.push({ x, z, r: 0.22, kind: 'prop', solid: true });
  }

  private addHydrant(x: number, z: number): void {
    const red = new THREE.MeshStandardMaterial({ color: '#dc2626', roughness: 0.45, metalness: 0.2 });
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.18, 0.72, 8), red);
    body.position.set(x, 0.44, z);
    body.castShadow = true;
    const cap = new THREE.Mesh(new THREE.SphereGeometry(0.16, 8, 6), red);
    cap.position.set(x, 0.82, z);
    this.group.add(body, cap);
    this.circles.push({ x, z, r: 0.26, kind: 'prop', solid: true });
    this.hydrants.push({ x, z, used: false });
  }

  private buildPerimeterAndSkyline(rand: () => number): void {
    // Low crisp decorative boundary fence/bollards at ±WORLD_HALF so player sees world limit cleanly
    const wallMat = new THREE.MeshStandardMaterial({ color: '#8d96a5', roughness: 0.8 });
    const railMat = new THREE.MeshStandardMaterial({ color: '#f59e0b', roughness: 0.5 });
    const span = WORLD_HALF * 2;
    const sides = [
      [0, -WORLD_HALF - 0.5, span, 1.2],
      [0, WORLD_HALF + 0.5, span, 1.2],
      [-WORLD_HALF - 0.5, 0, 1.2, span],
      [WORLD_HALF + 0.5, 0, 1.2, span],
    ];
    for (const [x, z, w, d] of sides) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, 1.15, d), wallMat);
      m.position.set(x, 0.55, z);
      this.group.add(m);
      const top = new THREE.Mesh(new THREE.BoxGeometry(w, 0.16, d), railMat);
      top.position.set(x, 1.18, z);
      this.group.add(top);
    }

    // Distant stylized skyline silhouettes framing the city!
    const skyColors = ['#93a8c4', '#a3b5cc', '#889db8', '#b0bfd4', '#9aaec7'];
    for (let i = 0; i < 48; i++) {
      const a = (i / 48) * Math.PI * 2;
      const dist = WORLD_HALF + 28 + rand() * 38;
      const bx = Math.cos(a) * dist;
      const bz = Math.sin(a) * dist;
      const w = 14 + rand() * 18;
      const d = 14 + rand() * 18;
      const h = 18 + rand() * 44;
      const m = new THREE.Mesh(
        new THREE.BoxGeometry(w, h, d),
        new THREE.MeshStandardMaterial({ color: skyColors[i % skyColors.length], roughness: 0.9 })
      );
      m.position.set(bx, h / 2 - 0.5, bz);
      this.group.add(m);
    }
  }

  private buildWaypoints(): void {
    const add = (x: number, z: number, kind: Waypoint['kind']): number => {
      const id = this.waypoints.length;
      this.waypoints.push({ id, x, z, neighbors: [], kind });
      return id;
    };

    // Sidewalk perimeter points around every block (offset 18.2 from block center)
    const centers = [-54, 0, 54];
    for (const bx of centers) {
      for (const bz of centers) {
        const o = 18.2;
        const pts: [number, number][] = [
          [bx - o, bz - o], [bx, bz - o], [bx + o, bz - o],
          [bx + o, bz], [bx + o, bz + o], [bx, bz + o],
          [bx - o, bz + o], [bx - o, bz],
        ];
        for (const [px, pz] of pts) {
          add(px, pz, bx === 0 && bz === 0 ? 'park' : 'sidewalk');
        }
        // Alley midpoints for non-park, non-police blocks
        if (!(bx === 0 && bz === 0)) {
          add(bx, bz, 'sidewalk');
        }
      }
    }

    // Central Park plaza loop & path midpoints (radius 5.8 around fountain)
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      add(Math.cos(a) * 5.8, Math.sin(a) * 5.8, 'plaza');
    }
    add(0, -11.5, 'park');
    add(0, 11.5, 'park');
    add(-11.5, 0, 'park');
    add(11.5, 0, 'park');
    // Extra scenic park stroll spots
    add(-14.5, -14.5, 'park');
    add(14.5, 14.5, 'park');
    add(-14.5, 14.5, 'park');

    // Connect nearby waypoints with clear line-of-sight
    for (let i = 0; i < this.waypoints.length; i++) {
      const a = this.waypoints[i];
      for (let j = i + 1; j < this.waypoints.length; j++) {
        const b = this.waypoints[j];
        const dist = Math.hypot(a.x - b.x, a.z - b.z);
        if (dist > 3.5 && dist <= 22.0 && this.hasLineOfSight(a.x, a.z, b.x, b.z, 0.45)) {
          a.neighbors.push(j);
          b.neighbors.push(i);
        }
      }
    }
  }

  private buildCarMesh(color: string, isTaxi = false, isPolice = false): { mesh: THREE.Group; wheels: THREE.Object3D[] } {
    const g = new THREE.Group();
    const bodyMat = new THREE.MeshStandardMaterial({ color: isPolice ? '#1e293b' : color, roughness: 0.35, metalness: 0.35 });
    const glassMat = new THREE.MeshStandardMaterial({ color: '#7dd3fc', roughness: 0.15, metalness: 0.4 });
    const wheelMat = new THREE.MeshStandardMaterial({ color: '#1f2329', roughness: 0.9 });

    const chassis = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.72, 4.1), bodyMat);
    chassis.position.y = 0.62;
    chassis.castShadow = true;
    chassis.receiveShadow = true;
    g.add(chassis);

    const cabin = new THREE.Mesh(
      new THREE.BoxGeometry(1.66, 0.62, 2.15),
      isPolice ? new THREE.MeshStandardMaterial({ color: '#f8fafc', roughness: 0.4 }) : bodyMat
    );
    cabin.position.set(0, 1.25, -0.2);
    cabin.castShadow = true;
    g.add(cabin);

    const windshield = new THREE.Mesh(new THREE.BoxGeometry(1.52, 0.46, 2.22), glassMat);
    windshield.position.set(0, 1.26, -0.2);
    g.add(windshield);

    // Headlights & taillights
    const hlMat = new THREE.MeshBasicMaterial({ color: '#fef9c3' });
    const tlMat = new THREE.MeshBasicMaterial({ color: '#ef4444' });
    for (const s of [-0.62, 0.62]) {
      const hl = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.2, 0.08), hlMat);
      hl.position.set(s, 0.66, 2.06);
      const tl = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.2, 0.08), tlMat);
      tl.position.set(s, 0.66, -2.06);
      g.add(hl, tl);
    }

    if (isTaxi) {
      const top = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.22, 0.35), new THREE.MeshBasicMaterial({ color: '#fde047' }));
      top.position.set(0, 1.66, -0.2);
      g.add(top);
    }
    if (isPolice) {
      const barR = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.16, 0.25), new THREE.MeshBasicMaterial({ color: '#ef4444' }));
      const barB = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.16, 0.25), new THREE.MeshBasicMaterial({ color: '#3b82f6' }));
      barR.position.set(-0.26, 1.64, -0.2);
      barB.position.set(0.26, 1.64, -0.2);
      g.add(barR, barB);
    }

    const wheels: THREE.Object3D[] = [];
    const wGeo = new THREE.CylinderGeometry(0.34, 0.34, 0.28, 12);
    wGeo.rotateZ(Math.PI / 2);
    for (const [wx, wz] of [[-0.95, 1.25], [0.95, 1.25], [-0.95, -1.25], [0.95, -1.25]]) {
      const w = new THREE.Mesh(wGeo, wheelMat);
      w.position.set(wx, 0.34, wz);
      w.castShadow = true;
      g.add(w);
      wheels.push(w);
    }
    return { mesh: g, wheels };
  }

  private buildTraffic(rand: () => number): void {
    // Inner square ring road (clockwise lane offset ±3.2m from ±27)
    const innerCW = [
      new THREE.Vector2(-30.2, -30.2),
      new THREE.Vector2(30.2, -30.2),
      new THREE.Vector2(30.2, 30.2),
      new THREE.Vector2(-30.2, 30.2),
    ];
    const outerCCW = [
      new THREE.Vector2(-77.8, -77.8),
      new THREE.Vector2(-77.8, 77.8),
      new THREE.Vector2(77.8, 77.8),
      new THREE.Vector2(77.8, -77.8),
    ];
    const colors = ['#ef4444', '#facc15', '#3b82f6', '#10b981', '#f97316', '#f8fafc', '#8b5cf6', '#06b6d4'];

    const spawn = (loop: THREE.Vector2[], segIdx: number, t: number, idx: number) => {
      const isTaxi = idx === 1 || idx === 5;
      const isPolice = idx === 3;
      const { mesh, wheels } = this.buildCarMesh(isTaxi ? '#facc15' : colors[idx % colors.length], isTaxi, isPolice);
      this.group.add(mesh);
      this.cars.push({
        mesh,
        loop,
        segIdx,
        t,
        speed: 0,
        maxSpeed: 7.5 + rand() * 3.0,
        honkCd: 0,
        wheels,
      });
    };

    for (let i = 0; i < 4; i++) spawn(innerCW, i, 0.25 + rand() * 0.4, i);
    for (let i = 0; i < 5; i++) spawn(outerCCW, i % 4, (i * 0.7) % 1, i + 4);
  }

  private buildClouds(rand: () => number): void {
    const mat = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 1.0, flatShading: true });
    for (let i = 0; i < 16; i++) {
      const c = new THREE.Group();
      const puffs = 3 + Math.floor(rand() * 3);
      for (let p = 0; p < puffs; p++) {
        const m = new THREE.Mesh(new THREE.DodecahedronGeometry(3.5 + rand() * 3.2, 1), mat);
        m.position.set((p - puffs / 2) * 3.8, (rand() - 0.5) * 1.4, (rand() - 0.5) * 2.2);
        m.scale.y = 0.55;
        c.add(m);
      }
      c.position.set((rand() - 0.5) * 240, 44 + rand() * 20, (rand() - 0.5) * 240);
      this.group.add(c);
      this.clouds.push(c);
    }
  }

  public hasLineOfSight(x0: number, z0: number, x1: number, z1: number, pad = 0.1): boolean {
    const dx = x1 - x0;
    const dz = z1 - z0;
    const steps = Math.max(4, Math.ceil(Math.hypot(dx, dz) / 2.0));
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const x = x0 + dx * t;
      const z = z0 + dz * t;
      for (const b of this.boxes) {
        if (x > b.minX - pad && x < b.maxX + pad && z > b.minZ - pad && z < b.maxZ + pad) {
          return false;
        }
      }
      if (x * x + z * z < 4.1 * 4.1) return false; // fountain
    }
    return true;
  }

  /** Smooth circle-vs-city sliding collision. Returns true if pushed. */
  public resolveCollision(pos: THREE.Vector3, radius: number, includeCars = true): boolean {
    let hit = false;
    const limit = WORLD_HALF - radius - 0.2;
    if (pos.x < -limit) { pos.x = -limit; hit = true; }
    if (pos.x > limit) { pos.x = limit; hit = true; }
    if (pos.z < -limit) { pos.z = -limit; hit = true; }
    if (pos.z > limit) { pos.z = limit; hit = true; }

    for (const b of this.boxes) {
      const cx = Math.max(b.minX, Math.min(pos.x, b.maxX));
      const cz = Math.max(b.minZ, Math.min(pos.z, b.maxZ));
      const dx = pos.x - cx;
      const dz = pos.z - cz;
      const d2 = dx * dx + dz * dz;
      if (d2 < radius * radius) {
        hit = true;
        if (d2 > 1e-6) {
          const d = Math.sqrt(d2);
          pos.x = cx + (dx / d) * radius;
          pos.z = cz + (dz / d) * radius;
        } else {
          // Inside box: push along shallowest axis
          const dl = Math.abs(pos.x - b.minX);
          const dr = Math.abs(b.maxX - pos.x);
          const dt = Math.abs(pos.z - b.minZ);
          const db = Math.abs(b.maxZ - pos.z);
          const mn = Math.min(dl, dr, dt, db);
          if (mn === dl) pos.x = b.minX - radius;
          else if (mn === dr) pos.x = b.maxX + radius;
          else if (mn === dt) pos.z = b.minZ - radius;
          else pos.z = b.maxZ + radius;
        }
      }
    }

    for (const c of this.circles) {
      if (!c.solid) continue;
      const dx = pos.x - c.x;
      const dz = pos.z - c.z;
      const minD = radius + c.r;
      const d2 = dx * dx + dz * dz;
      if (d2 < minD * minD) {
        hit = true;
        const d = Math.max(1e-4, Math.sqrt(d2));
        pos.x = c.x + (dx / d) * minD;
        pos.z = c.z + (dz / d) * minD;
      }
    }

    if (includeCars) {
      for (const car of this.cars) {
        const dx = pos.x - car.mesh.position.x;
        const dz = pos.z - car.mesh.position.z;
        const minD = radius + 1.55;
        const d2 = dx * dx + dz * dz;
        if (d2 < minD * minD) {
          hit = true;
          const d = Math.max(1e-4, Math.sqrt(d2));
          pos.x = car.mesh.position.x + (dx / d) * minD;
          pos.z = car.mesh.position.z + (dz / d) * minD;
        }
      }
    }
    return hit;
  }

  public isInBush(x: number, z: number): boolean {
    for (const c of this.circles) {
      if (c.kind === 'bush') {
        const dx = x - c.x;
        const dz = z - c.z;
        if (dx * dx + dz * dz < (c.r + 0.55) ** 2) return true;
      }
    }
    return false;
  }

  /** Ground elevation (sidewalks & park are raised 0.10m, streets are 0.0m). */
  public getGroundY(x: number, z: number): number {
    for (const bl of this.blocks) {
      if (Math.abs(x - bl.x) <= bl.w / 2 && Math.abs(z - bl.z) <= bl.d / 2) {
        return 0.11;
      }
    }
    return 0.0;
  }

  public isValidSpawn(x: number, z: number, radius = 0.8): boolean {
    if (Math.abs(x) > WORLD_HALF - 2 || Math.abs(z) > WORLD_HALF - 2) return false;
    for (const b of this.boxes) {
      if (x > b.minX - radius && x < b.maxX + radius && z > b.minZ - radius && z < b.maxZ + radius) return false;
    }
    for (const c of this.circles) {
      if (c.solid && Math.hypot(x - c.x, z - c.z) < c.r + radius) return false;
    }
    return true;
  }

  public update(dt: number, wolfPos: THREE.Vector3, onHorn: () => void): void {
    this.time += dt;

    // Fountain splash droplets
    for (const d of this.fountainDrops) {
      const u = ((this.time * d.speed + d.phase) % 1 + 1) % 1;
      const r = 0.2 + u * 2.5;
      const y = 3.1 + Math.sin(u * Math.PI) * 1.15 - u * u * 2.25;
      d.mesh.position.set(Math.cos(d.angle) * r, Math.max(0.8, y), Math.sin(d.angle) * r);
      const s = 0.7 + (1 - u) * 0.6;
      d.mesh.scale.setScalar(s);
    }
    if (this.waterMesh) {
      this.waterMesh.position.y = 0.78 + Math.sin(this.time * 3.0) * 0.025;
    }

    // Police station beacons flash
    this.policeBeacons.forEach((b, i) => {
      const m = b.material as THREE.MeshStandardMaterial;
      m.emissiveIntensity = Math.sin(this.time * 9.0 + i * Math.PI) > 0 ? 2.6 : 0.25;
    });

    // Clouds drift
    for (let i = 0; i < this.clouds.length; i++) {
      const c = this.clouds[i];
      c.position.x += (0.8 + (i % 4) * 0.35) * dt;
      if (c.position.x > 140) c.position.x = -140;
    }

    // Cruising AI cars (politely brake & honk when wolf is right ahead!)
    for (const car of this.cars) {
      if (car.honkCd > 0) car.honkCd -= dt;
      const a = car.loop[car.segIdx];
      const b = car.loop[(car.segIdx + 1) % car.loop.length];
      const segLen = a.distanceTo(b);
      const dirX = (b.x - a.x) / segLen;
      const dirZ = (b.y - a.y) / segLen;

      const curX = a.x + (b.x - a.x) * car.t;
      const curZ = a.y + (b.y - a.y) * car.t;

      const toWolfX = wolfPos.x - curX;
      const toWolfZ = wolfPos.z - curZ;
      const fwd = toWolfX * dirX + toWolfZ * dirZ;
      const lat = Math.abs(-toWolfX * dirZ + toWolfZ * dirX);
      const blockedByWolf = fwd > 1.0 && fwd < 8.5 && lat < 2.2;

      const targetSpeed = blockedByWolf ? 0 : car.maxSpeed;
      car.speed += (targetSpeed - car.speed) * Math.min(1, dt * (blockedByWolf ? 7.0 : 2.5));
      if (blockedByWolf && car.honkCd <= 0 && fwd < 6.5) {
        car.honkCd = 2.6;
        onHorn();
      }

      car.t += (car.speed * dt) / segLen;
      if (car.t >= 1) {
        car.t -= 1;
        car.segIdx = (car.segIdx + 1) % car.loop.length;
      }

      const na = car.loop[car.segIdx];
      const nb = car.loop[(car.segIdx + 1) % car.loop.length];
      const nx = na.x + (nb.x - na.x) * car.t;
      const nz = na.y + (nb.y - na.y) * car.t;
      car.mesh.position.set(nx, 0, nz);
      const targetYaw = Math.atan2(nb.x - na.x, nb.y - na.y);
      let diff = targetYaw - car.mesh.rotation.y;
      while (diff > Math.PI) diff -= Math.PI * 2;
      while (diff < -Math.PI) diff += Math.PI * 2;
      car.mesh.rotation.y += diff * Math.min(1, dt * 8.0);

      for (const w of car.wheels) w.rotation.x += (car.speed * dt) / 0.34;
    }
  }
}
