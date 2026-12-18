import * as THREE from 'three';
import { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { NpcAnimName, NpcRole, PeopleManifest, PersonArchetype } from './types';
import { City } from './city';

type NpcState =
  | 'walk'
  | 'idle'
  | 'startled'
  | 'cower'
  | 'bitten'
  | 'fall'
  | 'getup'
  | 'flee_clutch'
  | 'flee_panic'
  | 'alert'
  | 'chase'
  | 'kick';

export interface NpcEntity {
  id: number;
  archetype: PersonArchetype;
  root: THREE.Group;
  mixer: THREE.AnimationMixer;
  actions: Map<NpcAnimName, THREE.AnimationAction>;
  activeAnim: NpcAnimName;
  state: NpcState;
  stateTimer: number;
  yaw: number;
  speed: number;
  waypointId: number;
  prevWaypointId: number;
  bittenCooldown: number;
  bittenCount: number;
  suspicion: number; // 0..1 for police
  kickCooldown: number;
  kickHitDone: boolean;
  fleeAngle: number;
  fleeTimer: number;
  stuckTimer: number;
  lastX: number;
  lastZ: number;
  marker: THREE.Mesh; // floating VIP/contract/alert icon
  beacon: THREE.Mesh; // tall translucent beam visible when Sniff active
}

export interface BiteResult {
  npc: NpcEntity;
  fromBehind: boolean;
  knockdown: boolean;
  buttPos: THREE.Vector3;
  phrase: string;
}

const BITE_PHRASES_BUTT = [
  'АЙ!! МОЯ ЖОПА!',
  'ОЙ БЛИН!!',
  'ЗА ЩО?!',
  'ААААА!!',
  'КУСАЕТСЯ!!',
  'МАМААА!!',
  'ПОМОГИТЕ!!',
  'НЕ ТУДА!!',
  'МОИ ШТАНЫ!!',
  'ГАДСКИЙ ПЁС!!',
  'ОЙ-ЁЙ-ЁЙ!!',
  'ЩЕКОТНО — НЕТ, БОЛЬНО!!',
];
const BITE_PHRASES_FRONT = ['ЭЙ!', 'ФУ!', 'ПОШЁЛ ВОН!', 'НУ ТЫ ЧЕГО!'];
const BITE_PHRASES_POLICE = ['СТОЯТЬ!!', 'НАПАДЕНИЕ!!', 'КОД ЖОПА!!', 'ПОДКРЕПЛЕНИЕ!!'];
const BITE_PHRASES_VIP = ['НЕ ПО КОСТЮМУ!!', 'Я VIP!!', 'ЭКСКЛЮЗИВНЫЙ КУСЬ!!', 'ОХРАНА!!'];

export class NpcManager {
  public readonly group = new THREE.Group();
  public readonly npcs: NpcEntity[] = [];
  public readonly manifest: PeopleManifest;

  private readonly rigTemplate: THREE.Object3D;
  private readonly templateBoneNames: string[] = [];
  private readonly templateBoneInverses: THREE.Matrix4[] = [];
  private readonly geomById = new Map<string, THREE.BufferGeometry>();
  private readonly sharedMat: THREE.MeshStandardMaterial;
  private readonly clips = new Map<NpcAnimName, THREE.AnimationClip>();

  // Shuffled archetype rotation deck so ALL 112 adult models get spawned!
  private civilianDeck: PersonArchetype[] = [];
  private vipDeck: PersonArchetype[] = [];
  private toughDeck: PersonArchetype[] = [];
  private policeDeck: PersonArchetype[] = [];

  private nextId = 1;
  private time = 0;

  // Shared marker geometries
  private readonly starGeo = new THREE.OctahedronGeometry(0.24, 0);
  private readonly beaconGeo = new THREE.CylinderGeometry(0.32, 0.55, 22, 10, 1, true);

  constructor(gltf: GLTF, manifest: PeopleManifest) {
    this.manifest = manifest;
    this.beaconGeo.translate(0, 11, 0);

    const rig = gltf.scene.getObjectByName('RigRoot');
    if (!rig) throw new Error('people.glb missing RigRoot');
    this.rigTemplate = rig;

    let mat: THREE.MeshStandardMaterial | null = null;
    gltf.scene.traverse((obj) => {
      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
        const sm = obj as THREE.SkinnedMesh;
        this.geomById.set(sm.name, sm.geometry);
        if (!mat) {
          mat = sm.material as THREE.MeshStandardMaterial;
          mat.roughness = 0.78;
          mat.metalness = 0.03;
          mat.envMapIntensity = 0.5;
          mat.needsUpdate = true;
        }
        if (this.templateBoneNames.length === 0 && sm.skeleton) {
          for (let i = 0; i < sm.skeleton.bones.length; i++) {
            this.templateBoneNames.push(sm.skeleton.bones[i].name);
            this.templateBoneInverses.push(sm.skeleton.boneInverses[i].clone());
          }
        }
      }
    });
    if (!mat) throw new Error('people.glb missing SkinnedMesh');
    this.sharedMat = mat;

    for (const clip of gltf.animations) {
      this.clips.set(clip.name as NpcAnimName, clip);
    }

    this.refillDecks();
  }

  private shuffle<T>(arr: T[]): T[] {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }

  private refillDecks(): void {
    const civs = this.manifest.characters.filter((c) => c.role === 'civilian');
    const vips = this.manifest.characters.filter((c) => c.role === 'vip');
    const toughs = this.manifest.characters.filter((c) => c.role === 'tough');
    const cops = this.manifest.characters.filter((c) => c.role === 'police');
    if (this.civilianDeck.length === 0) this.civilianDeck = this.shuffle(civs);
    if (this.vipDeck.length === 0) this.vipDeck = this.shuffle(vips);
    if (this.toughDeck.length === 0) this.toughDeck = this.shuffle(toughs);
    if (this.policeDeck.length === 0) this.policeDeck = this.shuffle(cops);
  }

  private pickArchetype(role: NpcRole): PersonArchetype {
    this.refillDecks();
    if (role === 'police') return this.policeDeck.pop()!;
    if (role === 'vip') return this.vipDeck.pop()!;
    if (role === 'tough') return this.toughDeck.pop()!;
    return this.civilianDeck.pop()!;
  }

  public spawnInitialCrowd(city: City, wolfPos: THREE.Vector3): void {
    this.clear();
    // 52 lively NPCs across the city (ensuring plenty near Central Park right at spawn!)
    const targetCount = 52;
    const parkWps = city.waypoints.filter((w) => w.kind === 'park' || w.kind === 'plaza');

    for (let i = 0; i < targetCount; i++) {
      let role: NpcRole = 'civilian';
      if (i < 4) role = 'police';
      else if (i < 13) role = 'vip';
      else if (i < 21) role = 'tough';

      const arch = this.pickArchetype(role);
      // Put first ~14 characters right around the central park & adjacent sidewalks for instant action!
      let wp =
        i >= 4 && i < 20 && parkWps.length
          ? parkWps[Math.floor(Math.random() * parkWps.length)]
          : city.waypoints[Math.floor(Math.random() * city.waypoints.length)];

      // Keep police slightly farther at second 0
      if (role === 'police') {
        const far = city.waypoints.filter((w) => Math.hypot(w.x - wolfPos.x, w.z - wolfPos.z) > 28);
        wp = far[Math.floor(Math.random() * far.length)] || wp;
      }

      // Keep immediate spawn plaza clear so the 2 showcase victims stand out cleanly
      const ox = (Math.random() - 0.5) * 2.2;
      const oz = (Math.random() - 0.5) * 2.2;
      let sx = wp.x + ox;
      let sz = wp.z + oz;
      if (!city.isValidSpawn(sx, sz, 0.7) || Math.hypot(sx - wolfPos.x, sz - wolfPos.z) < 7.5) {
        const alt = city.waypoints.filter((w) => Math.hypot(w.x - wolfPos.x, w.z - wolfPos.z) > 9.5);
        const pick = alt[Math.floor(Math.random() * alt.length)] || wp;
        sx = pick.x;
        sz = pick.z;
        wp = pick;
      }
      this.spawnOne(arch, sx, sz, wp.id, city);
    }

    // Place 2 guaranteed inviting victims right ahead on the sunny boulevard with their backs turned!
    const showcase1 = this.manifest.characters.find((c) => c.id === 'man-business') || this.pickArchetype('civilian');
    const showcase2 = this.manifest.characters.find((c) => c.id === 'man-claus') || this.pickArchetype('vip');
    const sp1 = city.showcaseSpawns[0] ?? { x: wolfPos.x, z: wolfPos.z - 5, yaw: Math.PI };
    const sp2 = city.showcaseSpawns[1] ?? { x: wolfPos.x + 2.4, z: wolfPos.z - 6.5, yaw: Math.PI };
    const wp1 = this.findNearestWaypoint(sp1.x, sp1.z, city);
    const wp2 = this.findNearestWaypoint(sp2.x, sp2.z, city);

    const n1 = this.spawnOne(showcase1, sp1.x, sp1.z, wp1, city);
    n1.yaw = sp1.yaw;
    n1.root.rotation.y = sp1.yaw;
    n1.state = 'idle';
    n1.stateTimer = 14;
    this.playAnim(n1, 'IdlePhone', 0.01, 1.0);

    const n2 = this.spawnOne(showcase2, sp2.x, sp2.z, wp2, city);
    n2.yaw = sp2.yaw;
    n2.root.rotation.y = sp2.yaw;
    n2.state = 'idle';
    n2.stateTimer = 12;
    this.playAnim(n2, 'IdleLook', 0.01, 1.0);
  }

  public spawnArchetypeNear(archetypeId: string, city: City, wolfPos: THREE.Vector3): NpcEntity | null {
    const existing = this.npcs.find((n) => n.archetype.id === archetypeId && n.bittenCount === 0);
    if (existing) return existing;
    const arch = this.manifest.characters.find((c) => c.id === archetypeId);
    if (!arch) return null;
    const candidates = city.waypoints.filter((w) => {
      const d = Math.hypot(w.x - wolfPos.x, w.z - wolfPos.z);
      return d > 18 && d < 56;
    });
    const wp = candidates[Math.floor(Math.random() * candidates.length)] || city.waypoints[0];
    return this.spawnOne(arch, wp.x, wp.z, wp.id, city);
  }

  public spawnOne(arch: PersonArchetype, x: number, z: number, wpId: number, city: City): NpcEntity {
    const geom = this.geomById.get(arch.id);
    if (!geom) throw new Error(`Missing geometry for ${arch.id}`);

    const root = new THREE.Group();
    const rigClone = this.rigTemplate.clone(true);
    const bones: THREE.Bone[] = [];
    for (const bn of this.templateBoneNames) {
      const b = rigClone.getObjectByName(bn) as THREE.Bone | undefined;
      if (!b) throw new Error(`Missing bone ${bn} in cloned rig`);
      bones.push(b);
    }
    const skeleton = new THREE.Skeleton(bones, this.templateBoneInverses);
    const mesh = new THREE.SkinnedMesh(geom, this.sharedMat);
    mesh.bind(skeleton, new THREE.Matrix4());
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;

    root.add(rigClone, mesh);

    // Floating role/alert marker above head
    const markerMat = new THREE.MeshBasicMaterial({
      color: arch.role === 'vip' ? '#facc15' : arch.role === 'police' ? '#3b82f6' : '#f97316',
    });
    const marker = new THREE.Mesh(this.starGeo, markerMat);
    marker.position.y = 2.35;
    marker.visible = arch.role === 'vip';
    root.add(marker);

    // Tall vertical scent beacon (shown during Sniff for VIPs/contract/police)
    const beaconMat = new THREE.MeshBasicMaterial({
      color: arch.role === 'police' ? '#ef4444' : '#facc15',
      transparent: true,
      opacity: 0.28,
      side: THREE.DoubleSide,
      depthWrite: false,
      depthTest: false,
    });
    const beacon = new THREE.Mesh(this.beaconGeo, beaconMat);
    beacon.visible = false;
    beacon.renderOrder = 20;
    root.add(beacon);

    root.position.set(x, city.getGroundY(x, z), z);
    const yaw = Math.random() * Math.PI * 2;
    root.rotation.y = yaw;
    this.group.add(root);

    const mixer = new THREE.AnimationMixer(root);
    const actions = new Map<NpcAnimName, THREE.AnimationAction>();
    for (const [name, clip] of this.clips) {
      const act = mixer.clipAction(clip);
      const isOnce =
        name === 'Startled' ||
        name === 'BittenJump' ||
        name === 'PointAlert' ||
        name === 'ShooKick' ||
        name === 'FallDown' ||
        name === 'GetUp';
      if (isOnce) {
        act.setLoop(THREE.LoopOnce, 1);
        act.clampWhenFinished = true;
      } else {
        act.setLoop(THREE.LoopRepeat, Infinity);
      }
      actions.set(name, act);
    }

    const startIdle = Math.random() < 0.34;
    const npc: NpcEntity = {
      id: this.nextId++,
      archetype: arch,
      root,
      mixer,
      actions,
      activeAnim: 'Idle',
      state: startIdle ? 'idle' : 'walk',
      stateTimer: startIdle ? 2.5 + Math.random() * 5.0 : 4.0 + Math.random() * 6.0,
      yaw,
      speed: startIdle ? 0 : 1.7 + Math.random() * 0.6,
      waypointId: wpId,
      prevWaypointId: -1,
      bittenCooldown: 0,
      bittenCount: 0,
      suspicion: 0,
      kickCooldown: 0,
      kickHitDone: false,
      fleeAngle: yaw,
      fleeTimer: 0,
      stuckTimer: 0,
      lastX: x,
      lastZ: z,
      marker,
      beacon,
    };

    const initAnim: NpcAnimName = startIdle
      ? Math.random() < 0.45
        ? 'IdlePhone'
        : Math.random() < 0.5
        ? 'IdleLook'
        : 'Idle'
      : Math.random() < 0.5
      ? 'Walk'
      : 'WalkCasual';
    this.playAnim(npc, initAnim, 0.01, 0.9 + Math.random() * 0.2);
    // Offset initial animation phase so crowds never march in lockstep!
    mixer.update(Math.random() * 2.5);

    this.npcs.push(npc);
    return npc;
  }

  public clear(): void {
    for (const n of this.npcs) {
      this.group.remove(n.root);
      (n.marker.material as THREE.Material).dispose();
      (n.beacon.material as THREE.Material).dispose();
    }
    this.npcs.length = 0;
    this.civilianDeck.length = 0;
    this.vipDeck.length = 0;
    this.toughDeck.length = 0;
    this.policeDeck.length = 0;
  }

  private playAnim(npc: NpcEntity, name: NpcAnimName, fade = 0.18, speed = 1.0): void {
    const next = npc.actions.get(name);
    if (!next) return;
    if (npc.activeAnim === name && next.isRunning()) {
      next.setEffectiveTimeScale(speed);
      return;
    }
    const prev = npc.actions.get(npc.activeAnim);
    next.reset();
    next.setEffectiveTimeScale(speed);
    next.setEffectiveWeight(1);
    next.play();
    if (prev && prev !== next) {
      prev.crossFadeTo(next, fade, false);
    }
    npc.activeAnim = name;
  }

  /** Find nearest target within bite preview distance for the ground reticle. */
  public findBestBiteTarget(
    wolfPos: THREE.Vector3,
    wolfFwd: THREE.Vector3,
    maxDist = 3.6
  ): { npc: NpcEntity; fromBehind: boolean; dist: number } | null {
    let best: { npc: NpcEntity; fromBehind: boolean; dist: number; score: number } | null = null;
    for (const n of this.npcs) {
      if (n.bittenCooldown > 0 || n.state === 'bitten' || n.state === 'fall') continue;
      const dx = n.root.position.x - wolfPos.x;
      const dz = n.root.position.z - wolfPos.z;
      if (Math.abs(n.root.position.y - wolfPos.y) > 2.3) continue;
      const dist = Math.hypot(dx, dz);
      if (dist > maxDist || dist < 0.05) continue;
      const toNpcX = dx / dist;
      const toNpcZ = dz / dist;
      const inFront = toNpcX * wolfFwd.x + toNpcZ * wolfFwd.z;
      if (inFront < 0.22) continue;

      // NPC faces (+sin(yaw), +cos(yaw)), so butt points (-sin(yaw), -cos(yaw))
      // Wolf approaching from behind means toNpc aligns with NPC forward (dot > 0.15)
      const npcFwdX = Math.sin(n.yaw);
      const npcFwdZ = Math.cos(n.yaw);
      const behindDot = toNpcX * npcFwdX + toNpcZ * npcFwdZ;
      const fromBehind = behindDot > 0.08;
      const score = dist - (fromBehind ? 1.1 : 0) - inFront * 0.5;
      if (!best || score < best.score) {
        best = { npc: n, fromBehind, dist, score };
      }
    }
    return best;
  }

  /** Execute a bite strike; can bite 1 (or 2 tightly packed!) targets in one chomp! */
  public performBite(wolfPos: THREE.Vector3, wolfFwd: THREE.Vector3): BiteResult[] {
    const hits: BiteResult[] = [];
    for (const n of this.npcs) {
      if (n.bittenCooldown > 0 || n.state === 'bitten' || n.state === 'fall') continue;
      const dx = n.root.position.x - wolfPos.x;
      const dz = n.root.position.z - wolfPos.z;
      if (Math.abs(n.root.position.y - wolfPos.y) > 2.3) continue;
      const dist = Math.hypot(dx, dz);
      if (dist > 2.85) continue;
      const toNpcX = dist > 1e-4 ? dx / dist : wolfFwd.x;
      const toNpcZ = dist > 1e-4 ? dz / dist : wolfFwd.z;
      const inFront = toNpcX * wolfFwd.x + toNpcZ * wolfFwd.z;
      if (dist > 1.25 && inFront < 0.15) continue;

      const npcFwdX = Math.sin(n.yaw);
      const npcFwdZ = Math.cos(n.yaw);
      const behindDot = toNpcX * npcFwdX + toNpcZ * npcFwdZ;
      const fromBehind = behindDot > -0.05 || n.state === 'cower' || n.state === 'flee_panic';
      const wasRunning = n.speed > 4.2;
      const knockdown = fromBehind && wasRunning && Math.random() < 0.55;

      n.bittenCooldown = fromBehind ? 4.2 : 1.6;
      n.fleeAngle = Math.atan2(toNpcX, toNpcZ) + (Math.random() - 0.5) * 0.45;
      n.fleeTimer = 9.0 + Math.random() * 4.0;

      if (fromBehind) {
        n.bittenCount++;
        if (knockdown) {
          n.state = 'fall';
          n.stateTimer = 1.05;
          n.yaw = n.fleeAngle;
          this.playAnim(n, 'FallDown', 0.08, 1.05);
        } else {
          n.state = 'bitten';
          n.stateTimer = 0.94;
          this.playAnim(n, 'BittenJump', 0.05, 1.05);
        }
      } else {
        // Front graze: police/tough retaliate, civilians startle and bolt
        if (n.archetype.role === 'police' || n.archetype.role === 'tough') {
          n.yaw = Math.atan2(-toNpcX, -toNpcZ);
          n.state = 'kick';
          n.stateTimer = 0.72;
          n.kickHitDone = false;
          this.playAnim(n, 'ShooKick', 0.08, 1.05);
        } else {
          n.state = 'startled';
          n.stateTimer = 0.65;
          n.yaw = Math.atan2(-toNpcX, -toNpcZ);
          this.playAnim(n, 'Startled', 0.07, 1.15);
        }
      }

      const buttPos = n.root.position.clone();
      buttPos.x -= npcFwdX * 0.28;
      buttPos.z -= npcFwdZ * 0.28;

      const pool = !fromBehind
        ? BITE_PHRASES_FRONT
        : n.archetype.role === 'police'
        ? BITE_PHRASES_POLICE
        : n.archetype.role === 'vip'
        ? BITE_PHRASES_VIP
        : BITE_PHRASES_BUTT;
      const phrase = pool[Math.floor(Math.random() * pool.length)];

      hits.push({ npc: n, fromBehind, knockdown, buttPos, phrase });
      if (hits.length >= 2) break;
    }

    // Nearby civilians panic & nearby cops notice!
    if (hits.length > 0) {
      for (const other of this.npcs) {
        if (hits.some((h) => h.npc === other)) continue;
        const d = Math.hypot(other.root.position.x - wolfPos.x, other.root.position.z - wolfPos.z);
        if (d < 9.5 && other.state !== 'bitten' && other.state !== 'fall') {
          if (other.archetype.role === 'police') {
            other.suspicion = Math.min(1, other.suspicion + 0.85);
            if (other.state !== 'chase' && other.state !== 'alert' && other.state !== 'kick') {
              other.state = 'alert';
              other.stateTimer = 0.75;
              this.playAnim(other, 'PointAlert', 0.1, 1.1);
            }
          } else if (other.archetype.role !== 'tough' && Math.random() < 0.55) {
            other.state = 'startled';
            other.stateTimer = 0.65;
            other.fleeAngle = Math.atan2(other.root.position.x - wolfPos.x, other.root.position.z - wolfPos.z);
            other.fleeTimer = 5.5;
            this.playAnim(other, 'Startled', 0.1, 1.1);
          }
        }
      }
    }
    return hits;
  }

  /** Snarl cone intimidates/scares NPCs ahead and exposes their backs! */
  public applySnarl(wolfPos: THREE.Vector3, wolfFwd: THREE.Vector3): number {
    let scared = 0;
    for (const n of this.npcs) {
      const dx = n.root.position.x - wolfPos.x;
      const dz = n.root.position.z - wolfPos.z;
      if (Math.abs(n.root.position.y - wolfPos.y) > 2.8) continue;
      const d = Math.hypot(dx, dz);
      if (d > 9.5 || d < 0.1) continue;
      const dot = (dx / d) * wolfFwd.x + (dz / d) * wolfFwd.z;
      if (dot < 0.3) continue;
      if (n.state === 'bitten' || n.state === 'fall') continue;
      scared++;
      n.fleeAngle = Math.atan2(dx, dz);
      if (n.archetype.role === 'police') {
        // Staggers a chasing cop briefly!
        n.state = 'startled';
        n.stateTimer = 1.05;
        n.kickCooldown = 1.8;
        this.playAnim(n, 'Startled', 0.08, 0.9);
      } else {
        // Turns civilians away so their butt is wide open!
        n.yaw = n.fleeAngle;
        n.state = Math.random() < 0.55 ? 'cower' : 'startled';
        n.stateTimer = n.state === 'cower' ? 2.6 : 0.7;
        n.fleeTimer = 5.5;
        this.playAnim(n, n.state === 'cower' ? 'Cower' : 'Startled', 0.1, 1.1);
      }
    }
    return scared;
  }

  /** Mighty howl freezes & cowers nearby crowd and stuns police for 2.4s! */
  public applyHowl(wolfPos: THREE.Vector3): number {
    let affected = 0;
    for (const n of this.npcs) {
      if (Math.abs(n.root.position.y - wolfPos.y) > 4.5) continue;
      const d = Math.hypot(n.root.position.x - wolfPos.x, n.root.position.z - wolfPos.z);
      if (d > 20) continue;
      if (n.state === 'bitten' || n.state === 'fall') continue;
      affected++;
      if (n.archetype.role === 'police') {
        n.state = 'startled';
        n.stateTimer = 2.2;
        n.kickCooldown = 2.5;
        this.playAnim(n, 'Startled', 0.12, 0.65);
      } else {
        // Turn slightly away and cower in place — easy combo feast!
        n.yaw = Math.atan2(n.root.position.x - wolfPos.x, n.root.position.z - wolfPos.z) + (Math.random() - 0.5) * 0.5;
        n.state = 'cower';
        n.stateTimer = 3.8 + Math.random() * 1.4;
        this.playAnim(n, 'Cower', 0.15, 1.0);
      }
    }
    return affected;
  }

  public maintainPopulation(city: City, wolfPos: THREE.Vector3, wantedStars: number): void {
    // Desired police scales with wanted stars (4..11)
    const desiredPolice = Math.min(11, 4 + wantedStars * 2);
    const curPolice = this.npcs.filter((n) => n.archetype.role === 'police').length;
    if (curPolice < desiredPolice) {
      const arch = this.pickArchetype('police');
      const far = city.waypoints.filter((w) => {
        const d = Math.hypot(w.x - wolfPos.x, w.z - wolfPos.z);
        return d > 28 && d < 64;
      });
      const wp = far[Math.floor(Math.random() * far.length)] || city.waypoints[0];
      const cop = this.spawnOne(arch, wp.x, wp.z, wp.id, city);
      cop.suspicion = 0.7;
    }

    // Recycle very far already-bitten NPCs into brand-new archetypes from the 112-model deck!
    if (this.npcs.length > 50) {
      for (let i = this.npcs.length - 1; i >= 0; i--) {
        const n = this.npcs[i];
        if (n.bittenCount > 0 && n.state === 'walk') {
          const d = Math.hypot(n.root.position.x - wolfPos.x, n.root.position.z - wolfPos.z);
          if (d > 58) {
            this.removeNpc(i);
            const role: NpcRole = Math.random() < 0.22 ? 'vip' : Math.random() < 0.15 ? 'tough' : 'civilian';
            const arch = this.pickArchetype(role);
            const far = city.waypoints.filter((w) => Math.hypot(w.x - wolfPos.x, w.z - wolfPos.z) > 36);
            const wp = far[Math.floor(Math.random() * far.length)] || city.waypoints[0];
            this.spawnOne(arch, wp.x, wp.z, wp.id, city);
            break;
          }
        }
      }
    }
    // Trim extra cops once wanted drops to 0
    if (wantedStars === 0 && curPolice > 4) {
      const idx = this.npcs.findIndex(
        (n) => n.archetype.role === 'police' && n.state !== 'chase' && Math.hypot(n.root.position.x - wolfPos.x, n.root.position.z - wolfPos.z) > 55
      );
      if (idx >= 0) this.removeNpc(idx);
    }
  }

  private removeNpc(idx: number): void {
    const n = this.npcs[idx];
    this.group.remove(n.root);
    (n.marker.material as THREE.Material).dispose();
    (n.beacon.material as THREE.Material).dispose();
    this.npcs.splice(idx, 1);
  }

  private pickNextWaypoint(npc: NpcEntity, city: City): number {
    const cur = city.waypoints[npc.waypointId];
    if (!cur || cur.neighbors.length === 0) return Math.floor(Math.random() * city.waypoints.length);
    const opts = cur.neighbors.filter((id) => id !== npc.prevWaypointId);
    const list = opts.length > 0 ? opts : cur.neighbors;
    return list[Math.floor(Math.random() * list.length)];
  }

  public update(
    dt: number,
    city: City,
    wolfPos: THREE.Vector3,
    wantedStars: number,
    disguised: boolean,
    hiddenInBush: boolean,
    stealthMode: boolean,
    sniffActive: boolean,
    contractArchetypeId: string | undefined,
    contractRole: NpcRole | undefined,
    onPoliceAlert: () => void,
    onNpcKickWolf: (fromPos: THREE.Vector3, damage: number) => void
  ): void {
    this.time += dt;

    for (const n of this.npcs) {
      if (n.bittenCooldown > 0) n.bittenCooldown -= dt;
      if (n.kickCooldown > 0) n.kickCooldown -= dt;
      n.stateTimer -= dt;

      const dxW = wolfPos.x - n.root.position.x;
      const dzW = wolfPos.z - n.root.position.z;
      const distW = Math.hypot(dxW, dzW);
      const angleToWolf = Math.atan2(dxW, dzW);

      // Police detection logic
      if (n.archetype.role === 'police' && wantedStars > 0 && n.state !== 'bitten' && n.state !== 'fall' && n.state !== 'getup' && n.state !== 'startled') {
        const detectRange = hiddenInBush && disguised ? 2.2 : disguised ? 5.8 : stealthMode ? 11.0 : 19.0 + wantedStars * 2.5;
        if (distW < detectRange && city.hasLineOfSight(n.root.position.x, n.root.position.z, wolfPos.x, wolfPos.z, 0.2)) {
          n.suspicion = Math.min(1, n.suspicion + dt * (distW < 8 ? 2.2 : 0.95));
        } else {
          n.suspicion = Math.max(0, n.suspicion - dt * (disguised ? 0.85 : 0.32));
        }

        if (n.suspicion >= 0.98 && n.state !== 'chase' && n.state !== 'alert' && n.state !== 'kick') {
          n.state = 'alert';
          n.stateTimer = 0.65;
          n.yaw = angleToWolf;
          this.playAnim(n, 'PointAlert', 0.1, 1.2);
          onPoliceAlert();
        } else if (n.state === 'chase' && n.suspicion <= 0.05) {
          n.state = 'walk';
          n.waypointId = this.findNearestWaypoint(n.root.position.x, n.root.position.z, city);
        }
      } else if (wantedStars === 0 && n.archetype.role === 'police') {
        n.suspicion = Math.max(0, n.suspicion - dt);
        if (n.state === 'chase') {
          n.state = 'walk';
          n.waypointId = this.findNearestWaypoint(n.root.position.x, n.root.position.z, city);
        }
      }

      // State machine
      let moveSpeed = 0;
      let moveYaw = n.yaw;

      switch (n.state) {
        case 'idle': {
          if (n.stateTimer <= 0) {
            n.state = 'walk';
            n.stateTimer = 5 + Math.random() * 6;
            n.prevWaypointId = n.waypointId;
            n.waypointId = this.pickNextWaypoint(n, city);
          }
          break;
        }
        case 'walk': {
          const wp = city.waypoints[n.waypointId];
          const tx = wp.x - n.root.position.x;
          const tz = wp.z - n.root.position.z;
          const td = Math.hypot(tx, tz);
          if (td < 1.35) {
            if (Math.random() < 0.32) {
              n.state = 'idle';
              n.stateTimer = 2.0 + Math.random() * 4.2;
              const idleAnim: NpcAnimName = Math.random() < 0.45 ? 'IdlePhone' : Math.random() < 0.5 ? 'IdleLook' : 'Idle';
              this.playAnim(n, idleAnim, 0.25, 0.95);
              break;
            }
            n.prevWaypointId = n.waypointId;
            n.waypointId = this.pickNextWaypoint(n, city);
          }
          moveYaw = Math.atan2(tx, tz);
          const casual = n.id % 2 === 0;
          moveSpeed = (casual ? 1.55 : 2.05) * n.archetype.speed;
          this.playAnim(n, casual ? 'WalkCasual' : 'Walk', 0.22, moveSpeed / (casual ? 1.55 : 1.95));
          break;
        }
        case 'startled': {
          if (n.stateTimer <= 0) {
            if (n.archetype.role === 'police' && wantedStars > 0) {
              n.state = 'chase';
            } else {
              n.state = 'flee_panic';
              n.stateTimer = n.fleeTimer || 4.8;
              n.fleeAngle = Math.atan2(-dxW, -dzW) + (Math.random() - 0.5) * 0.4;
              this.playAnim(n, 'PanicRun', 0.14, 1.05);
            }
          }
          break;
        }
        case 'cower': {
          if (n.stateTimer <= 0) {
            n.state = 'flee_panic';
            n.stateTimer = 4.2;
            n.fleeAngle = Math.atan2(-dxW, -dzW) + (Math.random() - 0.5) * 0.6;
            this.playAnim(n, 'PanicRun', 0.18, 1.05);
          }
          break;
        }
        case 'bitten': {
          // Slight forward hop during mid-air butt-bite shock!
          if (n.stateTimer > 0.3 && n.stateTimer < 0.8) {
            moveSpeed = 1.8;
            moveYaw = n.yaw;
          }
          if (n.stateTimer <= 0) {
            if (n.archetype.role === 'police' || (n.archetype.role === 'tough' && Math.random() < 0.65)) {
              n.state = 'chase';
              n.stateTimer = n.archetype.role === 'tough' ? 6.5 : 18.0;
              n.suspicion = 1;
              this.playAnim(n, 'ChaseRun', 0.14, 1.05);
            } else {
              n.state = 'flee_clutch';
              n.stateTimer = 7.5 + Math.random() * 4.0;
              n.fleeAngle = Math.atan2(-dxW, -dzW) + (Math.random() - 0.5) * 0.5;
              this.playAnim(n, 'ClutchRun', 0.14, 1.1);
            }
          }
          break;
        }
        case 'fall': {
          if (n.stateTimer > 0.45) {
            moveSpeed = 2.6;
            moveYaw = n.fleeAngle;
          }
          if (n.stateTimer <= 0) {
            n.state = 'getup';
            n.stateTimer = 0.9;
            this.playAnim(n, 'GetUp', 0.15, 1.05);
          }
          break;
        }
        case 'getup': {
          if (n.stateTimer <= 0) {
            n.state = 'flee_clutch';
            n.stateTimer = 7.5;
            n.fleeAngle = Math.atan2(-dxW, -dzW);
            this.playAnim(n, 'ClutchRun', 0.16, 1.1);
          }
          break;
        }
        case 'flee_clutch':
        case 'flee_panic': {
          // Gently steer away from wolf if still close
          if (distW < 15) {
            const away = Math.atan2(-dxW, -dzW);
            let d = away - n.fleeAngle;
            while (d > Math.PI) d -= Math.PI * 2;
            while (d < -Math.PI) d += Math.PI * 2;
            n.fleeAngle += d * Math.min(1, dt * 2.2);
          }
          moveYaw = n.fleeAngle;
          const isClutch = n.state === 'flee_clutch';
          moveSpeed = (isClutch ? 4.9 : 5.6) * n.archetype.speed;
          this.playAnim(n, isClutch ? 'ClutchRun' : 'PanicRun', 0.18, isClutch ? 1.12 : 1.08);
          if (n.stateTimer <= 0 || distW > 38) {
            n.state = 'walk';
            n.waypointId = this.findNearestWaypoint(n.root.position.x, n.root.position.z, city);
          }
          break;
        }
        case 'alert': {
          moveYaw = angleToWolf;
          if (n.stateTimer <= 0) {
            n.state = 'chase';
            n.stateTimer = 18;
            this.playAnim(n, 'ChaseRun', 0.12, 1.05);
          }
          break;
        }
        case 'chase': {
          if (n.archetype.role === 'tough' && (n.stateTimer <= 0 || distW > 18)) {
            n.state = 'walk';
            n.waypointId = this.findNearestWaypoint(n.root.position.x, n.root.position.z, city);
            break;
          }
          moveYaw = angleToWolf;
          moveSpeed = (n.archetype.role === 'police' ? 5.6 + wantedStars * 0.42 : 4.8) * n.archetype.speed;
          this.playAnim(n, 'ChaseRun', 0.14, moveSpeed / 5.2);
          if (distW < 1.65 && n.kickCooldown <= 0) {
            n.state = 'kick';
            n.stateTimer = 0.68;
            n.kickCooldown = 1.45;
            n.kickHitDone = false;
            this.playAnim(n, 'ShooKick', 0.08, 1.15);
          }
          break;
        }
        case 'kick': {
          moveYaw = angleToWolf;
          if (!n.kickHitDone && n.stateTimer <= 0.36) {
            n.kickHitDone = true;
            if (distW < 2.05) {
              const dmg = n.archetype.id === 'man-officer-swat' ? 28 : n.archetype.role === 'police' ? 20 : 14;
              onNpcKickWolf(n.root.position, dmg);
            }
          }
          if (n.stateTimer <= 0) {
            n.state = n.archetype.role === 'police' && wantedStars > 0 ? 'chase' : 'walk';
            if (n.state === 'walk') n.waypointId = this.findNearestWaypoint(n.root.position.x, n.root.position.z, city);
          }
          break;
        }
      }

      // Smooth turn
      let yd = moveYaw - n.yaw;
      while (yd > Math.PI) yd -= Math.PI * 2;
      while (yd < -Math.PI) yd += Math.PI * 2;
      n.yaw += yd * Math.min(1, dt * 8.5);
      n.speed = moveSpeed;

      if (moveSpeed > 0.01) {
        n.root.position.x += Math.sin(n.yaw) * moveSpeed * dt;
        n.root.position.z += Math.cos(n.yaw) * moveSpeed * dt;
        const collided = city.resolveCollision(n.root.position, 0.42, true);
        if (collided) {
          if (n.state === 'flee_clutch' || n.state === 'flee_panic') {
            n.fleeAngle += (n.id % 2 === 0 ? 1 : -1) * 1.15;
          } else if (n.state === 'walk') {
            n.waypointId = this.pickNextWaypoint(n, city);
          } else if (n.state === 'chase') {
            // Slide around building corner
            n.yaw += (n.id % 2 === 0 ? 1 : -1) * 1.1;
          }
        }
      }

      // Anti-stuck check
      n.stuckTimer += dt;
      if (n.stuckTimer > 1.8) {
        n.stuckTimer = 0;
        const moved = Math.hypot(n.root.position.x - n.lastX, n.root.position.z - n.lastZ);
        if (moved < 0.25 && (n.state === 'walk' || n.state === 'flee_clutch' || n.state === 'flee_panic')) {
          n.fleeAngle += Math.PI * 0.7;
          n.waypointId = this.pickNextWaypoint(n, city);
        }
        n.lastX = n.root.position.x;
        n.lastZ = n.root.position.z;
      }

      const gy = city.getGroundY(n.root.position.x, n.root.position.z);
      n.root.position.y += (gy - n.root.position.y) * Math.min(1, dt * 14);
      n.root.rotation.y = n.yaw;

      // Update floating marker & sniff beacon
      const isContractMatch =
        (contractArchetypeId && n.archetype.id === contractArchetypeId && n.bittenCount === 0) ||
        (contractRole && n.archetype.role === contractRole && n.bittenCount === 0);
      const isAlertCop = n.archetype.role === 'police' && (n.state === 'chase' || n.state === 'alert' || n.suspicion > 0.25);

      if (isContractMatch) {
        n.marker.visible = true;
        (n.marker.material as THREE.MeshBasicMaterial).color.set('#22c55e');
        n.marker.scale.setScalar(1.3 + Math.sin(this.time * 7) * 0.2);
      } else if (isAlertCop) {
        n.marker.visible = true;
        (n.marker.material as THREE.MeshBasicMaterial).color.set(n.state === 'chase' || n.state === 'alert' ? '#ef4444' : '#facc15');
        n.marker.scale.setScalar(1.15);
      } else if (n.archetype.role === 'vip' && n.bittenCount === 0) {
        n.marker.visible = true;
        (n.marker.material as THREE.MeshBasicMaterial).color.set('#facc15');
        n.marker.scale.setScalar(0.95);
      } else {
        n.marker.visible = false;
      }
      if (n.marker.visible) {
        n.marker.position.y = 2.3 + Math.sin(this.time * 4.5 + n.id) * 0.14;
        n.marker.rotation.y += dt * 3.0;
      }

      // Sniff pulse reveals glowing through-wall beacons for VIPs, contract targets & nearby police!
      const showBeacon =
        sniffActive &&
        (isContractMatch || (n.archetype.role === 'vip' && n.bittenCount === 0) || (n.archetype.role === 'police' && distW < 45));
      n.beacon.visible = !!showBeacon;
      if (showBeacon) {
        const bm = n.beacon.material as THREE.MeshBasicMaterial;
        bm.color.set(isContractMatch ? '#22c55e' : n.archetype.role === 'police' ? '#ef4444' : '#facc15');
        bm.opacity = 0.22 + Math.sin(this.time * 6 + n.id) * 0.08;
      }

      // Skip bone skinning updates for very distant off-action NPCs only? Keep up to 70m crisp, throttle beyond
      if (distW < 72 || n.id % 2 === Math.floor(this.time * 30) % 2) {
        n.mixer.update(distW < 72 ? dt : dt * 2);
      }
    }
  }

  private findNearestWaypoint(x: number, z: number, city: City): number {
    let best = 0;
    let bd = Infinity;
    for (const w of city.waypoints) {
      const d = (w.x - x) ** 2 + (w.z - z) ** 2;
      if (d < bd) { bd = d; best = w.id; }
    }
    return best;
  }
}
