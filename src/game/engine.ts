import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  ALL_WOLF_ANIMS,
  BiteEvent,
  Contract,
  GameMode,
  GamePhase,
  HudSnapshot,
  NpcAnimName,
  PeopleManifest,
  WolfAnimName,
  WORLD_HALF,
} from './types';
import { SoundEngine } from './audio';
import { createSkyEnv } from './textures';
import { City, CityKitManifest } from './city';
import { BITE_CD, HOWL_CD, SNARL_CD, SNIFF_CD, WolfController } from './wolf';
import { NpcManager } from './npcs';
import { FxManager } from './fx';

interface Pickup {
  mesh: THREE.Group;
  x: number;
  z: number;
  kind: 'steak' | 'star';
  life: number;
}

export interface EngineCallbacks {
  onLoadProgress: (pct: number, text: string) => void;
  onHudUpdate: (snap: HudSnapshot) => void;
  onToast: (text: string, variant?: 'gold' | 'green' | 'red' | 'info') => void;
}

const BEST_KEY = 'gaf_best_score_v1';
const UNIQUE_KEY = 'gaf_unique_bitten_v1';

export class GameEngine {
  private readonly canvas: HTMLCanvasElement;
  private readonly minimapCanvas: HTMLCanvasElement;
  private readonly minimapCtx: CanvasRenderingContext2D;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly sun: THREE.DirectionalLight;
  private readonly fx: FxManager;
  public readonly sound = new SoundEngine();
  private readonly cb: EngineCallbacks;

  private city!: City;
  private wolf!: WolfController;
  private npcs!: NpcManager;
  private pickups: Pickup[] = [];

  private phase: GamePhase = 'loading';
  private mode: GameMode = 'sandbox';
  private score = 0;
  private bestScore = 0;
  private bites = 0;
  private buttBites = 0;
  private stealthBites = 0;
  private vipBites = 0;
  private combo = 0;
  private maxCombo = 0;
  private comboTimer = 0;
  private readonly comboWindow = 5.2;
  private wanted = 0; // 0..5
  private timeLeft = 120;
  private uniqueBitten = new Set<string>();
  private contract: Contract | null = null;
  private contractId = 1;

  // Camera state (yaw = behind wolf looking forward)
  private camYaw = Math.PI; // looking toward -Z (facing fountain!)
  private camPitch = 0.28;
  private camDist = 6.2;
  private readonly camLookAt = new THREE.Vector3();
  private shake = 0;
  private hitStop = 0;
  private damageVignette = 0;
  private titleAngle = 0;
  private cameraOverride: { pos: THREE.Vector3; look: THREE.Vector3 } | null = null;

  // Input state
  private keys = new Set<string>();
  private stealthToggle = false;
  private dragging = false;
  private dragMoved = false;
  private lastMouseX = 0;
  private lastMouseY = 0;
  private pointerLocked = false;
  private touchMove = { x: 0, z: 0 };

  private lastTime = 0;
  private hudAccum = 0;
  private popAccum = 0;
  private rafId = 0;
  private width = 1280;
  private height = 720;

  constructor(
    canvas: HTMLCanvasElement,
    minimapCanvas: HTMLCanvasElement,
    popupContainer: HTMLElement,
    cb: EngineCallbacks
  ) {
    this.canvas = canvas;
    this.minimapCanvas = minimapCanvas;
    this.minimapCtx = minimapCanvas.getContext('2d')!;
    this.cb = cb;

    this.bestScore = Number(localStorage.getItem(BEST_KEY) || '0') || 0;
    try {
      const saved = JSON.parse(localStorage.getItem(UNIQUE_KEY) || '[]');
      if (Array.isArray(saved)) saved.forEach((s) => typeof s === 'string' && this.uniqueBitten.add(s));
    } catch {
      // ignore
    }

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#b8dcfa');
    this.scene.fog = new THREE.Fog('#c8e4fb', 120, 295);
    this.scene.environment = createSkyEnv(this.renderer);

    this.camera = new THREE.PerspectiveCamera(56, 16 / 9, 0.15, 760);

    // Warm crisp golden-afternoon sunlit lighting!
    const hemi = new THREE.HemisphereLight('#d9eeff', '#8f7d63', 0.96);
    this.scene.add(hemi);

    this.sun = new THREE.DirectionalLight('#fff2d6', 2.35);
    this.sun.position.set(28, 38, 26);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.camera.near = 4;
    this.sun.shadow.camera.far = 170;
    const sc = 44;
    this.sun.shadow.camera.left = -sc;
    this.sun.shadow.camera.right = sc;
    this.sun.shadow.camera.top = sc;
    this.sun.shadow.camera.bottom = -sc;
    this.sun.shadow.bias = -0.0005;
    this.sun.shadow.normalBias = 0.03;
    this.scene.add(this.sun);
    this.scene.add(this.sun.target);

    // Subtle cool rim fill from opposite side so wolf fur reads crisply even in shade
    const rim = new THREE.DirectionalLight('#9cc9ff', 0.55);
    rim.position.set(-22, 14, -26);
    this.scene.add(rim);

    this.fx = new FxManager(popupContainer);
    this.scene.add(this.fx.group);

    this.handleResize();
    window.addEventListener('resize', this.handleResize);
    this.bindInput();
  }

  public async init(): Promise<void> {
    this.cb.onLoadProgress(3, 'Загружаем 3D-город, волка и горожан…');
    const loader = new GLTFLoader();

    let cityLoaded = 0;
    let wolfLoaded = 0;
    let peopleLoaded = 0;
    const report = () => {
      const pct = Math.min(96, 4 + cityLoaded * 0.16 + wolfLoaded * 0.52 + peopleLoaded * 0.24);
      const label =
        cityLoaded < 100
          ? `Загружаем 3D-город (${Math.round(cityLoaded)}%)…`
          : wolfLoaded < 100
          ? `Загружаем волка и все текстуры (${Math.round(wolfLoaded)}%)…`
          : `Загружаем 112 моделей горожан и анимации (${Math.round(peopleLoaded)}%)…`;
      this.cb.onLoadProgress(pct, label);
    };

    const [kitManifest, cityGltf, manifest, wolfGltf, peopleGltf] = await Promise.all([
      fetch('./models/city_kit.json').then((r) => r.json() as Promise<CityKitManifest>),
      loader.loadAsync('./models/city_kit.glb', (ev) => {
        if (ev.total > 0) cityLoaded = (ev.loaded / ev.total) * 100;
        else cityLoaded = Math.min(95, cityLoaded + 6);
        report();
      }),
      fetch('./models/people_manifest.json').then((r) => r.json() as Promise<PeopleManifest>),
      loader.loadAsync('./models/wolf.glb', (ev) => {
        if (ev.total > 0) wolfLoaded = (ev.loaded / ev.total) * 100;
        else wolfLoaded = Math.min(95, wolfLoaded + 4);
        report();
      }),
      loader.loadAsync('./models/people.glb', (ev) => {
        if (ev.total > 0) peopleLoaded = (ev.loaded / ev.total) * 100;
        else peopleLoaded = Math.min(95, peopleLoaded + 5);
        report();
      }),
    ]);

    this.cb.onLoadProgress(97, 'Собираем город, машины и анимации…');
    this.city = new City({ gltf: cityGltf, manifest: kitManifest });
    this.scene.add(this.city.group);

    const ws = this.city.wolfSpawn;
    const wy = this.city.getGroundY(ws.x, ws.z);
    this.wolf = new WolfController(wolfGltf, this.renderer);
    this.scene.add(this.wolf.root);
    this.wolf.reset(ws.x, ws.z, ws.yaw, wy);
    this.camYaw = ws.yaw;
    this.camLookAt.set(ws.x, wy + 0.9, ws.z);

    this.npcs = new NpcManager(peopleGltf, manifest);
    this.scene.add(this.npcs.group);
    this.npcs.spawnInitialCrowd(this.city, this.wolf.root.position);

    // Expose a clean debug/inspection hook for automated verification
    (window as unknown as Record<string, unknown>).__gaf = {
      getState: () => this.buildSnapshot(),
      setWolfAnim: (name: WolfAnimName) => this.wolf.forceAnim(name),
      setWolfPos: (x: number, z: number, yaw: number) => {
        this.wolf.root.position.set(x, this.city.getGroundY(x, z), z);
        this.wolf.yaw = yaw;
        this.wolf.model.rotation.set(0, yaw, 0);
      },
      setCamera: (px: number, py: number, pz: number, lx: number, ly: number, lz: number) => {
        this.cameraOverride = { pos: new THREE.Vector3(px, py, pz), look: new THREE.Vector3(lx, ly, lz) };
      },
      clearCamera: () => { this.cameraOverride = null; },
      start: (mode: GameMode = 'sandbox') => this.startGame(mode),
      bite: () => this.wolf.triggerBite(),
      howl: () => this.wolf.triggerHowl(),
      snarl: () => this.wolf.triggerSnarl(),
      sniff: () => this.wolf.triggerSniff(),
      sit: () => this.wolf.toggleSit(),
      lie: () => this.wolf.toggleLie(),
      spawnLineup: (anim: NpcAnimName, animTime = 0.35) => {
        this.npcs.clear();
        const ids = ['man-business', 'woman-casual', 'man-claus', 'man-police', 'man-superhero', 'man-pirate', 'woman-tennis', 'man-diving'];
        ids.forEach((id, i) => {
          const arch = manifest.characters.find((c) => c.id === id);
          if (!arch) return;
          const x = ws.x + (i - 3.5) * 1.45;
          const z = ws.z - 2.0;
          const n = this.npcs.spawnOne(arch, x, z, 0, this.city);
          n.yaw = 0; // facing +Z toward camera
          n.root.rotation.y = 0;
          n.state = 'idle';
          n.stateTimer = 9999;
          const act = n.actions.get(anim);
          if (act) {
            n.mixer.stopAllAction();
            act.reset();
            act.time = animTime;
            act.setEffectiveWeight(1);
            act.setEffectiveTimeScale(0);
            act.play();
            n.mixer.update(0.001);
          }
        });
      },
      listWolfAnims: () => ALL_WOLF_ANIMS,
      getArchetypeCount: () => manifest.characters.length,
    };

    this.phase = 'title';
    this.cb.onLoadProgress(100, 'Готово!');
    this.emitHud();

    this.lastTime = performance.now();
    this.rafId = requestAnimationFrame(this.loop);
  }

  public startGame(mode: GameMode): void {
    this.sound.unlock();
    this.mode = mode;
    this.phase = 'playing';
    this.score = 0;
    this.bites = 0;
    this.buttBites = 0;
    this.stealthBites = 0;
    this.vipBites = 0;
    this.combo = 0;
    this.maxCombo = 0;
    this.comboTimer = 0;
    this.wanted = 0;
    this.timeLeft = 120;
    this.stealthToggle = false;
    this.shake = 0;
    this.hitStop = 0;
    this.cameraOverride = null;
    this.fx.clearPopups();
    this.clearPickups();
    for (const h of this.city.hydrants) h.used = false;

    const ws = this.city.wolfSpawn;
    const wy = this.city.getGroundY(ws.x, ws.z);
    this.wolf.reset(ws.x, ws.z, ws.yaw, wy);
    this.camYaw = ws.yaw;
    this.camPitch = 0.27;
    this.camDist = 6.2;
    this.camLookAt.set(ws.x, wy + 1.0, ws.z);

    this.npcs.spawnInitialCrowd(this.city, this.wolf.root.position);
    this.nextContract();
    this.emitHud();
    this.cb.onToast('Подкрадывайся сзади и жми ПРОБЕЛ — кусай за жопу!', 'info');
  }

  public togglePause(): void {
    if (this.phase === 'playing') {
      this.phase = 'paused';
      if (document.pointerLockElement) document.exitPointerLock();
      this.emitHud();
    } else if (this.phase === 'paused') {
      this.phase = 'playing';
      this.lastTime = performance.now();
      this.emitHud();
    }
  }

  public setMuted(m: boolean): void {
    this.sound.unlock();
    this.sound.setMuted(m);
    this.emitHud();
  }

  public requestPointerLock(): void {
    this.sound.unlock();
    if (this.pointerLocked) {
      document.exitPointerLock?.();
    } else {
      this.canvas.requestPointerLock?.();
    }
  }

  public triggerAction(kind: 'bite' | 'snarl' | 'howl' | 'sniff' | 'sit' | 'lie' | 'stealth'): void {
    this.sound.unlock();
    if (this.phase !== 'playing') return;
    if (kind === 'bite') this.wolf.triggerBite();
    else if (kind === 'snarl') {
      if (this.wolf.triggerSnarl()) this.sound.playSnarl();
    } else if (kind === 'howl') {
      if (this.wolf.triggerHowl()) this.sound.playHowl();
    } else if (kind === 'sniff') {
      if (this.wolf.triggerSniff()) this.sound.playSniff();
    } else if (kind === 'sit') {
      this.wolf.toggleSit();
    } else if (kind === 'lie') {
      this.wolf.toggleLie();
    } else if (kind === 'stealth') {
      this.stealthToggle = !this.stealthToggle;
    }
    this.emitHud();
  }

  public setTouchMove(x: number, z: number): void {
    this.touchMove.x = x;
    this.touchMove.z = z;
  }

  public getUniqueBittenIds(): string[] {
    return Array.from(this.uniqueBitten);
  }

  public getManifest(): PeopleManifest | null {
    return this.npcs?.manifest ?? null;
  }

  public getSeenAnims(): WolfAnimName[] {
    return Array.from(this.wolf?.seenAnims ?? []);
  }

  private nextContract(): void {
    const roll = this.contractId === 1 ? 0 : Math.random();
    let c: Contract;
    if (this.contractId === 1) {
      c = {
        id: this.contractId++,
        title: 'Разогрев: укуси 3 прохожих за жопу',
        targetType: 'any',
        need: 3,
        have: 0,
        reward: 350,
        bonusTime: 10,
      };
    } else if (roll < 0.35) {
      // Pick a hilarious VIP character and guarantee they exist on the map!
      const vips = this.npcs.manifest.characters.filter((ch) => ch.role === 'vip');
      const pick = vips[Math.floor(Math.random() * vips.length)];
      this.npcs.spawnArchetypeNear(pick.id, this.city, this.wolf.root.position);
      c = {
        id: this.contractId++,
        title: `VIP-цель: укуси — ${pick.label}! (жми Q для нюха)`,
        targetType: 'archetype',
        archetypeId: pick.id,
        archetypeLabel: pick.label,
        need: 1,
        have: 0,
        reward: 800,
        bonusTime: 14,
      };
    } else if (roll < 0.58) {
      c = {
        id: this.contractId++,
        title: 'Тихий хищник: 2 скрытных куся (V / Alt)',
        targetType: 'stealth',
        need: 2,
        have: 0,
        reward: 650,
        bonusTime: 12,
      };
    } else if (roll < 0.78) {
      c = {
        id: this.contractId++,
        title: 'Дерзость: укуси 2 полицейских за жопу!',
        targetType: 'role',
        role: 'police',
        need: 2,
        have: 0,
        reward: 900,
        bonusTime: 15,
      };
    } else {
      c = {
        id: this.contractId++,
        title: 'Золотой час: укуси 2 редких VIP-персонажей',
        targetType: 'role',
        role: 'vip',
        need: 2,
        have: 0,
        reward: 750,
        bonusTime: 12,
      };
    }
    this.contract = c;
  }

  private checkContract(ev: BiteEvent): void {
    if (!this.contract || !ev.fromBehind) return;
    const c = this.contract;
    let match = false;
    if (c.targetType === 'any') match = true;
    else if (c.targetType === 'stealth' && ev.stealth) match = true;
    else if (c.targetType === 'role' && ev.archetype.role === c.role) match = true;
    else if (c.targetType === 'archetype' && ev.archetype.id === c.archetypeId) match = true;

    if (match) {
      c.have++;
      if (c.have >= c.need) {
        this.score += c.reward;
        if (this.mode === 'timed') this.timeLeft += c.bonusTime;
        this.wolf.heal(25);
        this.sound.playContractDone();
        this.cb.onToast(
          `Контракт выполнен! +${c.reward}${this.mode === 'timed' ? ` · +${c.bonusTime}с` : ' · +25 HP'}`,
          'green'
        );
        this.fx.spawnPopup(
          this.wolf.root.position.clone().add(new THREE.Vector3(0, 2.0, 0)),
          `КОНТРАКТ +${c.reward}!`,
          '+25 HP',
          'vip'
        );
        this.nextContract();
      }
    }
  }

  private spawnPickup(x: number, z: number, kind: 'steak' | 'star'): void {
    const g = new THREE.Group();
    if (kind === 'steak') {
      const meat = new THREE.Mesh(
        new THREE.CylinderGeometry(0.32, 0.34, 0.14, 10),
        new THREE.MeshStandardMaterial({ color: '#dc2626', emissive: '#7f1d1d', emissiveIntensity: 0.4, roughness: 0.4 })
      );
      meat.scale.set(1.25, 1, 0.85);
      const bone = new THREE.Mesh(
        new THREE.CylinderGeometry(0.08, 0.08, 0.18, 8),
        new THREE.MeshStandardMaterial({ color: '#fef9c3', roughness: 0.5 })
      );
      bone.position.set(0.14, 0, 0);
      g.add(meat, bone);
    } else {
      const st = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.32, 0),
        new THREE.MeshStandardMaterial({ color: '#facc15', emissive: '#ca8a04', emissiveIntensity: 0.7, roughness: 0.2, metalness: 0.6 })
      );
      g.add(st);
    }
    const gy = this.city.getGroundY(x, z);
    g.position.set(x, gy + 0.55, z);
    this.scene.add(g);
    this.pickups.push({ mesh: g, x, z, kind, life: 18 });
  }

  private clearPickups(): void {
    for (const p of this.pickups) this.scene.remove(p.mesh);
    this.pickups.length = 0;
  }

  private handleResize = (): void => {
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.renderer.setSize(this.width, this.height, false);
    this.camera.aspect = this.width / Math.max(1, this.height);
    this.camera.updateProjectionMatrix();
  };

  private bindInput(): void {
    window.addEventListener('keydown', (e) => {
      const code = e.code;
      if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(code)) {
        e.preventDefault();
      }
      if (!this.keys.has(code)) {
        if (code === 'Escape' || code === 'KeyP') {
          if (this.phase === 'playing' || this.phase === 'paused') this.togglePause();
        } else if (code === 'KeyM') {
          this.setMuted(!this.sound.muted);
        } else if (this.phase === 'playing') {
          if (code === 'Space') this.triggerAction('bite');
          else if (code === 'KeyR') this.triggerAction('snarl');
          else if (code === 'KeyE' || code === 'Digit3') this.triggerAction('howl');
          else if (code === 'KeyQ' || code === 'KeyF') this.triggerAction('sniff');
          else if (code === 'KeyC' || code === 'Digit1') this.triggerAction('sit');
          else if (code === 'KeyX' || code === 'Digit2') this.triggerAction('lie');
          else if (code === 'KeyV') this.stealthToggle = !this.stealthToggle;
        }
      }
      this.keys.add(code);
    });

    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.code);
    });

    window.addEventListener('blur', () => {
      this.keys.clear();
      this.dragging = false;
    });

    this.canvas.addEventListener('mousedown', (e) => {
      this.sound.unlock();
      if (this.phase !== 'playing') return;
      if (this.pointerLocked) {
        if (e.button === 0) this.triggerAction('bite');
        else if (e.button === 2) this.triggerAction('snarl');
        return;
      }
      this.dragging = true;
      this.dragMoved = false;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;
    });

    window.addEventListener('mousemove', (e) => {
      if (this.phase !== 'playing') return;
      if (this.pointerLocked) {
        this.camYaw -= e.movementX * 0.0032;
        this.camPitch = THREE.MathUtils.clamp(this.camPitch + e.movementY * 0.0024, 0.06, 0.92);
        return;
      }
      if (!this.dragging) return;
      const dx = e.clientX - this.lastMouseX;
      const dy = e.clientY - this.lastMouseY;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;
      if (Math.hypot(dx, dy) > 3) this.dragMoved = true;
      this.camYaw -= dx * 0.0052;
      this.camPitch = THREE.MathUtils.clamp(this.camPitch + dy * 0.004, 0.06, 0.92);
    });

    window.addEventListener('mouseup', (e) => {
      if (this.dragging && !this.dragMoved && this.phase === 'playing') {
        if (e.button === 0) this.triggerAction('bite');
        else if (e.button === 2) this.triggerAction('snarl');
      }
      this.dragging = false;
    });

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    this.canvas.addEventListener('wheel', (e) => {
      if (this.phase !== 'playing') return;
      this.camDist = THREE.MathUtils.clamp(this.camDist + e.deltaY * 0.004, 3.6, 12.5);
    }, { passive: true });

    document.addEventListener('pointerlockchange', () => {
      this.pointerLocked = document.pointerLockElement === this.canvas;
      this.emitHud();
    });
  }

  private renderFrame(): void {
    this.city?.syncSky(this.camera.position);
    this.renderer.render(this.scene, this.camera);
  }

  private loop = (now: number): void => {
    this.rafId = requestAnimationFrame(this.loop);
    const rawDt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
    this.lastTime = now;

    if (this.phase === 'paused') {
      this.renderFrame();
      return;
    }

    if (this.hitStop > 0) {
      this.hitStop -= rawDt;
      this.updateCamera(rawDt);
      this.renderFrame();
      return;
    }

    const dt = rawDt;

    if (this.phase === 'title') {
      this.titleAngle += dt * 0.22;
      this.wolf.updateIdleShowcase(dt);
      this.city.update(dt, this.wolf.root.position, () => {});
      this.npcs.update(dt, this.city, this.wolf.root.position, 0, true, false, false, false, undefined, undefined, () => {}, () => {});
      this.fx.update(dt, this.camera, this.width, this.height);
      // Hero scenic orbit around the wolf in Central Park
      const wp = this.wolf.root.position;
      const cx = wp.x + Math.sin(this.titleAngle - 0.6) * 3.8;
      const cz = wp.z + Math.cos(this.titleAngle - 0.6) * 3.8;
      const cy = Math.max(this.city.getGroundY(cx, cz) + 0.9, wp.y + 1.5);
      this.camera.position.set(cx, cy, cz);
      this.camera.lookAt(wp.x, wp.y + 0.72, wp.z - 0.35);
      if (this.cameraOverride) {
        this.camera.position.copy(this.cameraOverride.pos);
        this.camera.lookAt(this.cameraOverride.look);
      }
      this.renderFrame();
      return;
    }

    if (this.phase === 'gameover') {
      this.city.update(dt, this.wolf.root.position, () => {});
      this.wolf.updateIdleShowcase(dt);
      this.fx.update(dt, this.camera, this.width, this.height);
      this.renderFrame();
      return;
    }

    // === PLAYING ===
    this.stepGameplay(dt);
    this.updateCamera(dt);
    this.updateSun();
    this.fx.update(dt, this.camera, this.width, this.height);
    this.renderFrame();

    this.hudAccum += dt;
    if (this.hudAccum >= 0.08) {
      this.hudAccum = 0;
      this.emitHud();
      this.drawMinimap();
    }
  };

  private stepGameplay(dt: number): void {
    // Mode timer
    if (this.mode === 'timed') {
      this.timeLeft = Math.max(0, this.timeLeft - dt);
      if (this.timeLeft <= 0) {
        this.endGame();
        return;
      }
    }

    // Combo decay
    if (this.combo > 0) {
      this.comboTimer -= dt;
      if (this.comboTimer <= 0) {
        this.combo = 0;
        this.comboTimer = 0;
      }
    }

    // Wanted decay (much faster when sitting/lying or hidden in a bush!)
    const activeChasers = this.npcs.npcs.filter((n) => n.archetype.role === 'police' && n.state === 'chase').length;
    if (this.wanted > 0 && activeChasers === 0) {
      const rate = this.wolf.posture === 'lie' && this.wolf.hiddenInBush
        ? 0.55
        : this.wolf.disguised
        ? 0.24
        : 0.075;
      this.wanted = Math.max(0, this.wanted - dt * rate);
    } else if (this.wanted > 0 && this.wolf.posture === 'lie' && this.wolf.hiddenInBush) {
      this.wanted = Math.max(0, this.wanted - dt * 0.14);
    }

    // Gather directional input relative to camera yaw
    let fwd = 0;
    let right = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) fwd += 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) fwd -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) right += 1;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) right -= 1;
    if (Math.abs(this.touchMove.x) > 0.05 || Math.abs(this.touchMove.z) > 0.05) {
      right += this.touchMove.x;
      fwd -= this.touchMove.z;
    }

    // Camera forward vector on XZ (camYaw = direction camera looks)
    const fx = Math.sin(this.camYaw);
    const fz = Math.cos(this.camYaw);
    const rx = -fz;
    const rz = fx;
    let moveX = fx * fwd + rx * right;
    let moveZ = fz * fwd + rz * right;
    const mlen = Math.hypot(moveX, moveZ);
    if (mlen > 1) { moveX /= mlen; moveZ /= mlen; }

    // Gentle auto-orbit behind wolf when strafing with A/D (if player isn't actively dragging mouse / pointer-locked)
    if (!this.dragging && !this.pointerLocked && Math.abs(right) > 0.1 && fwd >= 0) {
      this.camYaw -= right * dt * 1.15;
    }

    const sprint = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    const stealth = this.stealthToggle || this.keys.has('AltLeft') || this.keys.has('AltRight') || this.keys.has('ControlLeft');
    if (sprint) this.stealthToggle = false;

    this.wolf.update(dt, { moveX, moveZ, sprint, stealth }, this.city, {
      onBiteHitFrame: (origin, forward, isStealth) => this.resolveBite(origin, forward, isStealth),
      onSnarlPulse: (origin, forward) => {
        this.fx.spawnRing(origin.clone().add(new THREE.Vector3(forward.x * 2, 0.25, forward.z * 2)), '#ef4444', 5.5, 0.45);
        const scared = this.npcs.applySnarl(origin, forward);
        this.shake = Math.max(this.shake, 0.16);
        if (scared > 0) {
          this.score += scared * 15;
          this.fx.spawnPopup(origin.clone().add(new THREE.Vector3(0, 1.5, 0)), `РРРР! (${scared})`, 'Испуганы!', 'info');
        }
      },
      onHowlPulse: (origin) => {
        this.fx.spawnRing(origin.clone().add(new THREE.Vector3(0, 0.25, 0)), '#60a5fa', 19.0, 1.15);
        this.fx.spawnRing(origin.clone().add(new THREE.Vector3(0, 0.35, 0)), '#fde047', 12.0, 0.85);
        const cnt = this.npcs.applyHowl(origin);
        this.shake = Math.max(this.shake, 0.28);
        this.cb.onToast(`АУУУ! Замерло горожан: ${cnt} — самое время кусать!`, 'info');
      },
      onSniffPulse: (origin) => {
        this.fx.spawnRing(origin.clone().add(new THREE.Vector3(0, 0.22, 0)), '#facc15', 36.0, 1.4);
        this.cb.onToast('Нюх активен! Золотые лучи — VIP, зелёный — контракт, красный — полиция', 'gold');
        // Hydrant bonus if sniffing right next to one!
        for (const h of this.city.hydrants) {
          if (!h.used && Math.hypot(h.x - origin.x, h.z - origin.z) < 3.0) {
            h.used = true;
            this.score += 150;
            this.spawnPickup(h.x + 0.8, h.z, 'steak');
            const hy = this.city.getGroundY(h.x, h.z);
            this.fx.spawnPopup(new THREE.Vector3(h.x, hy + 1.5, h.z), 'ГИДРАНТ! +150', 'Секретный стейк!', 'vip');
          }
        }
      },
      onPawStep: (pos, gallop) => {
        this.sound.playPaw();
        if (gallop) this.fx.spawnDust(pos, 2);
      },
    });

    // Update target ground reticle behind nearest biteable butt
    const best = this.npcs.findBestBiteTarget(this.wolf.root.position, this.wolf.forward, 3.6);
    if (best) {
      this.fx.updateReticle(
        best.npc.root.position,
        best.npc.yaw,
        this.city.getGroundY(best.npc.root.position.x, best.npc.root.position.z),
        this.wolf.stealthMode,
        best.fromBehind
      );
    } else {
      this.fx.updateReticle(null, 0, 0, false, false);
    }

    // Update NPCs
    const wantedStars = Math.floor(this.wanted);
    this.npcs.update(
      dt,
      this.city,
      this.wolf.root.position,
      wantedStars,
      this.wolf.disguised,
      this.wolf.hiddenInBush,
      this.wolf.stealthMode,
      this.wolf.sniffTimer > 0,
      this.contract?.archetypeId,
      this.contract?.role,
      () => {
        this.sound.playWhistle();
        this.cb.onToast('Полиция заметила тебя! Беги или спрячься (C / X)!', 'red');
      },
      (fromPos, dmg) => {
        if (this.wolf.takeDamage(dmg, fromPos)) {
          this.sound.playHurt();
          this.shake = Math.max(this.shake, 0.36);
          this.damageVignette = 1.0;
          this.combo = 0;
          this.fx.spawnPopup(this.wolf.root.position.clone().add(new THREE.Vector3(0, 1.4, 0)), `-${dmg} HP!`, 'Пинок!', 'hurt');
          if (this.wolf.hp <= 0) {
            this.endGame();
          }
        }
      }
    );

    // Update pickups
    for (let i = this.pickups.length - 1; i >= 0; i--) {
      const p = this.pickups[i];
      p.life -= dt;
      p.mesh.rotation.y += dt * 2.4;
      p.mesh.position.y = this.city.getGroundY(p.x, p.z) + 0.55 + Math.sin(performance.now() * 0.005 + i) * 0.14;
      if (Math.hypot(this.wolf.root.position.x - p.x, this.wolf.root.position.z - p.z) < 1.35) {
        if (p.kind === 'steak') {
          this.wolf.heal(30);
          this.wolf.stamina = 1.0;
          this.score += 75;
          this.fx.spawnPopup(p.mesh.position.clone(), 'ВКУСНЯХА!', '+30 HP · Стамина', 'stealth');
        } else {
          this.score += 250;
          this.wanted = Math.max(0, this.wanted - 0.8);
          this.fx.spawnPopup(p.mesh.position.clone(), 'БОНУС +250!', '-Розыск', 'vip');
        }
        this.sound.playComboChime(4, false);
        this.scene.remove(p.mesh);
        this.pickups.splice(i, 1);
        continue;
      }
      if (p.life <= 0) {
        this.scene.remove(p.mesh);
        this.pickups.splice(i, 1);
      }
    }

    // Periodically rotate NPCs from the 112-model deck & scale police
    this.popAccum += dt;
    if (this.popAccum >= 2.0) {
      this.popAccum = 0;
      this.npcs.maintainPopulation(this.city, this.wolf.root.position, wantedStars);
    }

    this.city.update(dt, this.wolf.root.position, () => this.sound.playHorn());

    if (this.damageVignette > 0) {
      this.damageVignette = Math.max(0, this.damageVignette - dt * 2.5);
      const vig = document.getElementById('damage-vignette');
      if (vig) vig.style.opacity = this.damageVignette.toFixed(3);
    }
  }

  private resolveBite(origin: THREE.Vector3, forward: THREE.Vector3, isStealth: boolean): void {
    const hits = this.npcs.performBite(origin, forward);
    this.sound.playBiteSnap(hits.length > 0);
    if (hits.length === 0) return;

    for (const h of hits) {
      const arch = h.npc.archetype;
      this.bites++;
      let pts = 25;
      let isNew = false;

      if (h.fromBehind) {
        this.buttBites++;
        if (isStealth) this.stealthBites++;
        if (arch.role === 'vip') this.vipBites++;
        this.combo++;
        this.comboTimer = this.comboWindow;
        if (this.combo > this.maxCombo) this.maxCombo = this.combo;

        const mult = Math.min(8, 1 + (this.combo - 1) * 0.5) * (isStealth ? 2.0 : 1.0) * (h.knockdown ? 1.25 : 1.0);
        pts = Math.round(arch.points * mult);

        if (!this.uniqueBitten.has(arch.id)) {
          this.uniqueBitten.add(arch.id);
          isNew = true;
          localStorage.setItem(UNIQUE_KEY, JSON.stringify(Array.from(this.uniqueBitten)));
        }

        // Wanted gain (much lower on stealth!)
        const heat = arch.role === 'police' ? 0.95 : isStealth ? 0.14 : 0.34;
        this.wanted = Math.min(5.0, this.wanted + heat);

        // Reward stamina boost + occasional steak drop on VIP / big combo
        this.wolf.stamina = Math.min(1.0, this.wolf.stamina + 0.28);
        if (this.mode === 'timed' && arch.role === 'vip') {
          this.timeLeft += 6;
        }
        if (arch.role === 'vip' || (this.buttBites % 6 === 0)) {
          this.spawnPickup(
            h.npc.root.position.x + (Math.random() - 0.5) * 1.4,
            h.npc.root.position.z + (Math.random() - 0.5) * 1.4,
            this.wolf.hp < 80 ? 'steak' : 'star'
          );
        }

        this.hitStop = 0.042;
        this.shake = Math.max(this.shake, isStealth || arch.role === 'vip' ? 0.28 : 0.2);
        this.sound.playYelp(arch.id.startsWith('woman-'), arch.role === 'vip');
        this.sound.playComboChime(this.combo, isStealth);

        const tag = isStealth
          ? `ТИХИЙ КУСЬ ×2! +${pts}`
          : h.knockdown
          ? `СБИЛ С НОГ! +${pts}`
          : arch.role === 'vip'
          ? `VIP-КУСЬ! +${pts}`
          : `КУСЬ! +${pts}`;
        const sub = `${h.phrase} · ${arch.label}${this.combo > 1 ? ` · ×${this.combo}` : ''}${isNew ? ' ★ НОВЫЙ!' : ''}`;
        this.fx.spawnPopup(
          h.npc.root.position.clone().add(new THREE.Vector3(0, 2.15, 0)),
          tag,
          sub,
          isStealth ? 'stealth' : arch.role === 'vip' ? 'vip' : 'normal'
        );

        if (isNew) {
          this.cb.onToast(`Новая жертва в коллекции: ${arch.label} (${this.uniqueBitten.size}/${this.npcs.manifest.characters.length})`, 'gold');
        }
      } else {
        // Front graze
        this.wanted = Math.min(5.0, this.wanted + (arch.role === 'police' ? 0.65 : 0.15));
        this.shake = Math.max(this.shake, 0.1);
        this.fx.spawnPopup(
          h.npc.root.position.clone().add(new THREE.Vector3(0, 2.0, 0)),
          'МИМО ЖОПЫ! +25',
          `${h.phrase} — зайди сзади!`,
          'miss'
        );
      }

      this.score += pts;
      if (this.score > this.bestScore) {
        this.bestScore = this.score;
        localStorage.setItem(BEST_KEY, String(this.bestScore));
      }

      this.fx.spawnBiteBurst(h.buttPos, h.fromBehind, isStealth, arch.role === 'vip');

      this.checkContract({
        x: h.buttPos.x,
        y: h.buttPos.y,
        z: h.buttPos.z,
        archetype: arch,
        fromBehind: h.fromBehind,
        stealth: isStealth,
        points: pts,
        combo: this.combo,
        isNewArchetype: isNew,
        knockdown: h.knockdown,
        phrase: h.phrase,
      });
    }
    this.emitHud();
  }

  private endGame(): void {
    this.phase = 'gameover';
    if (document.pointerLockElement) document.exitPointerLock();
    if (this.score > this.bestScore) {
      this.bestScore = this.score;
      localStorage.setItem(BEST_KEY, String(this.bestScore));
    }
    this.emitHud();
  }

  private updateCamera(dt: number): void {
    if (this.cameraOverride) {
      this.camera.position.copy(this.cameraOverride.pos);
      this.camera.lookAt(this.cameraOverride.look);
      return;
    }

    const wp = this.wolf.root.position;
    const focusY = this.wolf.posture === 'lie' ? 0.55 : 0.98;
    const targetLook = new THREE.Vector3(
      wp.x + Math.sin(this.wolf.yaw) * 0.65,
      wp.y + focusY,
      wp.z + Math.cos(this.wolf.yaw) * 0.65
    );
    this.camLookAt.lerp(targetLook, Math.min(1, dt * 11));

    const horiz = Math.cos(this.camPitch) * this.camDist;
    const vert = Math.sin(this.camPitch) * this.camDist;
    let desired = new THREE.Vector3(
      this.camLookAt.x - Math.sin(this.camYaw) * horiz,
      this.camLookAt.y + vert + 0.55,
      this.camLookAt.z - Math.cos(this.camYaw) * horiz
    );

    // Simple camera-vs-building pull-in so walls never block the wolf
    const dir = new THREE.Vector3().subVectors(desired, this.camLookAt);
    const dist = dir.length();
    if (dist > 0.5) {
      dir.divideScalar(dist);
      for (let d = 1.2; d < dist; d += 0.6) {
        const px = this.camLookAt.x + dir.x * d;
        const py = this.camLookAt.y + dir.y * d;
        const pz = this.camLookAt.z + dir.z * d;
        if (this.city.isBlockedForCamera(px, py, pz)) {
          desired.copy(this.camLookAt).addScaledVector(dir, Math.max(1.8, d - 0.45));
          break;
        }
      }
    }
    desired.y = Math.max(this.city.getGroundY(desired.x, desired.z) + 0.45, desired.y);

    this.camera.position.lerp(desired, Math.min(1, dt * 12));

    if (this.shake > 0.002) {
      this.camera.position.x += (Math.random() - 0.5) * this.shake;
      this.camera.position.y += (Math.random() - 0.5) * this.shake * 0.7;
      this.shake *= Math.exp(-dt * 14);
    } else {
      this.shake = 0;
    }

    // Subtle FOV punch when galloping
    const targetFov = this.wolf.activeAnim === '04_Gallop' ? 63 : this.wolf.activeAnim === '08_Howl' ? 52 : 56;
    if (Math.abs(this.camera.fov - targetFov) > 0.05) {
      this.camera.fov += (targetFov - this.camera.fov) * Math.min(1, dt * 6);
      this.camera.updateProjectionMatrix();
    }

    this.camera.lookAt(this.camLookAt);
  }

  private updateSun(): void {
    const wp = this.wolf.root.position;
    this.sun.target.position.set(wp.x, wp.y, wp.z);
    this.sun.position.set(wp.x + 28, wp.y + 42, wp.z + 26);
  }

  private drawMinimap(): void {
    const ctx = this.minimapCtx;
    const size = this.minimapCanvas.width;
    const half = size / 2;
    const span = WORLD_HALF * 2 + 8;
    const scale = size / span;
    const toMx = (wx: number) => half + wx * scale;
    const toMz = (wz: number) => half + wz * scale;

    ctx.clearRect(0, 0, size, size);
    ctx.save();
    ctx.beginPath();
    ctx.arc(half, half, half - 1, 0, Math.PI * 2);
    ctx.clip();

    // Asphalt avenue backdrop
    ctx.fillStyle = '#334155';
    ctx.fillRect(0, 0, size, size);

    // 3x3 city blocks
    for (const b of this.city.blocks) {
      ctx.fillStyle = b.isPark ? '#4f9a4b' : b.isPolice ? '#476b9e' : '#94a3b8';
      ctx.fillRect(toMx(b.x - b.w * 0.5), toMz(b.z - b.d * 0.5), b.w * scale, b.d * scale);
    }

    // Building footprints
    ctx.fillStyle = 'rgba(30, 41, 59, 0.52)';
    for (const bx of this.city.boxes) {
      if (bx.kind !== 'building') continue;
      ctx.fillRect(toMx(bx.minX), toMz(bx.minZ), (bx.maxX - bx.minX) * scale, (bx.maxZ - bx.minZ) * scale);
    }

    // Central Park stone plaza & fountain
    ctx.fillStyle = '#d6d3d1';
    ctx.beginPath();
    ctx.arc(toMx(0), toMz(0), 7.8 * scale, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath();
    ctx.arc(toMx(0), toMz(0), 3.1 * scale, 0, Math.PI * 2);
    ctx.fill();

    // Live driving cars!
    for (const car of this.city.cars) {
      ctx.save();
      ctx.translate(toMx(car.mesh.position.x), toMz(car.mesh.position.z));
      ctx.rotate(-car.yaw);
      ctx.fillStyle = car.color;
      ctx.strokeStyle = 'rgba(15,23,42,0.85)';
      ctx.lineWidth = 0.8;
      const cw = Math.max(2.6, car.halfW * 2 * scale);
      const cl = Math.max(4.4, car.halfL * 2 * scale);
      ctx.fillRect(-cw * 0.5, -cl * 0.5, cw, cl);
      ctx.strokeRect(-cw * 0.5, -cl * 0.5, cw, cl);
      ctx.restore();
    }

    // NPCs
    const cArch = this.contract?.archetypeId;
    const cRole = this.contract?.role;
    for (const n of this.npcs.npcs) {
      const nx = toMx(n.root.position.x);
      const nz = toMz(n.root.position.z);
      const isContract = (cArch && n.archetype.id === cArch && n.bittenCount === 0) || (cRole && n.archetype.role === cRole && n.bittenCount === 0);
      if (isContract) {
        ctx.fillStyle = '#22c55e';
        ctx.beginPath(); ctx.arc(nx, nz, 4.0, 0, Math.PI * 2); ctx.fill();
      } else if (n.archetype.role === 'police') {
        ctx.fillStyle = n.state === 'chase' && Math.floor(performance.now() / 160) % 2 === 0 ? '#ef4444' : '#3b82f6';
        ctx.beginPath(); ctx.arc(nx, nz, n.state === 'chase' ? 3.4 : 2.6, 0, Math.PI * 2); ctx.fill();
      } else if (n.archetype.role === 'vip' && n.bittenCount === 0) {
        ctx.fillStyle = '#facc15';
        ctx.beginPath(); ctx.arc(nx, nz, 3.0, 0, Math.PI * 2); ctx.fill();
      } else if (n.bittenCount === 0) {
        ctx.fillStyle = 'rgba(255,255,255,0.68)';
        ctx.beginPath(); ctx.arc(nx, nz, 1.8, 0, Math.PI * 2); ctx.fill();
      }
    }

    // Wolf arrow
    const wx = toMx(this.wolf.root.position.x);
    const wz = toMz(this.wolf.root.position.z);
    if (this.wolf.sniffTimer > 0) {
      ctx.strokeStyle = 'rgba(250,204,21,0.55)';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(wx, wz, ((performance.now() * 0.04) % 45) + 8, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.translate(wx, wz);
    ctx.rotate(-this.wolf.yaw + Math.PI);
    ctx.fillStyle = '#f97316';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(0, -6.5);
    ctx.lineTo(4.8, 5.0);
    ctx.lineTo(0, 2.6);
    ctx.lineTo(-4.8, 5.0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.restore();
  }

  private buildSnapshot(): HudSnapshot {
    return {
      phase: this.phase,
      mode: this.mode,
      score: this.score,
      bestScore: this.bestScore,
      bites: this.bites,
      buttBites: this.buttBites,
      stealthBites: this.stealthBites,
      vipBites: this.vipBites,
      combo: this.combo,
      maxCombo: this.maxCombo,
      comboTimer: this.combo > 0 ? Math.max(0, this.comboTimer / this.comboWindow) : 0,
      hp: Math.ceil(this.wolf?.hp ?? 100),
      maxHp: this.wolf?.maxHp ?? 100,
      stamina: this.wolf?.stamina ?? 1,
      wanted: this.wanted,
      wantedStars: Math.floor(this.wanted),
      timeLeft: this.timeLeft,
      activeAnim: this.wolf?.activeAnim ?? '01_Idle',
      seenAnimsCount: this.wolf?.seenAnims.size ?? 0,
      uniqueBittenCount: this.uniqueBitten.size,
      totalArchetypes: this.npcs?.manifest.characters.length ?? 112,
      stealthMode: this.wolf?.stealthMode ?? false,
      disguised: this.wolf?.disguised ?? false,
      hiddenInBush: this.wolf?.hiddenInBush ?? false,
      sniffActive: this.wolf?.sniffTimer ?? 0,
      cooldowns: {
        bite: (this.wolf?.biteCd ?? 0) / BITE_CD,
        snarl: (this.wolf?.snarlCd ?? 0) / SNARL_CD,
        howl: (this.wolf?.howlCd ?? 0) / HOWL_CD,
        sniff: (this.wolf?.sniffCd ?? 0) / SNIFF_CD,
      },
      contract: this.contract ? { ...this.contract } : null,
      muted: this.sound.muted,
      pointerLocked: this.pointerLocked,
    };
  }

  private emitHud(): void {
    this.cb.onHudUpdate(this.buildSnapshot());
  }

  public dispose(): void {
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('resize', this.handleResize);
  }
}
