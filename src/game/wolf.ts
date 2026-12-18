import * as THREE from 'three';
import { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { ALL_WOLF_ANIMS, WolfAnimName } from './types';
import { City } from './city';

export interface WolfInput {
  moveX: number; // world-space desired X (-1..1)
  moveZ: number; // world-space desired Z (-1..1)
  sprint: boolean;
  stealth: boolean;
}

export interface WolfCallbacks {
  onBiteHitFrame: (origin: THREE.Vector3, forward: THREE.Vector3, stealth: boolean) => void;
  onSnarlPulse: (origin: THREE.Vector3, forward: THREE.Vector3) => void;
  onHowlPulse: (origin: THREE.Vector3) => void;
  onSniffPulse: (origin: THREE.Vector3) => void;
  onPawStep: (pos: THREE.Vector3, gallop: boolean) => void;
}

type ActionKind = 'bite' | 'snarl' | 'howl' | 'sniff' | null;
type PostureKind = 'stand' | 'sit' | 'lie';

export const BITE_CD = 0.62;
export const SNARL_CD = 3.2;
export const HOWL_CD = 11.0;
export const SNIFF_CD = 7.5;

export class WolfController {
  public readonly root = new THREE.Group();
  public readonly model: THREE.Group;
  public readonly mixer: THREE.AnimationMixer;
  public readonly actions = new Map<WolfAnimName, THREE.AnimationAction>();
  public readonly seenAnims = new Set<WolfAnimName>();

  public activeAnim: WolfAnimName = '01_Idle';
  public yaw = 0; // 0 faces +Z
  public speed = 0;
  public hp = 100;
  public readonly maxHp = 100;
  public stamina = 1.0; // 0..1
  public invulnTimer = 0;
  public stealthMode = false;
  public posture: PostureKind = 'stand';
  public hiddenInBush = false;
  public sniffTimer = 0;

  // Cooldowns (seconds remaining)
  public biteCd = 0;
  public snarlCd = 0;
  public howlCd = 0;
  public sniffCd = 0;

  // Active one-shot action state
  private action: ActionKind = null;
  private actionTimer = 0;
  private actionDuration = 0;
  private actionTriggered = false;
  private actionStealth = false;
  private lungeVel = 0;
  private velY = 0;
  private pawAccum = 0;
  private bankAngle = 0;
  private knockVel = new THREE.Vector3();
  private hurtFlash = 0;
  private exhausted = false;

  // Subtle shadow-helper/fur toggle
  private readonly skinMeshes: THREE.Mesh[] = [];
  private readonly furMaterials: THREE.MeshStandardMaterial[] = [];

  constructor(gltf: GLTF, renderer: THREE.WebGLRenderer) {
    this.model = gltf.scene;
    // Slight hero scale (1.05x) so wolf feels bold and readable beside 1.8m city people
    this.model.scale.setScalar(1.08);
    this.root.add(this.model);

    const hasMsaa = renderer.capabilities.isWebGL2 && !!renderer.getContextAttributes()?.antialias;

    this.model.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.frustumCulled = false;
        const mat = mesh.material as THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial;
        const isFur = mesh.name.startsWith('Wolf_Fur') || mat?.name === 'Wolf_Fur';
        const isEye = mesh.name.startsWith('Wolf_Eye') || mat?.name === 'Wolf_Eye';

        if (isFur) {
          // Cast shadows only from solid inner body/head for blazing 60fps with 231K fur-card verts
          mesh.castShadow = false;
          mesh.receiveShadow = false;
          mat.transparent = false;
          mat.alphaTest = 0.30;
          mat.depthWrite = true;
          mat.side = THREE.DoubleSide;
          mat.vertexColors = true;
          mat.envMapIntensity = 0.65;
          mat.aoMapIntensity = 0.65;
          if (hasMsaa) {
            (mat as THREE.Material & { alphaToCoverage: boolean }).alphaToCoverage = true;
          }
          // Compensate for Wolf_Fur_Atlas linear shading (~0.70) so fur matches sunlit Coat & Head seamlessly
          mat.color.setRGB(1.38, 1.38, 1.38);
          mat.needsUpdate = true;
          this.furMaterials.push(mat);
        } else {
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          if (isEye) {
            mat.envMapIntensity = 1.65;
          } else {
            mat.envMapIntensity = 0.72;
          }
          mat.needsUpdate = true;
          this.skinMeshes.push(mesh);
        }
      }
    });

    this.mixer = new THREE.AnimationMixer(this.model);
    for (const clip of gltf.animations) {
      const name = clip.name as WolfAnimName;
      if (ALL_WOLF_ANIMS.includes(name)) {
        const act = this.mixer.clipAction(clip);
        act.enabled = true;
        if (name === '01_Idle' || name === '02_Walk' || name === '03_Trot' || name === '04_Gallop' || name === '06_Sit' || name === '07_Lie') {
          act.setLoop(THREE.LoopRepeat, Infinity);
        } else {
          act.setLoop(THREE.LoopOnce, 1);
          act.clampWhenFinished = true;
        }
        this.actions.set(name, act);
      }
    }

    this.playAnim('01_Idle', 0.01, 1.0);
  }

  public get forward(): THREE.Vector3 {
    return new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
  }

  public get disguised(): boolean {
    return this.posture === 'sit' || this.posture === 'lie';
  }

  public get isBiting(): boolean {
    return this.action === 'bite';
  }

  public reset(x: number, z: number, yaw = Math.PI, y = 0.0): void {
    this.root.position.set(x, y, z);
    this.yaw = yaw;
    this.model.rotation.set(0, yaw, 0);
    this.speed = 0;
    this.velY = 0;
    this.hp = this.maxHp;
    this.stamina = 1.0;
    this.invulnTimer = 0;
    this.posture = 'stand';
    this.stealthMode = false;
    this.hiddenInBush = false;
    this.sniffTimer = 0;
    this.biteCd = 0;
    this.snarlCd = 0;
    this.howlCd = 0;
    this.sniffCd = 0;
    this.action = null;
    this.actionTimer = 0;
    this.lungeVel = 0;
    this.bankAngle = 0;
    this.knockVel.set(0, 0, 0);
    this.hurtFlash = 0;
    this.exhausted = false;
    this.playAnim('01_Idle', 0.15, 1.0);
  }

  public playAnim(name: WolfAnimName, fade = 0.2, timeScale = 1.0, startTime = 0): void {
    const next = this.actions.get(name);
    if (!next) return;
    this.seenAnims.add(name);
    if (this.activeAnim === name && startTime === 0 && next.isRunning()) {
      next.setEffectiveTimeScale(timeScale);
      return;
    }
    const prev = this.actions.get(this.activeAnim);
    next.reset();
    next.time = startTime;
    next.setEffectiveTimeScale(timeScale);
    next.setEffectiveWeight(1);
    next.play();
    if (prev && prev !== next) {
      prev.crossFadeTo(next, fade, false);
    }
    this.activeAnim = name;
  }

  /** Force a specific animation for showcase / testing (used by demo button or debug hook). */
  public forceAnim(name: WolfAnimName): void {
    this.action = null;
    if (name === '06_Sit') this.posture = 'sit';
    else if (name === '07_Lie') this.posture = 'lie';
    else this.posture = 'stand';
    const act = this.actions.get(name);
    if (act) {
      act.setLoop(THREE.LoopRepeat, Infinity);
    }
    this.playAnim(name, 0.2, 1.0, name === '10_Bite' ? 0.3 : name === '08_Howl' ? 2.0 : 0);
  }

  public triggerBite(): boolean {
    if (this.biteCd > 0 || this.action === 'bite') return false;
    // Allow cancelling snarl/sniff/sit/lie straight into a snappy bite!
    this.posture = 'stand';
    this.action = 'bite';
    this.actionTimer = 0;
    this.actionDuration = 0.56;
    this.actionTriggered = false;
    this.actionStealth = this.stealthMode && this.speed < 5.0;
    this.biteCd = BITE_CD;
    this.lungeVel = this.actionStealth ? 7.2 : 9.4;
    // Start right as jaw swings wide open (0.32s) at 1.9x so chomp lands at ~0.23s!
    const act = this.actions.get('10_Bite');
    if (act) {
      act.setLoop(THREE.LoopOnce, 1);
      act.clampWhenFinished = true;
    }
    this.playAnim('10_Bite', 0.08, 1.9, 0.32);
    return true;
  }

  public triggerSnarl(): boolean {
    if (this.snarlCd > 0 || this.action === 'bite') return false;
    this.posture = 'stand';
    this.action = 'snarl';
    this.actionTimer = 0;
    this.actionDuration = 0.85;
    this.actionTriggered = false;
    this.snarlCd = SNARL_CD;
    const act = this.actions.get('09_Snarl');
    if (act) {
      act.setLoop(THREE.LoopOnce, 1);
      act.clampWhenFinished = true;
    }
    this.playAnim('09_Snarl', 0.14, 1.5, 0.2);
    return true;
  }

  public triggerHowl(): boolean {
    if (this.howlCd > 0 || this.action === 'bite') return false;
    this.posture = 'stand';
    this.action = 'howl';
    this.actionTimer = 0;
    this.actionDuration = 2.05;
    this.actionTriggered = false;
    this.howlCd = HOWL_CD;
    // Howl restores a chunk of stamina!
    this.stamina = Math.min(1.0, this.stamina + 0.45);
    this.exhausted = false;
    const act = this.actions.get('08_Howl');
    if (act) {
      act.setLoop(THREE.LoopOnce, 1);
      act.clampWhenFinished = true;
    }
    // Start right at the iconic head-up howl lift (2.15s)
    this.playAnim('08_Howl', 0.32, 1.4, 2.15);
    return true;
  }

  public triggerSniff(): boolean {
    if (this.sniffCd > 0 || this.action === 'bite') return false;
    this.posture = 'stand';
    this.action = 'sniff';
    this.actionTimer = 0;
    this.actionDuration = 1.45;
    this.actionTriggered = false;
    this.sniffCd = SNIFF_CD;
    const act = this.actions.get('05_Sniff');
    if (act) {
      act.setLoop(THREE.LoopOnce, 1);
      act.clampWhenFinished = true;
    }
    this.playAnim('05_Sniff', 0.18, 1.55, 2.3);
    return true;
  }

  public toggleSit(): void {
    if (this.action === 'bite') return;
    this.action = null;
    this.posture = this.posture === 'sit' ? 'stand' : 'sit';
    if (this.posture === 'sit') {
      this.playAnim('06_Sit', 0.28, 1.0, 0);
    } else {
      this.playAnim('01_Idle', 0.25, 1.0);
    }
  }

  public toggleLie(): void {
    if (this.action === 'bite') return;
    this.action = null;
    this.posture = this.posture === 'lie' ? 'stand' : 'lie';
    if (this.posture === 'lie') {
      this.playAnim('07_Lie', 0.32, 1.0, 0);
    } else {
      this.playAnim('01_Idle', 0.28, 1.0);
    }
  }

  public takeDamage(amount: number, fromPos: THREE.Vector3): boolean {
    if (this.invulnTimer > 0) return false;
    this.hp = Math.max(0, this.hp - amount);
    this.invulnTimer = 1.15;
    this.hurtFlash = 0.32;
    this.posture = 'stand';
    const away = new THREE.Vector3().subVectors(this.root.position, fromPos);
    away.y = 0;
    if (away.lengthSq() < 1e-4) away.set(1, 0, 0);
    away.normalize();
    this.knockVel.copy(away).multiplyScalar(9.5);
    return true;
  }

  public heal(amount: number): void {
    this.hp = Math.min(this.maxHp, this.hp + amount);
  }

  public updateIdleShowcase(dt: number): void {
    this.mixer.update(dt);
  }

  public update(dt: number, input: WolfInput, city: City, cb: WolfCallbacks): void {
    if (this.biteCd > 0) this.biteCd = Math.max(0, this.biteCd - dt);
    if (this.snarlCd > 0) this.snarlCd = Math.max(0, this.snarlCd - dt);
    if (this.howlCd > 0) this.howlCd = Math.max(0, this.howlCd - dt);
    if (this.sniffCd > 0) this.sniffCd = Math.max(0, this.sniffCd - dt);
    if (this.invulnTimer > 0) this.invulnTimer = Math.max(0, this.invulnTimer - dt);
    if (this.sniffTimer > 0) this.sniffTimer = Math.max(0, this.sniffTimer - dt);

    const moveMag = Math.min(1, Math.hypot(input.moveX, input.moveZ));
    this.stealthMode = input.stealth && this.posture === 'stand';

    // Moving pops wolf cleanly out of Sit / Lie, and can early-cancel sniff/howl/snarl after pulse fires
    if (moveMag > 0.15) {
      if (this.posture !== 'stand') {
        this.posture = 'stand';
      }
      if (this.action && this.action !== 'bite' && this.actionTriggered && this.actionTimer > this.actionDuration * 0.55) {
        this.action = null;
      }
    }

    // Active one-shot action timers
    if (this.action) {
      this.actionTimer += dt;
      if (this.action === 'bite') {
        if (!this.actionTriggered && this.actionTimer >= 0.22) {
          this.actionTriggered = true;
          cb.onBiteHitFrame(this.root.position.clone(), this.forward, this.actionStealth);
        }
      } else if (this.action === 'snarl') {
        if (!this.actionTriggered && this.actionTimer >= 0.16) {
          this.actionTriggered = true;
          cb.onSnarlPulse(this.root.position.clone(), this.forward);
        }
      } else if (this.action === 'howl') {
        if (!this.actionTriggered && this.actionTimer >= 0.42) {
          this.actionTriggered = true;
          cb.onHowlPulse(this.root.position.clone());
        }
      } else if (this.action === 'sniff') {
        if (!this.actionTriggered && this.actionTimer >= 0.48) {
          this.actionTriggered = true;
          this.sniffTimer = 8.5;
          cb.onSniffPulse(this.root.position.clone());
        }
      }
      if (this.actionTimer >= this.actionDuration) {
        this.action = null;
      }
    }

    // Sprint & stamina
    const wantsSprint = input.sprint && moveMag > 0.15 && !input.stealth && this.posture === 'stand' && !this.exhausted;
    let isGallop = false;
    if (wantsSprint && this.stamina > 0.01) {
      isGallop = true;
      this.stamina = Math.max(0, this.stamina - dt * 0.27);
      if (this.stamina <= 0.005) this.exhausted = true;
    } else {
      const regen = this.posture === 'lie' ? 0.62 : this.posture === 'sit' ? 0.45 : moveMag < 0.1 ? 0.28 : 0.16;
      this.stamina = Math.min(1.0, this.stamina + dt * regen);
      if (this.exhausted && this.stamina > 0.26) this.exhausted = false;
    }

    // Passive heal when lying down safely
    if (this.posture === 'lie' && this.hp < this.maxHp) {
      this.hp = Math.min(this.maxHp, this.hp + dt * 6.5);
    }

    // Target speed & locomotion animation
    const lockedMove = this.action === 'howl' || this.action === 'sniff' || this.action === 'snarl';
    let targetSpeed = 0;
    if (!lockedMove && this.posture === 'stand' && moveMag > 0.08) {
      if (this.stealthMode) targetSpeed = 3.1 * moveMag;
      else if (isGallop) targetSpeed = 12.2 * moveMag;
      else targetSpeed = 7.2 * moveMag;
    }

    // Smooth steering toward input direction
    let yawDiff = 0;
    if (moveMag > 0.1 && !lockedMove && this.posture === 'stand') {
      const targetYaw = Math.atan2(input.moveX, input.moveZ);
      yawDiff = targetYaw - this.yaw;
      while (yawDiff > Math.PI) yawDiff -= Math.PI * 2;
      while (yawDiff < -Math.PI) yawDiff += Math.PI * 2;
      const turnRate = this.action === 'bite' ? 6.5 : isGallop ? 8.5 : 11.5;
      this.yaw += yawDiff * Math.min(1, dt * turnRate);
    }

    const accel = targetSpeed > this.speed ? 14.0 : 12.5;
    this.speed += (targetSpeed - this.speed) * Math.min(1, dt * accel);

    // Subtle body bank when curving at speed
    const targetBank = THREE.MathUtils.clamp(-yawDiff * (this.speed / 12) * 0.35, -0.22, 0.22);
    this.bankAngle += (targetBank - this.bankAngle) * Math.min(1, dt * 8.0);

    // Forward lunge during bite
    if (this.lungeVel > 0.05) {
      this.lungeVel *= Math.exp(-dt * 7.8);
    } else {
      this.lungeVel = 0;
    }

    // Apply movement + lunge + knockback
    const totalFwd = Math.max(this.speed, this.lungeVel);
    this.root.position.x += (Math.sin(this.yaw) * totalFwd + this.knockVel.x) * dt;
    this.root.position.z += (Math.cos(this.yaw) * totalFwd + this.knockVel.z) * dt;
    this.knockVel.multiplyScalar(Math.exp(-dt * 9.0));

    city.resolveCollision(this.root.position, 0.56, true);
    const gy = city.getGroundY(this.root.position.x, this.root.position.z);
    const dy = gy - this.root.position.y;
    if (dy > 0.55) {
      // Snappy agile bound up a hex-tile terrace ledge
      this.velY = Math.max(this.velY, Math.sqrt(2 * 24 * (dy + 0.35)));
      this.root.position.y += this.velY * dt;
    } else if (dy < -0.55 || this.root.position.y > gy + 0.04) {
      // Crisp gravity drop off a terrace ledge
      this.velY -= 26 * dt;
      this.root.position.y += this.velY * dt;
      if (this.root.position.y <= gy) {
        if (this.velY < -4.5) cb.onPawStep(this.root.position, true);
        this.root.position.y = gy;
        this.velY = 0;
      }
    } else {
      this.root.position.y += dy * Math.min(1, dt * 18);
      this.velY = 0;
    }
    this.hiddenInBush = city.isInBush(this.root.position.x, this.root.position.z);

    this.model.rotation.set(0, this.yaw, this.bankAngle);

    // Paw step cadence
    if (this.speed > 1.2 && this.posture === 'stand' && !this.action) {
      this.pawAccum += this.speed * dt;
      const stepDist = isGallop ? 2.1 : this.stealthMode ? 1.35 : 1.7;
      if (this.pawAccum >= stepDist) {
        this.pawAccum = 0;
        if (!this.stealthMode) cb.onPawStep(this.root.position, isGallop);
      }
    }

    // Pick locomotion / posture animation when no one-shot action is playing
    if (!this.action) {
      if (this.posture === 'sit') {
        this.playAnim('06_Sit', 0.28, 1.0);
      } else if (this.posture === 'lie') {
        this.playAnim('07_Lie', 0.32, 1.0);
      } else if (this.speed < 0.45) {
        this.playAnim('01_Idle', 0.24, 1.0);
      } else if (this.stealthMode || this.speed < 3.6) {
        this.playAnim('02_Walk', 0.2, THREE.MathUtils.clamp(this.speed / 2.2, 0.65, 1.7));
      } else if (this.speed < 8.8) {
        this.playAnim('03_Trot', 0.18, THREE.MathUtils.clamp(this.speed / 5.2, 0.85, 1.75));
      } else {
        this.playAnim('04_Gallop', 0.15, THREE.MathUtils.clamp(this.speed / 8.2, 1.0, 1.85));
      }
    }

    // Hurt emissive flash feedback
    if (this.hurtFlash > 0) {
      this.hurtFlash = Math.max(0, this.hurtFlash - dt);
      const e = this.hurtFlash * 2.2;
      for (const m of this.skinMeshes) {
        (m.material as THREE.MeshStandardMaterial).emissive.setRGB(e, e * 0.1, e * 0.1);
      }
    } else if (this.skinMeshes.length) {
      for (const m of this.skinMeshes) {
        const mat = m.material as THREE.MeshStandardMaterial;
        if (mat.emissive.r > 0) mat.emissive.setRGB(0, 0, 0);
      }
    }

    this.mixer.update(dt);
  }
}
