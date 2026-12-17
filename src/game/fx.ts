import * as THREE from 'three';

interface Particle {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  rotVel: THREE.Vector3;
  life: number;
  maxLife: number;
  gravity: number;
  startScale: number;
}

interface RingWave {
  mesh: THREE.Mesh;
  life: number;
  maxLife: number;
  maxRadius: number;
}

export interface FloatingPopup {
  id: number;
  worldPos: THREE.Vector3;
  vy: number;
  life: number;
  maxLife: number;
  el: HTMLDivElement;
}

/** 3D particles, expanding shockwave rings, diegetic bite target reticle, and crisp screen-projected comic popups. */
export class FxManager {
  public readonly group = new THREE.Group();
  private readonly particles: Particle[] = [];
  private readonly rings: RingWave[] = [];
  private readonly popups: FloatingPopup[] = [];
  private popupContainer: HTMLElement;
  private nextPopupId = 1;

  // Shared geometries
  private readonly starGeo = new THREE.OctahedronGeometry(0.11, 0);
  private readonly clothGeo = new THREE.BoxGeometry(0.16, 0.03, 0.14);
  private readonly dustGeo = new THREE.DodecahedronGeometry(0.12, 0);

  // Diegetic ground bite indicator behind nearest biteable butt
  public readonly reticle: THREE.Group;
  private readonly reticleRing: THREE.Mesh;
  private readonly reticleArc: THREE.Mesh;
  private time = 0;

  constructor(popupContainer: HTMLElement) {
    this.popupContainer = popupContainer;

    this.reticle = new THREE.Group();
    this.reticleRing = new THREE.Mesh(
      new THREE.RingGeometry(0.55, 0.72, 24),
      new THREE.MeshBasicMaterial({ color: '#f59e0b', side: THREE.DoubleSide, transparent: true, opacity: 0.85, depthWrite: false })
    );
    this.reticleRing.rotation.x = -Math.PI / 2;
    this.reticleArc = new THREE.Mesh(
      new THREE.CircleGeometry(0.45, 16),
      new THREE.MeshBasicMaterial({ color: '#fef08a', side: THREE.DoubleSide, transparent: true, opacity: 0.28, depthWrite: false })
    );
    this.reticleArc.rotation.x = -Math.PI / 2;
    this.reticle.add(this.reticleRing, this.reticleArc);
    this.reticle.visible = false;
    this.group.add(this.reticle);
  }

  public spawnBiteBurst(pos: THREE.Vector3, fromBehind: boolean, stealth: boolean, isVip: boolean): void {
    const colors = stealth
      ? ['#34d399', '#fde047', '#ffffff']
      : isVip
      ? ['#facc15', '#fb7185', '#c084fc', '#ffffff']
      : fromBehind
      ? ['#fbbf24', '#ef4444', '#ffffff', '#fb923c']
      : ['#e2e8f0', '#94a3b8'];

    const count = fromBehind ? (stealth || isVip ? 22 : 16) : 8;
    for (let i = 0; i < count; i++) {
      const isCloth = fromBehind && i % 4 === 0;
      const mat = new THREE.MeshBasicMaterial({ color: colors[i % colors.length], transparent: true, opacity: 1 });
      const mesh = new THREE.Mesh(isCloth ? this.clothGeo : this.starGeo, mat);
      mesh.position.copy(pos).add(new THREE.Vector3((Math.random() - 0.5) * 0.25, 0.88 + Math.random() * 0.2, (Math.random() - 0.5) * 0.25));
      const a = Math.random() * Math.PI * 2;
      const spd = 2.0 + Math.random() * 3.8;
      this.group.add(mesh);
      this.particles.push({
        mesh,
        vel: new THREE.Vector3(Math.cos(a) * spd, 2.2 + Math.random() * 3.2, Math.sin(a) * spd),
        rotVel: new THREE.Vector3((Math.random() - 0.5) * 14, (Math.random() - 0.5) * 14, (Math.random() - 0.5) * 14),
        life: 0,
        maxLife: 0.48 + Math.random() * 0.35,
        gravity: isCloth ? 4.5 : 9.8,
        startScale: isCloth ? 1.15 : 0.8 + Math.random() * 0.75,
      });
    }

    if (fromBehind) {
      this.spawnRing(new THREE.Vector3(pos.x, pos.y + 0.16, pos.z), stealth ? '#10b981' : isVip ? '#facc15' : '#f97316', 2.4, 0.38);
    }
  }

  public spawnDust(pos: THREE.Vector3, count = 2): void {
    for (let i = 0; i < count; i++) {
      const mat = new THREE.MeshBasicMaterial({ color: '#e5e0d5', transparent: true, opacity: 0.65, depthWrite: false });
      const mesh = new THREE.Mesh(this.dustGeo, mat);
      mesh.position.set(pos.x + (Math.random() - 0.5) * 0.35, pos.y + 0.12, pos.z + (Math.random() - 0.5) * 0.35);
      this.group.add(mesh);
      this.particles.push({
        mesh,
        vel: new THREE.Vector3((Math.random() - 0.5) * 1.1, 0.6 + Math.random() * 0.8, (Math.random() - 0.5) * 1.1),
        rotVel: new THREE.Vector3(2, 3, 1),
        life: 0,
        maxLife: 0.35 + Math.random() * 0.2,
        gravity: -0.4,
        startScale: 0.55 + Math.random() * 0.45,
      });
    }
  }

  public spawnRing(pos: THREE.Vector3, color: string, maxRadius: number, maxLife = 0.9): void {
    const mesh = new THREE.Mesh(
      new THREE.RingGeometry(0.78, 1.0, 36),
      new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity: 0.88, depthWrite: false })
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.copy(pos);
    mesh.scale.setScalar(0.4);
    this.group.add(mesh);
    this.rings.push({ mesh, life: 0, maxLife, maxRadius });
  }

  public spawnPopup(worldPos: THREE.Vector3, mainText: string, subText: string, variant: 'normal' | 'stealth' | 'vip' | 'miss' | 'hurt' | 'info' = 'normal'): void {
    const el = document.createElement('div');
    el.className = `popup popup-${variant}`;
    el.innerHTML = `<div class="popup-main">${mainText}</div>${subText ? `<div class="popup-sub">${subText}</div>` : ''}`;
    this.popupContainer.appendChild(el);
    this.popups.push({
      id: this.nextPopupId++,
      worldPos: worldPos.clone(),
      vy: 1.45,
      life: 0,
      maxLife: variant === 'info' ? 1.55 : 1.15,
      el,
    });
  }

  public updateReticle(targetPos: THREE.Vector3 | null, targetYaw: number, groundY: number, stealth: boolean, fromBehind: boolean): void {
    if (!targetPos) {
      this.reticle.visible = false;
      return;
    }
    this.reticle.visible = true;
    // Offset slightly behind the NPC's butt (-Z in NPC local space)
    const bx = targetPos.x - Math.sin(targetYaw) * (fromBehind ? 0.52 : 0.0);
    const bz = targetPos.z - Math.cos(targetYaw) * (fromBehind ? 0.52 : 0.0);
    this.reticle.position.set(bx, groundY + 0.06, bz);
    const pulse = 1.0 + Math.sin(this.time * 12.0) * 0.12;
    this.reticle.scale.setScalar(pulse * (fromBehind ? 1.0 : 0.8));
    const col = !fromBehind ? '#94a3b8' : stealth ? '#10b981' : '#f97316';
    (this.reticleRing.material as THREE.MeshBasicMaterial).color.set(col);
    (this.reticleArc.material as THREE.MeshBasicMaterial).color.set(col);
  }

  public update(dt: number, camera: THREE.Camera, width: number, height: number): void {
    this.time += dt;

    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.life += dt;
      if (p.life >= p.maxLife) {
        this.group.remove(p.mesh);
        (p.mesh.material as THREE.Material).dispose();
        this.particles.splice(i, 1);
        continue;
      }
      const u = p.life / p.maxLife;
      p.vel.y -= p.gravity * dt;
      p.mesh.position.addScaledVector(p.vel, dt);
      p.mesh.rotation.x += p.rotVel.x * dt;
      p.mesh.rotation.y += p.rotVel.y * dt;
      p.mesh.rotation.z += p.rotVel.z * dt;
      p.mesh.scale.setScalar(p.startScale * (1 - u * 0.7));
      (p.mesh.material as THREE.MeshBasicMaterial).opacity = 1 - u * u;
    }

    for (let i = this.rings.length - 1; i >= 0; i--) {
      const r = this.rings[i];
      r.life += dt;
      if (r.life >= r.maxLife) {
        this.group.remove(r.mesh);
        r.mesh.geometry.dispose();
        (r.mesh.material as THREE.Material).dispose();
        this.rings.splice(i, 1);
        continue;
      }
      const u = r.life / r.maxLife;
      const eased = 1 - (1 - u) * (1 - u);
      r.mesh.scale.setScalar(0.4 + eased * r.maxRadius);
      (r.mesh.material as THREE.MeshBasicMaterial).opacity = (1 - u) * 0.85;
    }

    const tmp = new THREE.Vector3();
    for (let i = this.popups.length - 1; i >= 0; i--) {
      const p = this.popups[i];
      p.life += dt;
      if (p.life >= p.maxLife) {
        p.el.remove();
        this.popups.splice(i, 1);
        continue;
      }
      p.worldPos.y += p.vy * dt * (1 - p.life / p.maxLife * 0.5);
      tmp.copy(p.worldPos).project(camera);
      if (tmp.z > 1) {
        p.el.style.opacity = '0';
        continue;
      }
      const sx = (tmp.x * 0.5 + 0.5) * width;
      const sy = (-tmp.y * 0.5 + 0.5) * height;
      const u = p.life / p.maxLife;
      const pop = u < 0.14 ? 0.55 + (u / 0.14) * 0.6 : u < 0.25 ? 1.15 - ((u - 0.14) / 0.11) * 0.15 : 1.0;
      const alpha = u > 0.72 ? 1 - (u - 0.72) / 0.28 : 1;
      p.el.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -100%) scale(${pop.toFixed(3)})`;
      p.el.style.opacity = alpha.toFixed(3);
    }
  }

  public clearPopups(): void {
    for (const p of this.popups) p.el.remove();
    this.popups.length = 0;
  }
}
