import * as THREE from 'three';

function makeCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return [c, c.getContext('2d')!];
}

export function createAsphaltTexture(): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(256, 256);
  ctx.fillStyle = '#383d46';
  ctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 4200; i++) {
    const v = 42 + Math.floor(Math.random() * 34);
    ctx.fillStyle = `rgb(${v},${v + 2},${v + 6})`;
    ctx.fillRect(Math.random() * 256, Math.random() * 256, 2, 2);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.repeat.set(34, 34);
  return tex;
}

export function createSidewalkTexture(): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(256, 256);
  ctx.fillStyle = '#d4d0c5';
  ctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 1600; i++) {
    const v = 192 + Math.floor(Math.random() * 28);
    ctx.fillStyle = `rgb(${v},${v - 3},${v - 10})`;
    ctx.fillRect(Math.random() * 256, Math.random() * 256, 2, 2);
  }
  ctx.strokeStyle = 'rgba(110, 106, 98, 0.35)';
  ctx.lineWidth = 3;
  for (let p = 0; p <= 256; p += 64) {
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, 256); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(256, p); ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createGrassTexture(): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(256, 256);
  ctx.fillStyle = '#5fa34c';
  ctx.fillRect(0, 0, 256, 256);
  // Subtle mowed stripes
  ctx.fillStyle = 'rgba(255,255,220,0.06)';
  for (let x = 0; x < 256; x += 64) {
    ctx.fillRect(x, 0, 32, 256);
  }
  for (let i = 0; i < 3200; i++) {
    const g = 135 + Math.floor(Math.random() * 52);
    ctx.fillStyle = `rgba(${g - 58},${g},${g - 78},0.55)`;
    ctx.fillRect(Math.random() * 256, Math.random() * 256, 2, 4);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.repeat.set(8, 8);
  return tex;
}

export function createPlazaTexture(): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(256, 256);
  ctx.fillStyle = '#dfd5c0';
  ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = 'rgba(130, 118, 96, 0.35)';
  ctx.lineWidth = 2;
  const s = 32;
  for (let y = 0; y < 256; y += s) {
    for (let x = 0; x < 256; x += s) {
      if (((x / s) + (y / s)) % 2 === 0) {
        ctx.fillStyle = 'rgba(175, 160, 134, 0.22)';
        ctx.fillRect(x, y, s, s);
      }
      ctx.strokeRect(x, y, s, s);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createFacadeTexture(
  wallColor: string,
  trimColor: string,
  windowColor: string,
  cols: number,
  rows: number,
  modern = false
): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(256, 256);
  ctx.fillStyle = wallColor;
  ctx.fillRect(0, 0, 256, 256);

  // Subtle brick / plaster texture
  for (let i = 0; i < 650; i++) {
    ctx.fillStyle = i % 2 === 0 ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)';
    ctx.fillRect(Math.random() * 256, Math.random() * 256, modern ? 18 : 10, 4);
  }

  const cw = 256 / cols;
  const rh = 256 / rows;
  for (let r = 0; r < rows; r++) {
    // Floor cornice line
    if (!modern && r > 0) {
      ctx.fillStyle = trimColor;
      ctx.fillRect(0, r * rh - 2, 256, 4);
    }
    for (let col = 0; col < cols; col++) {
      const wx = col * cw + cw * (modern ? 0.12 : 0.22);
      const wy = r * rh + rh * (modern ? 0.16 : 0.20);
      const ww = cw * (modern ? 0.76 : 0.56);
      const wh = rh * (modern ? 0.68 : 0.58);

      // Frame
      ctx.fillStyle = trimColor;
      ctx.fillRect(wx - 3, wy - 3, ww + 6, wh + 6);

      // Glass with subtle sky reflection diagonal
      const grad = ctx.createLinearGradient(wx, wy, wx + ww, wy + wh);
      const warmLit = Math.random() < 0.18;
      if (warmLit) {
        grad.addColorStop(0, '#ffe9a8');
        grad.addColorStop(1, '#d9b56c');
      } else {
        grad.addColorStop(0, windowColor);
        grad.addColorStop(0.55, '#8ec2de');
        grad.addColorStop(1, '#3d6480');
      }
      ctx.fillStyle = grad;
      ctx.fillRect(wx, wy, ww, wh);

      // Gloss streak
      ctx.fillStyle = 'rgba(255,255,255,0.22)';
      ctx.beginPath();
      ctx.moveTo(wx + 2, wy + 2);
      ctx.lineTo(wx + ww * 0.45, wy + 2);
      ctx.lineTo(wx + 2, wy + wh * 0.55);
      ctx.closePath();
      ctx.fill();

      // Mullion
      if (!modern) {
        ctx.fillStyle = trimColor;
        ctx.fillRect(wx + ww * 0.5 - 1, wy, 2, wh);
        ctx.fillRect(wx, wy + wh * 0.45 - 1, ww, 2);
        // Sill
        ctx.fillRect(wx - 5, wy + wh + 2, ww + 10, 5);
      }
    }
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createAwningTexture(c1: string, c2 = '#fffdf8'): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(128, 64);
  for (let x = 0; x < 128; x += 16) {
    ctx.fillStyle = (x / 16) % 2 === 0 ? c1 : c2;
    ctx.fillRect(x, 0, 16, 64);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createSignTexture(text: string, bg: string, fg = '#fff'): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(256, 64);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 256, 64);
  ctx.strokeStyle = 'rgba(255,255,255,0.65)';
  ctx.lineWidth = 4;
  ctx.strokeRect(4, 4, 248, 56);
  ctx.fillStyle = fg;
  ctx.font = 'bold 28px system-ui, -apple-system, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 128, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Crisp procedural sky gradient equirectangular envMap so wolf clearcoat eyes & glass pop! */
export function createSkyEnv(renderer: THREE.WebGLRenderer): THREE.Texture {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  const skyGeo = new THREE.SphereGeometry(50, 24, 16);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: {
      top: { value: new THREE.Color('#3b82d6') },
      mid: { value: new THREE.Color('#b8e0ff') },
      bot: { value: new THREE.Color('#c9b79c') },
      sunDir: { value: new THREE.Vector3(0.55, 0.7, 0.45).normalize() },
    },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 top, mid, bot, sunDir;
      varying vec3 vDir;
      void main() {
        float y = vDir.y;
        vec3 col = y >= 0.0 ? mix(mid, top, pow(y, 0.6)) : mix(mid, bot, pow(-y, 0.45));
        float sun = max(dot(normalize(vDir), sunDir), 0.0);
        col += vec3(1.0, 0.94, 0.78) * (pow(sun, 64.0) * 1.8 + pow(sun, 8.0) * 0.25);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  envScene.add(new THREE.Mesh(skyGeo, skyMat));
  const rt = pmrem.fromScene(envScene, 0.03);
  skyGeo.dispose();
  skyMat.dispose();
  pmrem.dispose();
  return rt.texture;
}

export function createSkyDome(): THREE.Mesh {
  // Radius 280 stays well inside camera.far (760) and tracks camera.position every frame,
  // with depthTest/depthWrite disabled so the far plane can never clip a circular hole.
  const geo = new THREE.SphereGeometry(280, 48, 32);
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: false,
    fog: false,
    uniforms: {
      top: { value: new THREE.Color('#2f7dd1') },
      horizon: { value: new THREE.Color('#cbe8ff') },
      ground: { value: new THREE.Color('#b8d4e8') },
      sunDir: { value: new THREE.Vector3(0.55, 0.62, 0.56).normalize() },
    },
    vertexShader: `
      varying vec3 vPos;
      void main() {
        vPos = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 top, horizon, ground, sunDir;
      varying vec3 vPos;
      void main() {
        vec3 d = normalize(vPos);
        vec3 col = d.y >= 0.0
          ? mix(horizon, top, pow(d.y, 0.52))
          : mix(horizon, ground, min(1.0, -d.y * 4.0));
        float s = max(dot(d, sunDir), 0.0);
        col += vec3(1.0, 0.95, 0.8) * pow(s, 14.0) * 0.28;
        col += vec3(1.0, 0.99, 0.92) * smoothstep(0.9985, 0.9996, s) * 0.9;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -1000;
  return mesh;
}
