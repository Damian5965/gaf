/** Procedural Web Audio synthesizer for playful arcade SFX (zero external audio files). */
export class SoundEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private noiseBuf: AudioBuffer | null = null;
  public muted = false;

  public unlock(): void {
    if (!this.ctx) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AC) return;
      this.ctx = new AC();
      this.master = this.ctx.createGain();
      this.master.gain.value = this.muted ? 0 : 0.42;
      this.master.connect(this.ctx.destination);
      this.noiseBuf = this.makeNoise(2.0);
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
  }

  public setMuted(m: boolean): void {
    this.muted = m;
    if (this.master && this.ctx) {
      this.master.gain.setTargetAtTime(m ? 0 : 0.42, this.ctx.currentTime, 0.03);
    }
  }

  private makeNoise(dur: number): AudioBuffer {
    const ctx = this.ctx!;
    const len = Math.floor(ctx.sampleRate * dur);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    return buf;
  }

  private ready(): boolean {
    return !!this.ctx && !!this.master && !this.muted && this.ctx.state === 'running';
  }

  public playBiteSnap(hit: boolean): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;

    // Crisp jaw clack
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(hit ? 260 : 340, t);
    osc.frequency.exponentialRampToValueAtTime(hit ? 55 : 95, t + 0.09);
    g.gain.setValueAtTime(hit ? 0.85 : 0.32, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.11);
    osc.connect(g).connect(this.master!);
    osc.start(t);
    osc.stop(t + 0.12);

    // Filtered noise crunch
    if (this.noiseBuf) {
      const src = ctx.createBufferSource();
      src.buffer = this.noiseBuf;
      const flt = ctx.createBiquadFilter();
      flt.type = 'bandpass';
      flt.frequency.setValueAtTime(hit ? 1400 : 2100, t);
      flt.Q.value = 1.6;
      const ng = ctx.createGain();
      ng.gain.setValueAtTime(hit ? 0.65 : 0.22, t);
      ng.gain.exponentialRampToValueAtTime(0.001, t + (hit ? 0.13 : 0.06));
      src.connect(flt).connect(ng).connect(this.master!);
      src.start(t, Math.random(), 0.15);
    }

    if (hit) {
      // Short playful bark "GAF!"
      const b = ctx.createOscillator();
      const bf = ctx.createBiquadFilter();
      const bg = ctx.createGain();
      b.type = 'sawtooth';
      b.frequency.setValueAtTime(190, t + 0.02);
      b.frequency.exponentialRampToValueAtTime(320, t + 0.06);
      b.frequency.exponentialRampToValueAtTime(115, t + 0.17);
      bf.type = 'bandpass';
      bf.frequency.setValueAtTime(680, t + 0.02);
      bf.Q.value = 2.4;
      bg.gain.setValueAtTime(0.001, t + 0.02);
      bg.gain.linearRampToValueAtTime(0.45, t + 0.05);
      bg.gain.exponentialRampToValueAtTime(0.001, t + 0.19);
      b.connect(bf).connect(bg).connect(this.master!);
      b.start(t + 0.02);
      b.stop(t + 0.2);
    }
  }

  public playYelp(highPitch: boolean, isVip = false): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime + 0.03;
    const base = highPitch ? 520 + Math.random() * 140 : 280 + Math.random() * 90;

    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = isVip ? 'sawtooth' : 'triangle';
    osc.frequency.setValueAtTime(base * 0.72, t);
    osc.frequency.exponentialRampToValueAtTime(base * 1.48, t + 0.08);
    osc.frequency.exponentialRampToValueAtTime(base * 0.92, t + 0.26);

    const flt = ctx.createBiquadFilter();
    flt.type = 'bandpass';
    flt.frequency.value = base * 1.8;
    flt.Q.value = 1.8;

    g.gain.setValueAtTime(0.001, t);
    g.gain.linearRampToValueAtTime(0.32, t + 0.03);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.29);

    osc.connect(flt).connect(g).connect(this.master!);
    osc.start(t);
    osc.stop(t + 0.31);
  }

  public playComboChime(combo: number, stealth: boolean): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime + 0.02;
    const scale = [523.25, 587.33, 659.25, 783.99, 880, 1046.5, 1174.66, 1318.5];
    const freq = scale[Math.min(combo - 1, scale.length - 1)] * (stealth ? 1.25 : 1.0);
    const notes = stealth ? [freq, freq * 1.25, freq * 1.5] : [freq, freq * 1.25];
    notes.forEach((f, i) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(f, t + i * 0.045);
      g.gain.setValueAtTime(0.18, t + i * 0.045);
      g.gain.exponentialRampToValueAtTime(0.001, t + i * 0.045 + 0.24);
      o.connect(g).connect(this.master!);
      o.start(t + i * 0.045);
      o.stop(t + i * 0.045 + 0.26);
    });
  }

  public playSnarl(): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const lfo = ctx.createOscillator();
    const lfoG = ctx.createGain();
    const flt = ctx.createBiquadFilter();
    const g = ctx.createGain();

    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(108, t);
    osc.frequency.linearRampToValueAtTime(86, t + 0.55);

    lfo.frequency.value = 34;
    lfoG.gain.value = 26;
    lfo.connect(lfoG).connect(osc.frequency);

    flt.type = 'bandpass';
    flt.frequency.setValueAtTime(420, t);
    flt.frequency.linearRampToValueAtTime(680, t + 0.2);
    flt.frequency.linearRampToValueAtTime(300, t + 0.58);
    flt.Q.value = 2.0;

    g.gain.setValueAtTime(0.001, t);
    g.gain.linearRampToValueAtTime(0.55, t + 0.06);
    g.gain.setValueAtTime(0.45, t + 0.32);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.62);

    osc.connect(flt).connect(g).connect(this.master!);
    osc.start(t); lfo.start(t);
    osc.stop(t + 0.64); lfo.stop(t + 0.64);
  }

  public playHowl(): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;

    const o1 = ctx.createOscillator();
    const o2 = ctx.createOscillator();
    const flt = ctx.createBiquadFilter();
    const g = ctx.createGain();

    o1.type = 'sawtooth';
    o2.type = 'triangle';
    o1.frequency.setValueAtTime(220, t);
    o1.frequency.exponentialRampToValueAtTime(465, t + 0.42);
    o1.frequency.setValueAtTime(455, t + 1.05);
    o1.frequency.exponentialRampToValueAtTime(290, t + 1.75);

    o2.frequency.setValueAtTime(440, t);
    o2.frequency.exponentialRampToValueAtTime(930, t + 0.42);
    o2.frequency.exponentialRampToValueAtTime(580, t + 1.75);

    flt.type = 'bandpass';
    flt.frequency.setValueAtTime(600, t);
    flt.frequency.exponentialRampToValueAtTime(1050, t + 0.45);
    flt.frequency.exponentialRampToValueAtTime(520, t + 1.75);
    flt.Q.value = 3.2;

    g.gain.setValueAtTime(0.001, t);
    g.gain.linearRampToValueAtTime(0.46, t + 0.25);
    g.gain.setValueAtTime(0.4, t + 1.05);
    g.gain.exponentialRampToValueAtTime(0.001, t + 1.85);

    o1.connect(flt);
    o2.connect(flt);
    flt.connect(g).connect(this.master!);
    o1.start(t); o2.start(t);
    o1.stop(t + 1.9); o2.stop(t + 1.9);
  }

  public playSniff(): void {
    if (!this.ready() || !this.noiseBuf) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;
    [0, 0.22, 0.44].forEach((dt) => {
      const src = ctx.createBufferSource();
      src.buffer = this.noiseBuf!;
      const flt = ctx.createBiquadFilter();
      flt.type = 'highpass';
      flt.frequency.setValueAtTime(1600, t + dt);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.001, t + dt);
      g.gain.linearRampToValueAtTime(0.24, t + dt + 0.05);
      g.gain.exponentialRampToValueAtTime(0.001, t + dt + 0.14);
      src.connect(flt).connect(g).connect(this.master!);
      src.start(t + dt, Math.random(), 0.16);
    });
    // Subtle radar ping
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = 'sine';
    o.frequency.setValueAtTime(880, t + 0.48);
    o.frequency.exponentialRampToValueAtTime(1320, t + 0.9);
    g.gain.setValueAtTime(0.14, t + 0.48);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.95);
    o.connect(g).connect(this.master!);
    o.start(t + 0.48);
    o.stop(t + 0.98);
  }

  public playWhistle(): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;
    const o = ctx.createOscillator();
    const lfo = ctx.createOscillator();
    const lg = ctx.createGain();
    const g = ctx.createGain();
    o.type = 'sine';
    o.frequency.setValueAtTime(2650, t);
    o.frequency.linearRampToValueAtTime(2950, t + 0.15);
    o.frequency.linearRampToValueAtTime(2700, t + 0.42);
    lfo.frequency.value = 38;
    lg.gain.value = 110;
    lfo.connect(lg).connect(o.frequency);
    g.gain.setValueAtTime(0.001, t);
    g.gain.linearRampToValueAtTime(0.16, t + 0.03);
    g.gain.setValueAtTime(0.14, t + 0.34);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.46);
    o.connect(g).connect(this.master!);
    o.start(t); lfo.start(t);
    o.stop(t + 0.48); lfo.stop(t + 0.48);
  }

  public playHurt(): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = 'sawtooth';
    o.frequency.setValueAtTime(170, t);
    o.frequency.exponentialRampToValueAtTime(52, t + 0.22);
    g.gain.setValueAtTime(0.45, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.25);
    o.connect(g).connect(this.master!);
    o.start(t);
    o.stop(t + 0.26);
  }

  public playContractDone(): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;
    [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = 'triangle';
      o.frequency.value = f;
      g.gain.setValueAtTime(0.22, t + i * 0.07);
      g.gain.exponentialRampToValueAtTime(0.001, t + i * 0.07 + 0.32);
      o.connect(g).connect(this.master!);
      o.start(t + i * 0.07);
      o.stop(t + i * 0.07 + 0.34);
    });
  }

  public playHorn(): void {
    if (!this.ready()) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;
    [392, 493.88].forEach((f) => {
      const o = ctx.createOscillator();
      const flt = ctx.createBiquadFilter();
      const g = ctx.createGain();
      o.type = 'sawtooth';
      o.frequency.value = f;
      flt.type = 'lowpass';
      flt.frequency.value = 1200;
      g.gain.setValueAtTime(0.09, t);
      g.gain.setValueAtTime(0.09, t + 0.14);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.22);
      o.connect(flt).connect(g).connect(this.master!);
      o.start(t);
      o.stop(t + 0.24);
    });
  }

  public playPaw(): void {
    if (!this.ready() || !this.noiseBuf) return;
    const ctx = this.ctx!;
    const t = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    const flt = ctx.createBiquadFilter();
    flt.type = 'lowpass';
    flt.frequency.value = 480 + Math.random() * 180;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.06, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.055);
    src.connect(flt).connect(g).connect(this.master!);
    src.start(t, Math.random(), 0.07);
  }
}
