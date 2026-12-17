import './style.css';
import { GameEngine } from './game/engine';
import { ALL_WOLF_ANIMS, GameMode, HudSnapshot, WOLF_ANIM_LABELS } from './game/types';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = $<HTMLCanvasElement>('game-canvas');
const minimap = $<HTMLCanvasElement>('minimap');
const popups = $<HTMLDivElement>('popups');
const toastWrap = $<HTMLDivElement>('toast-wrap');

const screenLoading = $<HTMLDivElement>('screen-loading');
const screenTitle = $<HTMLDivElement>('screen-title');
const screenPause = $<HTMLDivElement>('screen-pause');
const screenGameOver = $<HTMLDivElement>('screen-gameover');
const hud = $<HTMLDivElement>('hud');

let lastMode: GameMode = 'sandbox';
let lastPhase = '';

function showToast(text: string, variant: 'gold' | 'green' | 'red' | 'info' = 'gold'): void {
  const el = document.createElement('div');
  el.className = `toast toast-${variant}`;
  el.textContent = text;
  toastWrap.appendChild(el);
  if (toastWrap.children.length > 3) toastWrap.firstChild?.remove();
  setTimeout(() => {
    el.style.transition = 'opacity 0.3s';
    el.style.opacity = '0';
    setTimeout(() => el.remove(), 320);
  }, 2800);
}

function formatTime(sec: number): string {
  const s = Math.ceil(sec);
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, '0')}`;
}

function renderPauseAnimGrid(engine: GameEngine): void {
  const seen = new Set(engine.getSeenAnims());
  $<HTMLSpanElement>('pause-anim-cnt').textContent = `${seen.size}/${ALL_WOLF_ANIMS.length}`;
  const grid = $<HTMLDivElement>('pause-anim-grid');
  grid.innerHTML = '';
  for (const name of ALL_WOLF_ANIMS) {
    const chip = document.createElement('div');
    chip.className = `anim-chip ${seen.has(name) ? 'seen' : ''}`;
    chip.innerHTML = `<span>${WOLF_ANIM_LABELS[name]}</span><span>${seen.has(name) ? '✓' : '·'}</span>`;
    grid.appendChild(chip);
  }
}

const engine = new GameEngine(canvas, minimap, popups, {
  onLoadProgress(pct, text) {
    $<HTMLDivElement>('load-bar').style.width = `${Math.max(4, Math.min(100, pct))}%`;
    $<HTMLDivElement>('load-text').textContent = text;
  },
  onToast: showToast,
  onHudUpdate(s: HudSnapshot) {
    if (s.phase !== lastPhase) {
      lastPhase = s.phase;
      screenLoading.classList.toggle('visible', s.phase === 'loading');
      screenTitle.classList.toggle('visible', s.phase === 'title');
      screenPause.classList.toggle('visible', s.phase === 'paused');
      screenGameOver.classList.toggle('visible', s.phase === 'gameover');
      hud.classList.toggle('visible', s.phase === 'playing' || s.phase === 'paused');
      if (s.phase === 'title') {
        $<HTMLDivElement>('title-best').textContent =
          s.bestScore > 0 ? `🏆 Рекорд: ${s.bestScore.toLocaleString('ru-RU')} · Собрано жоп: ${s.uniqueBittenCount}/${s.totalArchetypes}` : '';
      }
      if (s.phase === 'paused') {
        renderPauseAnimGrid(engine);
      }
      if (s.phase === 'gameover') {
        $<HTMLHeadingElement>('go-title').textContent =
          s.mode === 'timed' && s.timeLeft <= 0 ? '⏱ Время вышло!' : '🐾 Поймали!';
        $<HTMLDivElement>('go-score').textContent = s.score.toLocaleString('ru-RU');
        $<HTMLDivElement>('go-best').textContent = `Лучший результат: ${s.bestScore.toLocaleString('ru-RU')}`;
        $<HTMLElement>('go-butt').textContent = String(s.buttBites);
        $<HTMLElement>('go-stealth').textContent = String(s.stealthBites);
        $<HTMLElement>('go-vip').textContent = String(s.vipBites);
        $<HTMLElement>('go-combo').textContent = `×${Math.max(1, s.maxCombo)}`;
        $<HTMLElement>('go-unique').textContent = `${s.uniqueBittenCount}/${s.totalArchetypes}`;
        $<HTMLElement>('go-anims').textContent = `${s.seenAnimsCount}/10`;
      }
    }

    if (s.phase !== 'playing' && s.phase !== 'paused') return;

    $<HTMLSpanElement>('hud-score').textContent = s.score.toLocaleString('ru-RU');
    $<HTMLElement>('hud-bites').textContent = String(s.buttBites);
    $<HTMLElement>('hud-unique').textContent = `${s.uniqueBittenCount}/${s.totalArchetypes}`;
    $<HTMLElement>('hud-anims').textContent = `${s.seenAnimsCount}/10`;

    const comboEl = $<HTMLSpanElement>('hud-combo');
    const comboTrack = $<HTMLDivElement>('hud-combo-track');
    comboEl.classList.toggle('hidden', s.combo < 2);
    comboTrack.classList.toggle('hidden', s.combo < 2);
    if (s.combo >= 2) {
      comboEl.textContent = `×${s.combo}`;
      $<HTMLDivElement>('hud-combo-bar').style.width = `${(s.comboTimer * 100).toFixed(1)}%`;
    }

    const timerEl = $<HTMLSpanElement>('hud-timer');
    timerEl.classList.toggle('hidden', s.mode !== 'timed');
    if (s.mode === 'timed') {
      timerEl.textContent = formatTime(s.timeLeft);
      timerEl.classList.toggle('low', s.timeLeft <= 15);
    }

    if (s.contract) {
      $<HTMLSpanElement>('contract-prog').textContent = `${s.contract.have}/${s.contract.need}`;
      $<HTMLDivElement>('contract-title').textContent = s.contract.title;
    }

    const wantedEl = $<HTMLDivElement>('hud-wanted');
    wantedEl.textContent = '★'.repeat(s.wantedStars) + '☆'.repeat(5 - s.wantedStars);
    wantedEl.classList.toggle('hot', s.wantedStars > 0);

    $<HTMLDivElement>('bar-hp').style.width = `${(s.hp / s.maxHp) * 100}%`;
    $<HTMLDivElement>('bar-st').style.width = `${s.stamina * 100}%`;
    $<HTMLDivElement>('hud-anim-pill').textContent = `${s.activeAnim} · ${WOLF_ANIM_LABELS[s.activeAnim]}`;

    $<HTMLDivElement>('cd-bite').style.height = `${s.cooldowns.bite * 100}%`;
    $<HTMLDivElement>('cd-snarl').style.height = `${s.cooldowns.snarl * 100}%`;
    $<HTMLDivElement>('cd-howl').style.height = `${s.cooldowns.howl * 100}%`;
    $<HTMLDivElement>('cd-sniff').style.height = `${s.cooldowns.sniff * 100}%`;

    $<HTMLButtonElement>('btn-stealth').classList.toggle('active', s.stealthMode);
    $<HTMLButtonElement>('btn-sit').classList.toggle('active', s.activeAnim === '06_Sit');
    $<HTMLButtonElement>('btn-lie').classList.toggle('active', s.activeAnim === '07_Lie');
    $<HTMLButtonElement>('btn-mute').textContent = s.muted ? '🔇' : '🔊';
    $<HTMLButtonElement>('btn-lock').classList.toggle('active', s.pointerLocked);

    const status = $<HTMLDivElement>('hud-status-badge');
    if (s.hiddenInBush && s.disguised) {
      status.textContent = '🌿 Спрятан в кустах!';
      status.classList.remove('hidden');
    } else if (s.activeAnim === '07_Lie') {
      status.textContent = '😴 Притворился спящим (+HP)';
      status.classList.remove('hidden');
    } else if (s.activeAnim === '06_Sit') {
      status.textContent = '🐕 Хороший пёс (маскировка)';
      status.classList.remove('hidden');
    } else if (s.stealthMode) {
      status.textContent = '🥷 Тихий шаг (кусь ×2)';
      status.classList.remove('hidden');
    } else if (s.sniffActive > 0) {
      status.textContent = `👃 Нюх (${Math.ceil(s.sniffActive)}с)`;
      status.classList.remove('hidden');
    } else {
      status.classList.add('hidden');
    }
  },
});

// Button wiring
$<HTMLButtonElement>('btn-play-sandbox').addEventListener('click', () => { lastMode = 'sandbox'; engine.startGame('sandbox'); });
$<HTMLButtonElement>('btn-play-timed').addEventListener('click', () => { lastMode = 'timed'; engine.startGame('timed'); });
$<HTMLButtonElement>('btn-resume').addEventListener('click', () => engine.togglePause());
$<HTMLButtonElement>('btn-restart').addEventListener('click', () => engine.startGame(lastMode));
$<HTMLButtonElement>('btn-again').addEventListener('click', () => engine.startGame(lastMode));
$<HTMLButtonElement>('btn-switch-mode').addEventListener('click', () => {
  lastMode = lastMode === 'sandbox' ? 'timed' : 'sandbox';
  engine.startGame(lastMode);
});
$<HTMLButtonElement>('btn-mute').addEventListener('click', () => engine.setMuted(!engine.sound.muted));
$<HTMLButtonElement>('btn-lock').addEventListener('click', () => engine.requestPointerLock());
$<HTMLButtonElement>('btn-pause').addEventListener('click', () => engine.togglePause());

document.querySelectorAll<HTMLButtonElement>('.act-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const act = btn.dataset.act as 'bite' | 'snarl' | 'howl' | 'sniff' | 'sit' | 'lie' | 'stealth';
    if (act) engine.triggerAction(act);
    btn.blur();
  });
});

engine.init().catch((err) => {
  console.error(err);
  $<HTMLDivElement>('load-text').textContent = `Ошибка загрузки: ${err?.message || err}`;
});
