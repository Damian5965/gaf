export type GamePhase = 'loading' | 'title' | 'playing' | 'paused' | 'gameover';
export type GameMode = 'sandbox' | 'timed';

export type WolfAnimName =
  | '01_Idle'
  | '02_Walk'
  | '03_Trot'
  | '04_Gallop'
  | '05_Sniff'
  | '06_Sit'
  | '07_Lie'
  | '08_Howl'
  | '09_Snarl'
  | '10_Bite';

export const ALL_WOLF_ANIMS: WolfAnimName[] = [
  '01_Idle',
  '02_Walk',
  '03_Trot',
  '04_Gallop',
  '05_Sniff',
  '06_Sit',
  '07_Lie',
  '08_Howl',
  '09_Snarl',
  '10_Bite',
];

export const WOLF_ANIM_LABELS: Record<WolfAnimName, string> = {
  '01_Idle': 'Стоит',
  '02_Walk': 'Крадётся',
  '03_Trot': 'Рысь',
  '04_Gallop': 'Галоп',
  '05_Sniff': 'Нюхает',
  '06_Sit': 'Сидит',
  '07_Lie': 'Лежит',
  '08_Howl': 'Воет',
  '09_Snarl': 'Рычит',
  '10_Bite': 'Кусает!',
};

export type NpcAnimName =
  | 'Idle'
  | 'IdleLook'
  | 'IdlePhone'
  | 'Walk'
  | 'WalkCasual'
  | 'Startled'
  | 'Cower'
  | 'BittenJump'
  | 'PanicRun'
  | 'ClutchRun'
  | 'ChaseRun'
  | 'PointAlert'
  | 'ShooKick'
  | 'FallDown'
  | 'GetUp';

export type NpcRole = 'civilian' | 'police' | 'vip' | 'tough';

export interface PersonArchetype {
  id: string;
  role: NpcRole;
  label: string;
  points: number;
  speed: number;
  common?: boolean;
  props: string[];
  height: number;
}

export interface PeopleManifest {
  characters: PersonArchetype[];
  animations: { name: NpcAnimName; duration: number; loop: boolean }[];
}

export interface ColliderBox {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  height: number;
  kind: 'building' | 'prop' | 'wall';
}

export interface ColliderCircle {
  x: number;
  z: number;
  r: number;
  kind: 'tree' | 'fountain' | 'prop' | 'bush';
  /** If true, hides a lying/sitting wolf without blocking movement tightly */
  solid: boolean;
}

export interface Contract {
  id: number;
  title: string;
  targetType: 'role' | 'archetype' | 'stealth' | 'any';
  role?: NpcRole;
  archetypeId?: string;
  archetypeLabel?: string;
  need: number;
  have: number;
  reward: number;
  bonusTime: number;
}

export interface BiteEvent {
  x: number;
  y: number;
  z: number;
  archetype: PersonArchetype;
  fromBehind: boolean;
  stealth: boolean;
  points: number;
  combo: number;
  isNewArchetype: boolean;
  knockdown: boolean;
  phrase: string;
}

export interface HudSnapshot {
  phase: GamePhase;
  mode: GameMode;
  score: number;
  bestScore: number;
  bites: number;
  buttBites: number;
  stealthBites: number;
  vipBites: number;
  combo: number;
  maxCombo: number;
  comboTimer: number; // 0..1
  hp: number;
  maxHp: number;
  stamina: number; // 0..1
  wanted: number; // 0..5 continuous
  wantedStars: number; // 0..5 int
  timeLeft: number;
  activeAnim: WolfAnimName;
  seenAnimsCount: number;
  uniqueBittenCount: number;
  totalArchetypes: number;
  stealthMode: boolean;
  disguised: boolean; // sit/lie
  hiddenInBush: boolean;
  sniffActive: number; // seconds left
  cooldowns: {
    bite: number; // 0..1 remaining
    snarl: number;
    howl: number;
    sniff: number;
  };
  contract: Contract | null;
  muted: boolean;
  pointerLocked: boolean;
}

export const WORLD_HALF = 88;
