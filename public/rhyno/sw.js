/* RHYNO RUN — офлайн-кеш.
   Оболочка игры кешируется сразу, модель (24 МБ) — по возможности, чтобы не падать
   на устройствах с малым запасом места. */
const CACHE = 'rhyno-run-v4';
const SHELL = [
  './',
  './index.html',
  './style.css?v=4',
  './bundle.js?v=7',
  './manifest.webmanifest',
  './Vector.svg',
  './icons/icon-192.png',
  './icons/icon-512.png',
];
const HEAVY = ['./model-embed.js?v=5', './city-kit.glb?v=1', './city-kit.json?v=1', './city-embed.js?v=1'];

self.addEventListener('install', e => {
  e.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    await Promise.all(SHELL.map(url => cache.add(url).catch(() => {})));
    // тяжёлую модель грузим отдельно и не считаем ошибкой, если не влезла в квоту
    await Promise.all(HEAVY.map(url => cache.add(url).catch(() => {})));
    self.skipWaiting();
  })());
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const isDoc = req.mode === 'navigate' || (req.headers.get('accept') || '').includes('text/html');
    if (isDoc) {
      try {
        const res = await fetch(req);
        if (res && res.ok) cache.put(req, res.clone());
        return res;
      } catch (err) {
        const hit = await cache.match(req) || await cache.match('./index.html');
        if (hit) return hit;
        throw err;
      }
    }
    const hit = await cache.match(req);
    if (hit) return hit;
    try {
      const res = await fetch(req);
      if (res && res.ok) cache.put(req, res.clone());
      return res;
    } catch (err) {
      const fallback = await cache.match(req, { ignoreSearch: true });
      if (fallback) return fallback;
      throw err;
    }
  })());
});
