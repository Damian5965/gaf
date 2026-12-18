/* RHYNO RUN — лёгкий Service Worker (v5).
   Мгновенно активируется без предкеширования тяжёлых файлов, всегда берёт свежие
   HTML/CSS/JS из сети (с откатом в кеш только офлайн) и при удалении старого кеша
   автоматически обновляет открытые вкладки. */
const CACHE = 'rhyno-run-v5';

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    const oldKeys = keys.filter(k => k !== CACHE);
    await Promise.all(oldKeys.map(k => caches.delete(k)));
    await self.clients.claim();
    if (oldKeys.some(k => /^rhyno-run-v[1-4]$/.test(k))) {
      const list = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
      for (const c of list) {
        if (c.url && 'navigate' in c) {
          c.navigate(c.url).catch(() => {});
        }
      }
    }
  })());
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== location.origin) return;

  const isNav = req.mode === 'navigate';
  const isCode = isNav
    || (req.headers.get('accept') || '').includes('text/html')
    || /\.(html|js|css|json|webmanifest)$/i.test(url.pathname);

  if (isCode) {
    e.respondWith((async () => {
      try {
        let res;
        if (isNav && (url.pathname.endsWith('/') || url.pathname.endsWith('.html'))) {
          res = await fetch(url.href, { cache: 'no-cache', credentials: 'same-origin' });
          if (res.redirected) res = await fetch(req);
        } else {
          res = await fetch(isNav ? req : url.href, isNav ? undefined : { cache: 'no-cache', credentials: 'same-origin' });
        }
        if (res && res.ok) {
          const cache = await caches.open(CACHE);
          cache.put(url.href, res.clone()).catch(() => {});
        }
        return res;
      } catch (err) {
        const cache = await caches.open(CACHE);
        const hit = await cache.match(url.href) || (isNav && await cache.match('./index.html'));
        if (hit) return hit;
        throw err;
      }
    })());
    return;
  }

  // Тяжёлые неизменяемые ассеты (.glb, .png, .svg) — кеш по точному URL
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(req);
    if (hit) return hit;
    const res = await fetch(req);
    if (res && res.ok) cache.put(req, res.clone()).catch(() => {});
    return res;
  })());
});
