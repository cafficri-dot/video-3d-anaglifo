// Aggiunge le intestazioni che permettono al browser di usare più core del processore.
// Non salva e non invia nulla. Serve perché GitHub Pages non consente di impostarle.
addEventListener('install', () => skipWaiting());
addEventListener('activate', e => e.waitUntil(clients.claim()));
addEventListener('fetch', e => {
  const q = e.request;
  if (new URL(q.url).origin !== location.origin || q.method !== 'GET') return;
  e.respondWith(fetch(q).then(r => {
    if (!r.body || r.type === 'opaqueredirect') return r;
    const h = new Headers(r.headers);
    h.set('Cross-Origin-Opener-Policy', 'same-origin'); h.set('Cross-Origin-Embedder-Policy', 'require-corp'); h.set('Cross-Origin-Resource-Policy', 'same-origin');
    return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
  }));
});
