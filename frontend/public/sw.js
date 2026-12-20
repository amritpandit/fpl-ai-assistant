/* PITCHSIDE offline layer. Only public, same-origin static app files and model bundles are cached. */
const CACHE_PREFIX = "pitchside-pwa-";
const SHELL_CACHE = CACHE_PREFIX + "shell-v1";
const DATA_CACHE = CACHE_PREFIX + "data-v1";
const APP_ROOT = new URL("./", self.registration.scope).href;
const OFFLINE_PAGE = new URL("offline.html", self.registration.scope).href;
const ICONS = [
  new URL("icons/pitchside-192.png", self.registration.scope).href,
  new URL("icons/pitchside-512.png", self.registration.scope).href,
  new URL("icons/apple-touch-icon.png", self.registration.scope).href,
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    (async () => {
      const cache = await caches.open(SHELL_CACHE);
      await cache.addAll([
        APP_ROOT,
        OFFLINE_PAGE,
        new URL("manifest.webmanifest", self.registration.scope).href,
        ...ICONS,
      ]);
      await self.skipWaiting();
    })(),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((key) => key.startsWith(CACHE_PREFIX) && key !== SHELL_CACHE && key !== DATA_CACHE)
          .map((key) => caches.delete(key)),
      );
      await self.clients.claim();
    })(),
  );
});

async function networkFirst(request, cacheName) {
  const cache = await caches.open(cacheName);
  try {
    const response = await fetch(request);
    if (response && response.ok) await cache.put(request, response.clone());
    return response;
  } catch {
    const saved = await cache.match(request);
    if (saved) return saved;
    return new Response(
      JSON.stringify({ error: "offline", message: "No saved copy is available yet." }),
      { status: 503, headers: { "Content-Type": "application/json; charset=utf-8" } },
    );
  }
}

async function navigationFirst(request) {
  const cache = await caches.open(SHELL_CACHE);
  try {
    const response = await fetch(request);
    if (response && response.ok) await cache.put(request, response.clone());
    return response;
  } catch {
    return (
      (await cache.match(request)) ||
      (await cache.match(APP_ROOT)) ||
      (await cache.match(OFFLINE_PAGE)) ||
      Response.error()
    );
  }
}

async function assetFirst(request) {
  const cache = await caches.open(SHELL_CACHE);
  const saved = await cache.match(request);
  if (saved) return saved;
  try {
    const response = await fetch(request);
    if (response && response.ok) await cache.put(request, response.clone());
    return response;
  } catch {
    return saved || Response.error();
  }
}

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  const scopeUrl = new URL(self.registration.scope);
  if (url.origin !== scopeUrl.origin || !url.pathname.startsWith(scopeUrl.pathname)) return;

  // API requests are intentionally excluded: no credentials, private responses,
  // mutations, or user-specific backend data are stored by this service worker.
  if (url.pathname.includes("/api/")) return;

  const dataPrefix = new URL("data/", self.registration.scope).pathname;
  if (url.pathname.startsWith(dataPrefix) && url.pathname.endsWith(".json")) {
    event.respondWith(networkFirst(request, DATA_CACHE));
    return;
  }

  if (request.mode === "navigate") {
    event.respondWith(navigationFirst(request));
    return;
  }

  const nextStaticPrefix = new URL("_next/static/", self.registration.scope).pathname;
  const iconPrefix = new URL("icons/", self.registration.scope).pathname;
  if (
    url.pathname.startsWith(nextStaticPrefix) ||
    url.pathname.startsWith(iconPrefix) ||
    url.pathname.endsWith("/manifest.webmanifest")
  ) {
    event.respondWith(assetFirst(request));
  }
});
