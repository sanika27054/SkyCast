const CACHE = "skycast-shell-v8";
const SHELL = [
  "/",
  "/predict",
  "/airports",
  "/trends",
  "/model",
  "/static/base.css",
  "/static/base.js",
  "/static/overview.css",
  "/static/overview.js",
  "/static/predict.css",
  "/static/predict.js",
  "/static/airports.css",
  "/static/airports.js",
  "/static/trends.css",
  "/static/trends.js",
  "/static/model.css",
  "/static/manifest.json",
  "/static/app-icon.svg"
];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((key) => key !== CACHE).map((key) => caches.delete(key)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (
    request.method !== "GET"
    || url.origin !== self.location.origin
    || url.pathname === "/api"
    || url.pathname.startsWith("/api/")
    || url.pathname.startsWith("/live/")
  ) {
    return;
  }

  event.respondWith(
    fetch(request).catch(async () => {
      const cached = await caches.match(request);
      if (cached) return cached;
      if (request.mode === "navigate") {
        const home = await caches.match("/");
        if (home) return home;
      }
      return new Response("Offline and no cached copy is available.", {
        status: 503,
        statusText: "Service Unavailable"
      });
    })
  );
});
