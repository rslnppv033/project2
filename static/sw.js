const CACHE_NAME = "agroedge-offline-v2";
const ASSETS = [
  "/",
  "/manifest.json",
  "/static/css/styles.css",
  "/static/js/i18n.js",
  "/static/js/app.js",
  "/static/samples/healthy_apple.png",
  "/static/samples/apple_scab.png",
  "/static/samples/powdery_mildew.png",
  "/static/samples/cedar_apple_rust.png",
  "/static/samples/grape_black_rot.png",
  "/static/samples/tomato_early_blight.png"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  event.respondWith(
    caches.match(event.request).then((cached) => {
      return (
        cached ||
        fetch(event.request).catch(() => caches.match("/"))
      );
    })
  );
});
