// Where the HELIOSEARCH API runs. Edit for your machine, or open the page with ?api=<url>.
// "" means the same origin (Docker Compose: nginx proxies /api and /media, infra/web).
// The API's HELIO_CORS_ORIGINS must list the origin this page is served from.
window.HELIO_CONFIG = {
  apiBase: "http://127.0.0.1:8000",
};
