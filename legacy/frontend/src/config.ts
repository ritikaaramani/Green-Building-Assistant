// Where the Green Building Assistant API (and the main site) lives.
// Separate Vercel project: set VITE_API_BASE_URL at build time, e.g. https://<main-project>.vercel.app (no trailing slash).
// Served by the API itself at /mlops, or with the Vite dev server (port 5173, /api proxied): leave it empty.
const fromEnv = (((import.meta as any).env?.VITE_API_BASE_URL as string | undefined) || '').trim().replace(/\/+$/, '');
const devServer = typeof window !== 'undefined' && window.location.port === '5173';

export const API_ORIGIN = fromEnv;
// Links to the main site's pages (building view, /present): the API origin, or the local API next to the dev server.
export const SITE_URL = fromEnv || (devServer ? `http://${window.location.hostname}:8000` : '');
