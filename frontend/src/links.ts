// External links, in one place. Plain links only: the app loads nothing from these sites
// (no star widget, no star count, no API call), so the CSP and the "no third-party
// requests" rule stay intact. They open in a new tab with rel="noopener noreferrer".
export const GITHUB_URL = "https://github.com/mutabalShawandar/clause-x-ray";
// The contributing guide does not exist yet: it is written when the repo is open-sourced.
// Until the repo is public and CONTRIBUTING.md is on main, this link leads to a 404.
export const CONTRIBUTING_URL = `${GITHUB_URL}/blob/main/CONTRIBUTING.md`;
// How to run the app locally today (Docker or `clause-xray serve`), until the desktop app
// exists: the README's "Lokal ausführen" section. The README is written for the open-source
// release; its heading must keep this anchor (GitHub lower-cases it, keeps the umlaut).
export const LOCAL_RUN_URL = `${GITHUB_URL}#lokal-ausf%C3%BChren`;
export const WEBSITE_URL = "https://omartra.de";
export const WEBSITE_LABEL = "omartra.de";
// The dataset the model was trained on (Braun and Matthes, ACL 2024, CC-BY-SA 4.0).
export const AGB_DE_URL = "https://github.com/DaBr01/AGB-DE";
// The Windows desktop app (docs/app-plan.md step 4) as a GitHub release asset. null until the
// first signed release exists; then the download page can link to it. Set it to the asset URL
// of that release (.../releases/download/v<version>/clause-x-ray-<version>-windows-x64.zip).
export const WINDOWS_RELEASE_URL: string | null = null;
