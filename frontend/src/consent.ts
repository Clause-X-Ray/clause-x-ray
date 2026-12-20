// Consent for the hosted web version (Hugging Face Space), remembered per browser.
// Only the hosted mode asks (App.tsx); the local app never shows the dialog.
//
// The key carries a version: when the dialog text changes in a way the user should see again
// (another host, new terms), raise CONSENT_VERSION and everyone is asked again. Storage can
// be blocked (private windows, strict settings) or throw; then consent lives for this page
// load only and the next visit asks again. Asking once too often is fine, assuming consent
// that was never given is not.

export const CONSENT_VERSION = 1;
const KEY = "clause-xray:hosted-consent";

export function hasStoredConsent(): boolean {
  try {
    return window.localStorage.getItem(KEY) === String(CONSENT_VERSION);
  } catch {
    return false;
  }
}

export function storeConsent(): void {
  try {
    window.localStorage.setItem(KEY, String(CONSENT_VERSION));
  } catch {
    // Not stored: the user is asked again on the next visit.
  }
}
