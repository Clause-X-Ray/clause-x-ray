// @vitest-environment jsdom
// Impressum and Datenschutz: reachable from the footer of every page, with the operator's
// details, and a privacy text that matches the build (browser vs local).
import { MantineProvider } from "@mantine/core";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import "./i18n"; // the shared back link reads its text from the translations
import { ImpressumPage, OPERATOR, PrivacyPage } from "./LegalPages";
import type { Deployment } from "./privacy";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let root: Root;
let host: HTMLDivElement;

beforeEach(() => {
  // jsdom has no matchMedia; Mantine's colour scheme reads it.
  window.matchMedia ??= ((q: string) => ({
    matches: false,
    media: q,
    onchange: null,
    addListener: () => {},
    removeListener: () => {},
    addEventListener: () => {},
    removeEventListener: () => {},
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia;
  host = document.createElement("div");
  document.body.appendChild(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
});

function render(node: React.ReactNode) {
  act(() => root.render(<MantineProvider>{node}</MantineProvider>));
  return host.textContent ?? "";
}

describe("legal pages", () => {
  it("Impressum names the operator with address and e-mail", () => {
    const text = render(<ImpressumPage onBack={() => {}} />);
    for (const part of [OPERATOR.name, OPERATOR.street, OPERATOR.city, OPERATOR.email, "§ 5 DDG"]) {
      expect(text).toContain(part);
    }
  });

  it("the privacy text of the web version covers hosting, the model download and the cache", () => {
    const text = render(<PrivacyPage onBack={() => {}} deployment={"browser" satisfies Deployment} />);
    expect(text).toContain("Vercel");
    expect(text).toContain("Hugging Face");
    expect(text).toContain("Cache Storage");
    expect(text).toContain("keine Cookies");
    // The desktop app's PRIVACY.txt points to this page for the update check.
    expect(text).toContain("Suche nach Updates (Desktop-App)");
    expect(text).not.toContain("Sie nutzen Clause X-ray auf Ihrem eigenen Computer");
  });

  it("the local build says that it sends nothing", () => {
    const text = render(<PrivacyPage onBack={() => {}} deployment="local" />);
    expect(text).toContain("Diese Version sendet keine Daten");
    expect(text).not.toContain("Suche nach Updates");
  });

  it("the desktop app names its update check instead of claiming it sends nothing", () => {
    const text = render(<PrivacyPage onBack={() => {}} deployment="local" desktop updateCheck />);
    expect(text).not.toContain("Diese Version sendet keine Daten");
    expect(text).toContain("Die App sendet nur eine Anfrage");
    expect(text).toContain("Suche nach Updates (Desktop-App)");
    expect(text).toContain("api.github.com");
    expect(text).toContain("settings.ini");
  });

  it("the desktop app with the check off says it sends nothing", () => {
    const text = render(<PrivacyPage onBack={() => {}} deployment="local" desktop />);
    expect(text).toContain("Die Suche nach Updates ist ausgeschaltet, die App sendet keine Daten");
    expect(text).not.toContain("Die App sendet nur eine Anfrage");
  });
});
