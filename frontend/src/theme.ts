// Design tokens and the Mantine theme, translated from the Stitch design system
// ("Clause X-ray, Radiograph Legal Reader": stitch/.../clause_x_ray_design_system.md).
//
// How it fits together: the colour tokens of both schemes become CSS variables (--cx-*) in
// cssVariablesResolver, under Mantine's light and dark selectors, so every component and
// styles.css read one set of names and the scheme switch is pure CSS. Mantine's own
// variables (body, text, dimmed, borders, the "default" and primary button colours) are
// pointed at the same tokens, so Mantine components match without per-component styling.
//
// Rules from the design that this file enforces: flat (no shadows, no gradients), system
// fonts only (no web fonts: the page loads nothing from outside), monospace only for
// measurement labels (class "cx-mono" in styles.css), 1px hairline borders.
import { Button, createTheme, type CSSVariablesResolver, type MantineColorsTuple } from "@mantine/core";

// Colour tokens of the design, both schemes. Only the ones the app uses are listed.
const light = {
  primary: "#003F63",
  "on-primary": "#FFFFFF",
  // Hover of the primary button: the design's primary-container, white text on it is 7.7:1.
  "primary-hover": "#23577D",
  surface: "#F6FAFF",
  "surface-lowest": "#FFFFFF",
  "surface-low": "#EBF5FF",
  "surface-container": "#E2F0FD",
  "surface-high": "#DCEAF7",
  "on-surface": "#101D26",
  "on-surface-variant": "#41474E",
  outline: "#6E747B",
  "outline-variant": "#C1C7CF",
  "surface-variant": "#DDE3EB",
  "inverse-surface": "#25323C",
  "inverse-on-surface": "#E5F2FF",
  tertiary: "#543600",
  error: "#BA1A1A",
  "error-container": "#FFDAD6",
  "on-error-container": "#93000A",
  // Logo lockup colours (the logo sheet's light panel).
  "logo-ink": "#0E1A24",
  "logo-accent": "#1D5872",
  // Background grid (BackgroundGrid.tsx): outline-variant lines, very faint; every 5th line
  // a little stronger; the "lamp" near the pointer uses outline, still faint. Lines only,
  // never under text (content sits on solid surfaces).
  "grid-minor": "rgba(193, 199, 207, 0.25)",
  "grid-major": "rgba(193, 199, 207, 0.5)",
  "grid-lamp-minor": "rgba(110, 116, 123, 0.22)",
  "grid-lamp-major": "rgba(110, 116, 123, 0.4)",
};

const dark: typeof light = {
  primary: "#9CCBF7",
  "on-primary": "#003351",
  // Not in the design (its primary-container is too dark for the dark on-primary text):
  // a lighter step of the primary, on-primary on it is 9.4:1.
  "primary-hover": "#BEDDFA",
  surface: "#08151E",
  "surface-lowest": "#030F18",
  "surface-low": "#101D26",
  "surface-container": "#14212A",
  "surface-high": "#1F2B35",
  "on-surface": "#D7E4F1",
  "on-surface-variant": "#C1C7CF",
  outline: "#8B9199",
  "outline-variant": "#41474E",
  "surface-variant": "#41474E",
  "inverse-surface": "#D7E4F1",
  "inverse-on-surface": "#25323C",
  tertiary: "#F2BE72",
  error: "#FFB4AB",
  "error-container": "#93000A",
  "on-error-container": "#FFDAD6",
  "logo-ink": "#E6EEF4",
  "logo-accent": "#3D8EB0",
  "grid-minor": "rgba(65, 71, 78, 0.35)",
  "grid-major": "rgba(65, 71, 78, 0.7)",
  "grid-lamp-minor": "rgba(139, 145, 153, 0.2)",
  "grid-lamp-major": "rgba(139, 145, 153, 0.36)",
};

// Topic group tints, used only for small marks (Röntgenbild strip, swatches, badge dots),
// never for text. Keyed by the group ids the API sends (app/topics.py); an unknown group
// falls back to "other". WCAG 1.4.11 asks 3:1 for such marks against their surface; all
// design tints reach that on the light and dark surfaces except "Sonstiges" (#94A0AB) in
// light mode (2.4:1 on the strip track): there it is darkened to #808E9B (3.0:1), same hue.
const TOPIC_TINTS: Record<string, { light: string; dark: string }> = {
  withdrawal: { light: "#6B8EAE", dark: "#6B8EAE" },
  payment: { light: "#5E8B7E", dark: "#5E8B7E" },
  delivery: { light: "#7D8CA3", dark: "#7D8CA3" },
  warranty: { light: "#9C7A54", dark: "#9C7A54" },
  liability: { light: "#A86464", dark: "#A86464" },
  personalData: { light: "#6D7A99", dark: "#6D7A99" },
  contract: { light: "#5C7D99", dark: "#5C7D99" },
  law: { light: "#7A748E", dark: "#7A748E" },
  other: { light: "#808E9B", dark: "#94A0AB" },
};

/** CSS colour of a topic group's tint (a variable, so it follows the colour scheme). */
export function topicColor(groupId: string): string {
  return `var(--cx-topic-${groupId in TOPIC_TINTS ? groupId : "other"})`;
}

function tokens(scheme: "light" | "dark"): Record<string, string> {
  const t = scheme === "light" ? light : dark;
  const vars: Record<string, string> = {};
  for (const [name, value] of Object.entries(t)) vars[`--cx-${name}`] = value;
  for (const [id, tint] of Object.entries(TOPIC_TINTS)) vars[`--cx-topic-${id}`] = tint[scheme];
  // Mantine's own variables, pointed at the design's tokens.
  Object.assign(vars, {
    "--mantine-color-body": t.surface,
    "--mantine-color-text": t["on-surface"],
    "--mantine-color-bright": t["on-surface"],
    // Secondary text: on-surface-variant is 8.5:1 (light) and 10:1 (dark) or more on every
    // surface of the design, well above WCAG AA.
    "--mantine-color-dimmed": t["on-surface-variant"],
    "--mantine-color-placeholder": t.outline,
    "--mantine-color-anchor": t.primary,
    "--mantine-color-error": t.error,
    "--mantine-color-default": t["surface-lowest"],
    "--mantine-color-default-hover": t["surface-low"],
    "--mantine-color-default-color": t["on-surface"],
    "--mantine-color-default-border": t["outline-variant"],
    "--mantine-primary-color-filled": t.primary,
    "--mantine-primary-color-filled-hover": t["primary-hover"],
    "--mantine-primary-color-light": t["surface-container"],
    "--mantine-primary-color-light-hover": t["surface-high"],
    "--mantine-primary-color-light-color": t.primary,
  });
  return vars;
}

export const cssVariablesResolver: CSSVariablesResolver = () => ({
  variables: {},
  light: tokens("light"),
  dark: tokens("dark"),
});

// A 10-shade tuple around the design's primary, for the few places Mantine picks a shade
// itself (focus ring, loaders). Shade 7 is the light primary, shade 2 the dark one.
const xray: MantineColorsTuple = [
  "#E8F3FD",
  "#CFE5FA",
  "#9CCBF7",
  "#6BAEE8",
  "#3F8DCB",
  "#2470A6",
  "#23577D",
  "#003F63",
  "#00334F",
  "#00263C",
];

const SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
export const MONO = "ui-monospace, SFMono-Regular, Consolas, monospace";

export const theme = createTheme({
  colors: { xray },
  primaryColor: "xray",
  primaryShade: { light: 7, dark: 2 },
  fontFamily: SANS,
  fontFamilyMonospace: MONO,
  headings: {
    fontFamily: SANS,
    fontWeight: "600",
    sizes: {
      h1: { fontSize: "2rem", lineHeight: "2.5rem" }, // headline-lg
      h2: { fontSize: "1rem", lineHeight: "1.5rem" }, // title-md (section headings)
      h3: { fontSize: "1rem", lineHeight: "1.5rem" },
    },
  },
  // Design radii: 2 / 4 / 6 / 8 px; 4 px is the default for controls and cards.
  radius: { xs: "2px", sm: "4px", md: "6px", lg: "8px", xl: "8px" },
  defaultRadius: "sm",
  // Flat: no shadows anywhere.
  shadows: { xs: "none", sm: "none", md: "none", lg: "none", xl: "none" },
  focusRing: "auto",
  cursorType: "pointer",
  components: {
    // The filled (primary) button in the design's primary colours in both schemes. Mantine
    // would put white text on it, which fails on the light-blue dark-scheme primary.
    Button: Button.extend({
      vars: (_theme, props) =>
        (props.variant ?? "filled") === "filled"
          ? {
              root: {
                "--button-bg": "var(--cx-primary)",
                "--button-hover": "var(--cx-primary-hover)",
                "--button-color": "var(--cx-on-primary)",
                "--button-bd": "1px solid var(--cx-primary)",
              },
            }
          : { root: {} },
    }),
  },
});
