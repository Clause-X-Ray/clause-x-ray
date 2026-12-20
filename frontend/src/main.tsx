// Entry point: Mantine styles and provider around the app.
// Light theme by default; "auto" follows the system setting (dark if the OS is dark).
// No fonts are loaded: Mantine's default font stack is the system font.
import "@mantine/core/styles.css";
import "@mantine/dropzone/styles.css";
import "./styles.css";

import { createTheme, MantineProvider, type CSSVariablesResolver } from "@mantine/core";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { App } from "./App";

const theme = createTheme({
  primaryColor: "blue",
  defaultRadius: "sm",
});

// Dimmed text (status line, "unsure" marker, notes) in a darker neutral gray than Mantine's
// default, which is below the WCAG AA 4.5:1 contrast for small text (gray.6 on white is
// 3.3:1). Light: #646b73 is 5.4:1 on white, 5.1:1 on gray.0. Dark: #a0a0a0 is 5.9:1 on the
// dark body (dark.7). Only the shade changes; the colour scheme is redesigned later.
const cssVariablesResolver: CSSVariablesResolver = () => ({
  variables: {},
  light: { "--mantine-color-dimmed": "#646b73" },
  dark: { "--mantine-color-dimmed": "#a0a0a0" },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <MantineProvider
      theme={theme}
      defaultColorScheme="auto"
      cssVariablesResolver={cssVariablesResolver}
    >
      <App />
    </MantineProvider>
  </StrictMode>,
);
