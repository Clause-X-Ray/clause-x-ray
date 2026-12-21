// Entry point: Mantine styles and provider around the app.
// The colour scheme follows the system ("auto": dark if the OS is dark); the design has no
// manual toggle. Theme and colour tokens: theme.ts. No fonts are loaded: system fonts only.
// Texts: i18n/ (German, English), bundled, never fetched.
import "@mantine/core/styles.css";
import "@mantine/dropzone/styles.css";
import "./styles.css";
// Translations (German default, English): set up before the first render.
import "./i18n";

import { MantineProvider } from "@mantine/core";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { App } from "./App";
import { cssVariablesResolver, theme } from "./theme";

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
