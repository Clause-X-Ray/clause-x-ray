// Entry point: Mantine styles and provider around the app.
// Light theme by default; "auto" follows the system setting (dark if the OS is dark).
// No fonts are loaded: Mantine's default font stack is the system font.
import "@mantine/core/styles.css";
import "@mantine/dropzone/styles.css";
import "./styles.css";

import { createTheme, MantineProvider } from "@mantine/core";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { App } from "./App";

const theme = createTheme({
  primaryColor: "blue",
  defaultRadius: "sm",
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <MantineProvider theme={theme} defaultColorScheme="auto">
      <App />
    </MantineProvider>
  </StrictMode>,
);
