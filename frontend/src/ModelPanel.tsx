// Browser version only: the model's state on the start screen, and the one button that
// downloads it. Nothing is requested from Hugging Face until that button is clicked
// (client.ts, modelStore.ts); until the model is ready, StartScreen keeps upload and text
// field disabled.
//
// The notice says what the click does before it is clicked: about 110 MB, loaded once from
// Hugging Face, which sees the IP address, then kept in this browser. A stored model is
// started from the cache without asking; a small line then says so and offers to remove it.
//
// Every state's root carries lang="de": not translated yet, so in the English interface the
// panel stays marked as German for screen readers and browsers, also once the start screen
// around it is translated (CONTRIBUTING.md, "Translating"). Remove it with the translation.
import { Button, Progress } from "@mantine/core";

import type { ModelState } from "./browser/client";
import { MODEL_SIZE_MB } from "./browser/config";
import { InfoIcon } from "./icons";
import { HOST_NAME } from "./privacy";

interface Props {
  state: ModelState;
  onDownload: () => void;
  onRemove: () => void;
}

/** 110_412_345 -> "110 MB" (decimal megabytes, as export.json's sizes are reported). */
export function megabytes(bytes: number): string {
  return `${Math.round(bytes / 1e6).toLocaleString("de-DE")}\u00a0MB`;
}

export function ModelPanel({ state, onDownload, onRemove }: Props) {
  const button = (
    <Button onClick={onDownload} variant="default">
      Modell herunterladen (ca. {MODEL_SIZE_MB}&nbsp;MB)
    </Button>
  );

  switch (state.kind) {
    case "checking":
      return (
        <p className="cx-note" role="status" lang="de">
          Prüfe, ob das Modell bereits in diesem Browser gespeichert ist …
        </p>
      );
    case "absent":
      return (
        <div className="cx-notice" lang="de" role="region" aria-label="Modell herunterladen">
          <InfoIcon />
          <div>
            <p className="cx-notice-title">Zuerst das Modell herunterladen</p>
            <p>
              Diese Web-Version wertet Ihr Dokument direkt in Ihrem Browser aus. Dafür wird einmal
              das Modell geladen, ca. <span className="cx-mono">{MODEL_SIZE_MB}&nbsp;MB</span>,
              von {HOST_NAME}; dabei erfährt {HOST_NAME} Ihre IP-Adresse. Danach ist das Modell
              in diesem Browser gespeichert und wird nicht erneut geladen. Ihr Dokument wird nie
              hochgeladen.
            </p>
            <div style={{ marginTop: 12 }}>{button}</div>
          </div>
        </div>
      );
    case "downloading": {
      const pct = state.total > 0 ? Math.min(100, (100 * state.loaded) / state.total) : 0;
      return (
        <div className="cx-notice" lang="de" role="status" aria-live="polite">
          <InfoIcon />
          <div style={{ flex: 1 }}>
            <p className="cx-notice-title">Modell wird heruntergeladen …</p>
            <Progress value={pct} aria-label="Fortschritt des Downloads" mt={8} mb={8} />
            <p className="cx-mono cx-muted">
              {state.total > 0 ? `${megabytes(state.loaded)} von ${megabytes(state.total)}` : "Verbinde …"}
            </p>
          </div>
        </div>
      );
    }
    case "loading":
      return (
        <p className="cx-note" role="status" lang="de">
          Modell wird aus dem Browser-Speicher geladen …
        </p>
      );
    case "ready":
      return (
        <p className="cx-note" role="status" lang="de">
          Modell geladen{state.bytes > 0 ? <> ({megabytes(state.bytes)} in diesem Browser gespeichert)</> : null}.{" "}
          <button type="button" className="cx-link" onClick={onRemove}>
            Modell aus dem Browser entfernen
          </button>
        </p>
      );
    case "error":
      return (
        <div className="cx-notice" lang="de" data-tone="error" role="alert">
          <InfoIcon />
          <div>
            <p className="cx-notice-title">Das Modell ist nicht bereit</p>
            <p>{state.message}</p>
            <div style={{ marginTop: 12 }}>{button}</div>
          </div>
        </div>
      );
    case "unsupported":
      return (
        <div className="cx-notice" lang="de" data-tone="error" role="alert">
          <InfoIcon />
          <div>
            <p className="cx-notice-title">Das Modell kann hier nicht laufen</p>
            <p>{state.message}</p>
          </div>
        </div>
      );
  }
}
