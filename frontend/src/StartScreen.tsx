// Start screen: what the app does, which documents it supports, a drop zone for a .txt/.pdf
// file and a text field for pasting. Both send the document to the API and hand the result
// up. Layout and wording follow the Stitch mockup "clause_x_ray_start".
import { Button, Stack, Text, Textarea, Title } from "@mantine/core";
import { Dropzone, MIME_TYPES, type FileRejection } from "@mantine/dropzone";
import { useState } from "react";

import { classifyFile, classifyText, type ClassifyResult } from "./api";
import { InfoIcon, UploadIcon } from "./icons";
import { DISCLAIMER_SHORT, PrivacyText, type Deployment } from "./privacy";

// Same limit as the backend (MAX_UPLOAD_BYTES), until /api/health has given the real one.
const DEFAULT_MAX_BYTES = 10 * 1024 * 1024;

interface Props {
  onResult: (r: ClassifyResult) => void;
  // The pasted text, kept by the parent so it survives "Neues Dokument".
  text: string;
  onTextChange: (text: string) => void;
  maxBytes: number | undefined;
  // /api/health failed: the server is not running (or not reachable).
  serverDown: boolean;
  deployment: Deployment;
  onDownload: () => void;
  // Hosted version without consent yet: upload and paste stay off (ConsentDialog).
  locked: boolean;
  onShowConsent: () => void;
}

export function StartScreen({
  onResult,
  text,
  onTextChange: setText,
  maxBytes = DEFAULT_MAX_BYTES,
  serverDown,
  deployment,
  onDownload,
  locked,
  onShowConsent,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const mb = Math.round(maxBytes / (1024 * 1024));

  const run = async (call: () => Promise<ClassifyResult>) => {
    setBusy(true);
    setError(null);
    try {
      onResult(await call());
    } catch (e) {
      // The API's messages are German and meant for the user; a network failure is not.
      setError(
        e instanceof TypeError
          ? "Der Server ist nicht erreichbar. Läuft die App noch?"
          : e instanceof Error
            ? e.message
            : String(e),
      );
    } finally {
      setBusy(false);
    }
  };

  const onReject = (rejections: FileRejection[]) => {
    const err = rejections[0]?.errors[0];
    if (err?.code === "file-too-large") {
      setError(`Die Datei ist größer als ${mb} MB.`);
    } else if (err?.code === "too-many-files") {
      setError("Laden Sie bitte nur eine Datei auf einmal hoch.");
    } else {
      setError("Nur .txt- und .pdf-Dateien werden unterstützt.");
    }
  };

  return (
    <div className="cx-narrow">
      <section>
        <Title order={1} id="page-title" tabIndex={-1}>
          AGB in Sekunden verstehen
        </Title>
        <p className="cx-lead">
          Laden Sie die AGB eines Online-Shops hoch. Clause X-ray durchleuchtet das Dokument:
          Es teilt die AGB in Klauseln, ordnet jeder Klausel ihr Thema zu und zeigt Ihnen, was
          Sie zuerst lesen sollten.
        </p>
      </section>

      <aside className="cx-notice" aria-label="Unterstützte Dokumente">
        <InfoIcon />
        <p>
          Derzeit werden nur deutschsprachige AGB von Online-Shops unterstützt, die Waren
          verkaufen. AGB von Abos, Dienstleistungen oder Plattformen werden noch nicht
          zuverlässig erkannt.
        </p>
      </aside>

      <Stack gap="lg">
        {serverDown && (
          <div className="cx-notice" data-tone="error" role="alert">
            <InfoIcon />
            <div>
              <p className="cx-notice-title">Der Server antwortet nicht</p>
              <p>
                Starten Sie ihn mit{" "}
                <code>uv run --group app --group encoder clause-xray serve</code> oder{" "}
                <code>docker compose up</code> und laden Sie diese Seite neu.
              </p>
            </div>
          </div>
        )}

        {locked && (
          <div className="cx-notice" role="status">
            <InfoIcon />
            <div>
              <p>
                Bitte stimmen Sie zuerst den Hinweisen zur Web-Version zu: Das Dokument wird an
                einen Server gesendet. Erst danach können Sie eine Datei hochladen oder Text
                einfügen.
              </p>
              <button type="button" className="cx-link" onClick={onShowConsent}>
                Hinweise anzeigen
              </button>
            </div>
          </div>
        )}

        {/* Errors above both inputs, next to the drop zone: a rejected file is reported
            where it was dropped, not below the text field and possibly out of view. */}
        {error && (
          <div className="cx-notice" data-tone="error" role="alert">
            <InfoIcon />
            <div>
              <p className="cx-notice-title">Das Dokument konnte nicht durchleuchtet werden</p>
              <p>{error}</p>
            </div>
          </div>
        )}

        <Dropzone
          className="cx-dropzone"
          onDrop={(files) => files[0] && run(() => classifyFile(files[0]))}
          onReject={onReject}
          accept={{ [MIME_TYPES.pdf]: [".pdf"], "text/plain": [".txt"] }}
          maxSize={maxBytes}
          multiple={false}
          loading={busy}
          disabled={locked}
          aria-label="AGB-Datei auswählen (.txt oder .pdf)"
        >
          <Stack align="center" gap={8} py={32} px="md" style={{ pointerEvents: "none", textAlign: "center" }}>
            <span className="cx-dropzone-icon">
              <UploadIcon />
            </span>
            <Dropzone.Accept>
              <Text fw={600}>Datei loslassen, um sie zu durchleuchten</Text>
            </Dropzone.Accept>
            <Dropzone.Reject>
              <Text fw={600}>Nur eine .txt- oder .pdf-Datei</Text>
            </Dropzone.Reject>
            <Dropzone.Idle>
              <Text fw={600}>AGB-Datei hierher ziehen oder klicken, um eine auszuwählen</Text>
            </Dropzone.Idle>
            <Text size="sm" c="dimmed">
              .txt oder .pdf mit markierbarem Text, bis <span className="cx-mono" style={{ whiteSpace: "nowrap" }}>{mb} MB</span>
            </Text>
          </Stack>
        </Dropzone>

        <Textarea
          label="Oder Text einfügen"
          placeholder="Allgemeine Geschäftsbedingungen …"
          classNames={{ input: "cx-input" }}
          autosize
          minRows={8}
          maxRows={16}
          value={text}
          onChange={(e) => setText(e.currentTarget.value)}
          disabled={busy || locked}
        />

        <Stack gap="md" align="flex-start">
          <Button onClick={() => run(() => classifyText(text))} disabled={locked || !text.trim()} loading={busy}>
            AGB durchleuchten
          </Button>
          <p className="cx-note">
            <PrivacyText deployment={deployment} onDownload={onDownload} /> {DISCLAIMER_SHORT}
          </p>
        </Stack>
      </Stack>
    </div>
  );
}
