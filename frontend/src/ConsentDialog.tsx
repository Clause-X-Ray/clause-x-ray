// Consent dialog of the hosted web version (Hugging Face Space); never shown in local mode.
// App.tsx opens it on the start screen until the user agrees; StartScreen keeps upload and
// paste disabled until then. Agreement is remembered per browser (consent.ts).
//
// Fair by design: two plain choices, no pre-checked box, no hidden "agree" on closing.
// Escape (or a click outside) only closes the dialog; the start screen then says why the
// inputs are off and offers to open it again. Mantine's Modal traps focus, returns it on
// close and labels the dialog with its title. Initial focus goes to the text, not to the
// "agree" button, so a stray Enter does not agree.
import { Button, Group, Modal } from "@mantine/core";

import { InfoIcon } from "./icons";
import { DISCLAIMER_SHORT, HOST_NAME, HOST_PRIVACY_URL, HOST_TERMS_URL } from "./privacy";

interface Props {
  opened: boolean;
  onAgree: () => void;
  // Closed without agreeing (Escape, click outside).
  onClose: () => void;
  onDownload: () => void;
}

export function ConsentDialog({ opened, onAgree, onClose, onDownload }: Props) {
  return (
    <Modal
      opened={opened}
      onClose={onClose}
      // lang="de" on the title and the content: not translated yet, so in the English
      // interface the dialog stays marked as German for screen readers and browsers
      // (CONTRIBUTING.md, "Translating"). Remove it together with the last German text.
      title={<span lang="de">Bevor Sie ein Dokument durchleuchten</span>}
      centered
      size="lg"
      withCloseButton={false}
      classNames={{ content: "cx-dialog", header: "cx-dialog-header", title: "cx-dialog-title" }}
    >
      <div lang="de">
        <div className="cx-dialog-body" tabIndex={-1} data-autofocus>
          <p>
            <strong>Schneller und vollständig privat</strong> geht es auf Ihrem eigenen Computer:
            Dort verlässt das Dokument Ihren Computer nicht. Heute geht das mit der Anleitung auf
            GitHub (für technisch Erfahrene), später mit einer Desktop-App.
          </p>
          <p>
            Diese Web-Version läuft bei {HOST_NAME}. Ihr Dokument wird an einen Server von{" "}
            {HOST_NAME} gesendet und dort verarbeitet; die App selbst speichert es nicht. Mit
            „Zustimmen und fortfahren“ stimmen Sie den{" "}
            <a className="cx-link-inline" href={HOST_TERMS_URL} target="_blank" rel="noopener noreferrer">
              Nutzungsbedingungen<span className="cx-sr-only"> (öffnet in neuem Tab)</span>
            </a>{" "}
            und der{" "}
            <a className="cx-link-inline" href={HOST_PRIVACY_URL} target="_blank" rel="noopener noreferrer">
              Datenschutzerklärung<span className="cx-sr-only"> (öffnet in neuem Tab)</span>
            </a>{" "}
            von {HOST_NAME} zu.
          </p>
          <p className="cx-disclaimer">
            <InfoIcon size={14} />
            {DISCLAIMER_SHORT}
          </p>
        </div>
        <Group gap="sm" mt="lg">
          <Button onClick={onAgree}>Zustimmen und fortfahren</Button>
          {/* To the download page, which explains both ways (no file to download yet). */}
          <Button variant="default" onClick={onDownload}>
            Lokal ausführen
          </Button>
        </Group>
      </div>
    </Modal>
  );
}
