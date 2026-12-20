// Start screen: one sentence on what the app does, a drop zone for a .txt/.pdf file and a
// text field for pasting. Both send the document to the local API and hand the result up.
import { Alert, Button, Group, Stack, Text, Textarea, Title } from "@mantine/core";
import { Dropzone, MIME_TYPES, type FileRejection } from "@mantine/dropzone";
import { useEffect, useState } from "react";

import { classifyFile, classifyText, fetchHealth, type ClassifyResult } from "./api";

// Same limit as the backend (MAX_UPLOAD_BYTES); replaced by the server's value on load.
const DEFAULT_MAX_BYTES = 10 * 1024 * 1024;

interface Props {
  onResult: (r: ClassifyResult) => void;
  // The pasted text, kept by the parent so it survives "New document".
  text: string;
  onTextChange: (text: string) => void;
}

export function StartScreen({ onResult, text, onTextChange: setText }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [maxBytes, setMaxBytes] = useState(DEFAULT_MAX_BYTES);
  const [serverDown, setServerDown] = useState(false);

  useEffect(() => {
    fetchHealth()
      .then((h) => setMaxBytes(h.limits.max_upload_bytes))
      .catch(() => setServerDown(true));
  }, []);

  const run = async (call: () => Promise<ClassifyResult>) => {
    setBusy(true);
    setError(null);
    try {
      onResult(await call());
      window.scrollTo({ top: 0 });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const onReject = (rejections: FileRejection[]) => {
    const err = rejections[0]?.errors[0];
    if (err?.code === "file-too-large") {
      setError(`The file is larger than ${Math.round(maxBytes / (1024 * 1024))} MB.`);
    } else if (err?.code === "too-many-files") {
      setError("Upload one file at a time.");
    } else {
      setError("Only .txt and .pdf files are supported.");
    }
  };

  return (
    <Stack maw={760} mx="auto" mt="xl" gap="lg">
      <div>
        <Title order={1}>Understand an AGB in seconds</Title>
        <Text c="dimmed" mt="xs">
          Upload the terms and conditions (AGB) of an online shop. The app splits them into
          clauses, tags each clause with its topic and shows you what to read first.
        </Text>
      </div>

      {serverDown && (
        <Alert color="red" variant="light" title="The local server does not answer">
          Start it with <code>uv run --group app --group encoder clause-xray serve</code> and
          reload this page.
        </Alert>
      )}

      {/* Errors above both inputs, next to the drop zone: a rejected file is reported where
          it was dropped, not below the text field and possibly out of view. */}
      {error && (
        <Alert color="red" variant="light" title="Could not classify the document">
          {error}
        </Alert>
      )}

      <Dropzone
        onDrop={(files) => files[0] && run(() => classifyFile(files[0]))}
        onReject={onReject}
        accept={{ [MIME_TYPES.pdf]: [".pdf"], "text/plain": [".txt"] }}
        maxSize={maxBytes}
        multiple={false}
        loading={busy}
      >
        <Stack align="center" gap={4} py="xl" style={{ pointerEvents: "none" }}>
          <Dropzone.Accept>
            <Text fw={500}>Drop the file to classify it</Text>
          </Dropzone.Accept>
          <Dropzone.Reject>
            <Text fw={500}>Only one .txt or .pdf file</Text>
          </Dropzone.Reject>
          <Dropzone.Idle>
            <Text fw={500}>Drop an AGB file here, or click to choose one</Text>
          </Dropzone.Idle>
          <Text size="sm" c="dimmed">
            .txt or .pdf with selectable text, up to {Math.round(maxBytes / (1024 * 1024))} MB
          </Text>
        </Stack>
      </Dropzone>

      <Textarea
        label="Or paste the text"
        placeholder="Allgemeine Geschäftsbedingungen ..."
        autosize
        minRows={6}
        maxRows={16}
        value={text}
        onChange={(e) => setText(e.currentTarget.value)}
        disabled={busy}
      />
      <Group justify="flex-end">
        <Button onClick={() => run(() => classifyText(text))} disabled={!text.trim()} loading={busy}>
          Classify text
        </Button>
      </Group>

      <Text size="sm" c="dimmed">
        Everything stays on this computer: the document is processed by a local model, never
        uploaded to the internet, never saved and never logged. The app currently knows shop
        AGB (online shops selling goods).
      </Text>
    </Stack>
  );
}
