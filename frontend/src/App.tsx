// App shell: header with the "Download app" button, and the three screens.
// Screens: start (upload), result (overview + document), download page.
// The download page has its own URL hash (#download) so the browser back button works;
// no router library is needed for two places.
import { AppShell, Button, Container, Group, Text, UnstyledButton } from "@mantine/core";
import { useEffect, useState } from "react";

import type { ClassifyResult } from "./api";
import { DownloadPage } from "./DownloadPage";
import { ResultView } from "./ResultView";
import { StartScreen } from "./StartScreen";

function useHash(): [string, (h: string) => void] {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const onChange = () => setHash(window.location.hash);
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  const go = (h: string) => {
    window.location.hash = h;
  };
  return [hash, go];
}

export function App() {
  const [hash, go] = useHash();
  // The result lives in memory only: reloading the page forgets the document.
  const [result, setResult] = useState<ClassifyResult | null>(null);
  // Pasted text lives here, not in the start screen, so "New document" brings it back for
  // editing and retrying instead of an empty field. Memory only, like the result.
  const [draft, setDraft] = useState("");
  const onDownload = hash === "#download";

  const home = () => {
    go("");
    window.scrollTo({ top: 0 });
  };

  return (
    <AppShell header={{ height: 60 }} padding="md">
      <AppShell.Header>
        <Container size="xl" h="100%">
          <Group h="100%" justify="space-between" wrap="nowrap">
            <UnstyledButton onClick={home} aria-label="Clause X-ray, start page">
              <Text fw={700} size="lg">
                Clause X-ray
              </Text>
            </UnstyledButton>
            <Button variant="default" onClick={() => go("download")}>
              Download app
            </Button>
          </Group>
        </Container>
      </AppShell.Header>

      <AppShell.Main>
        <Container size="xl">
          {onDownload ? (
            <DownloadPage onBack={home} />
          ) : result ? (
            <ResultView result={result} onNew={() => setResult(null)} />
          ) : (
            <StartScreen onResult={setResult} text={draft} onTextChange={setDraft} />
          )}
        </Container>
      </AppShell.Main>
    </AppShell>
  );
}
