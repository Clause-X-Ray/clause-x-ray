// Download page, reached from the header button. The desktop builds are step 4 of
// docs/app-plan.md; until they exist the page says so instead of linking to a file.
import { Badge, Button, Paper, Stack, Table, Text, Title } from "@mantine/core";

const BUILDS = [
  { system: "Windows", format: "Installer" },
  { system: "Linux", format: "AppImage" },
];

export function DownloadPage({ onBack }: { onBack: () => void }) {
  return (
    <Stack maw={760} mx="auto" mt="xl" gap="lg">
      <Title order={1}>Download app</Title>
      <Text>
        A desktop app for Windows and Linux is planned. It will work offline, with the model
        bundled, so no browser and no server are needed.
      </Text>

      <Paper withBorder>
        <Table verticalSpacing="sm" horizontalSpacing="md">
          <Table.Thead>
            <Table.Tr>
              <Table.Th>System</Table.Th>
              <Table.Th>Format</Table.Th>
              <Table.Th>Status</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {BUILDS.map((b) => (
              <Table.Tr key={b.system}>
                <Table.Td>{b.system}</Table.Td>
                <Table.Td>{b.format}</Table.Td>
                <Table.Td>
                  <Badge variant="light" color="gray">
                    Not available yet
                  </Badge>
                </Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </Paper>

      <Text c="dimmed" size="sm">
        You do not need to wait for it to keep your documents private: this web version
        already runs entirely on your computer. The model is loaded from your disk, the page
        loads nothing from the internet, and uploaded documents are neither saved nor logged.
      </Text>

      <div>
        <Button variant="default" onClick={onBack}>
          Back to the app
        </Button>
      </div>
    </Stack>
  );
}
