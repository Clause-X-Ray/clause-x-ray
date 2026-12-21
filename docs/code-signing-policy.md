# Code signing policy

Free code signing provided by [SignPath.io](https://about.signpath.io), certificate by [SignPath Foundation](https://signpath.org)

> **Status (2026-12-21):** applying. The repository is public and v0.2.0 is released as an unsigned pre-release (built by the workflow below); the project applies to the SignPath Foundation programme for open-source projects. Signed releases follow after approval.

This page follows the requirements of the SignPath Foundation for open-source projects ([signpath.org/terms](https://signpath.org/terms)).

## What is signed

Only release builds of the Windows desktop app, built from this repository:

- `Clause X-ray.exe` in the app folder (`clause-x-ray-<version>-windows-x64/`), signed before the folder is zipped;
- the installer `clause-x-ray-<version>-windows-x64-setup.exe`.

Nothing else is signed: no third-party programs, no development or test builds, no builds from forks or pull requests.

Every signed file is built by the GitHub Actions workflow [`.github/workflows/release-windows.yml`](../.github/workflows/release-windows.yml) on GitHub-hosted runners, from the `main` branch of this repository, started by hand; the release is tagged `v<version>`. The workflow runs the tests, builds the app (PyInstaller), signs the exe through SignPath, builds the zip and the installer from the signed folder, signs the installer, and computes SHA-256 checksums of the final files. The checksums are published with each release (`SHA256SUMS.txt`).

The product name (`Clause X-ray`) and version in the file properties of every signed file are set by the build (`scripts/build_desktop.py`) and match the release version.

## Publisher

The certificate is issued to SignPath Foundation. Windows therefore shows **SignPath Foundation** as the publisher of Clause X-ray, not the author.

## Team and roles

| Role | Who | What it means here |
|---|---|---|
| Committers (authors) | [mutabalShawandar](https://github.com/mutabalShawandar) (maintainer) | May change the code in this repository directly. |
| Reviewers | [mutabalShawandar](https://github.com/mutabalShawandar) (maintainer) | Review every contribution from outside the team (pull requests) before it is merged. |
| Approvers | [mutabalShawandar](https://github.com/mutabalShawandar) (maintainer) | Approve each signing request in SignPath, manually, for every release. |

The team is currently one person. New members are listed here before they get any of these rights.

**Multi-factor authentication** is required for every team member, both for GitHub and for SignPath.

## Privacy

Clause X-ray does not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it.

In detail: the desktop app runs the model on the user's computer and talks only to its own local server on `127.0.0.1`, with one exception: at start it asks GitHub's API (`api.github.com`) once whether a newer release exists. That request carries no document content and no data about the user beyond what any HTTPS request reveals (the IP address); if there is a newer version the app shows a link to its release page and downloads nothing itself. The check runs only if the user turned it on: the installer shows the privacy text ([`packaging/windows/PRIVACY.txt`](../packaging/windows/PRIVACY.txt)) before installing and offers the option "Automatisch nach Updates suchen"; the choice is stored in `settings.ini` in the program folder and can be changed there at any time. In the portable zip it is off. The app's own privacy page describes it as well. The app has no telemetry and no crash reporting, and it loads no fonts, scripts or other resources from the internet. A network guard in the app blocks any other outgoing connection of the app's process, and a test checks that classifying a document makes no external request. Uploaded documents are never written to disk or logged. The page that is shown in the app window is drawn by Microsoft Edge WebView2, a component of Windows; its own updates are handled by Windows. Details: [docs/app.md](app.md) ("Desktop app", "Offline").

Links in the app (for example to the source code on GitHub) open in the user's browser only when the user clicks them.
