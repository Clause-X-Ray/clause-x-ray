# App plan

The goal of the app: **understand an AGB in seconds.** A user uploads the terms and conditions of a shop. The app splits them into clauses, tags each clause with its topic and shows what to read first. Everything runs locally: no clause leaves the machine.

The app is built in steps. Each step is small enough to review on its own, and later steps depend on model work that is not done yet.

| Step | What the user gets | Depends on | Status |
|---|---|---|---|
| 1 | Upload a shop AGB, see it classified and jump to the important parts; download button | gbert-base (done) | in progress |
| 2 | Other AGB types: services, subscriptions, platforms | new topics (topic judge, notebook 05; frozen-encoder head) | planned |
| 3 | "Read carefully" highlights and personal notes | a validated risk signal (`void` in AGB-DE is weak) | planned |
| 4 | Downloadable offline desktop app (Windows first, then Linux) | step 1, ONNX export, code signing | in progress (built, not released) |
| 5 | Free public web version | step 1 (5a), ONNX export (5b) | released (5b: in the browser, clause-xray.omartra.de, v0.1.0) |
| 6 | Demo embedded in the author's website (omartra.de) | 5a (option a), 5b (option b) | planned |
| 7 | Small local AI assistant (LFM) in the desktop app | step 4 | planned |
| 8 | Community contributions and a model switcher | contributed data or models | planned |
| 9 | Topics overview: all 22 topics after an analysis, found or not found | step 1 | planned |
| 10 | "Daten und Quellen" page: datasets, labels, clauses per topic, covered sectors | step 1 | planned |
| 11 | English interface | step 1 | in progress (setup done, pages being translated) |

---

## Principles

- **Simple and calm.** Plain components, no decorative effects: no emojis, no glowing borders, no gradients, no animations beyond what the components do by default. Light theme by default, dark theme follows the system. The visual design follows the Stitch design system "Radiograph Legal Reader" (cool blue-greys, 1px hairlines, system fonts, monospace only for measurement labels), translated into a Mantine theme (`frontend/src/theme.ts`).
- **German first.** German is the default language and the reference: all visible text, topic names and API messages for the user exist in German, formal "Sie". An English interface is being added page by page (step 11); whatever is not translated yet shows in German. Impressum and Datenschutzerklärung stay German only.
- **The document stays in front.** Classification is a way to navigate the text, not a replacement for it. The user should get to the right paragraph faster, then read it.
- **Honest about uncertainty.** Clauses the model is unsure about are marked as such. The completeness list is a checklist, not legal advice.
- **Local only.** The UI loads no external resources (no web fonts, CDNs or analytics), the API makes no outgoing requests, and uploaded text is never stored or logged.

## Stack

- **Backend:** FastAPI in `src/clause_xray/app/` (Python, next to the model code). Serves the API and, in production, the built frontend. Started with `uv run --group app --group encoder clause-xray serve` (`encoder` brings PyTorch and transformers for the model).
- **Model:** the fine-tuned gbert-base (`models/gbert-base-seed43/`, chosen by validation in notebook 03), loaded once at startup and run on CPU.
- **Clause splitting:** `collect.extract.split_clauses`, the splitter already used for the collected AGB (titles from headings, one clause per paragraph, as in AGB-DE).
- **Frontend:** React + TypeScript + Vite + [Mantine](https://mantine.dev) in `frontend/`. Mantine was chosen for a complete set of sober components (dropzone, tabs, badges, scroll areas) that need little custom styling.
- **Desktop (step 4):** pywebview shows the same frontend in a native window (Edge WebView2); the FastAPI backend runs in the same process with the int8 ONNX model (onnxruntime, no PyTorch); PyInstaller packages it. See step 4 for why not Tauri.

---

## Step 1: shop AGB, classified (current)

### What the user sees

1. **Start screen.** One sentence on what the app does, a calm notice that only German shop AGB are supported, a drop zone for a file (`.txt`, `.pdf`) and a text area to paste the AGB instead. The privacy statement for the deployment mode (see step 5). Header: logo, version from `/api/health`, "So funktioniert es", "Stern geben" (GitHub link), "App herunterladen", and the DE / EN language switch (step 11).
2. **Result screen**, three parts (overview, the "Röntgenbild" document map, the document). Above them a warning if the text is probably not German (`language_warning`, the result is still shown).
   - **Left: overview.**
     - *Read first:* the topic groups that matter most to a customer (withdrawal, warranty, liability, payment and prices, delivery), each with its number of clauses and a link that scrolls to its first clause.
     - *All topics:* every topic group with its clause count; clicking one filters the document to that group.
     - *Not found:* topics that most shop AGB contain but this one does not seem to (completeness check), phrased as "no clause about X found", not as an error.
   - **Right: the document.** All clauses in order, each with its heading, its text and a topic badge. Clauses below 50% confidence get a quiet "unsure" marker and show the second-best topic. Clicking a clause shows its details (topic, confidence, runner-up) in place.
   - **Röntgenbild:** a thin strip with one mark per clause in document order, coloured by topic group, hatched when unsure; a scan line at the reading position, a ring on the selected clause. Clicking a mark jumps to the clause. One tab stop, arrow keys inside; every mark has a text name. On narrow screens it lies across the top.
   - A small status line: number of clauses, unsure clauses, time taken, model name, where it was processed.
3. **Download page.** Reached from the header button. Lists the planned Windows and Linux builds. Until step 4 ships, the entries say "not available yet" instead of pointing to a file.
4. **"So funktioniert es"**: what happens to a document, what the model knows (AGB-DE), how good it is (numbers from `docs/results.md`), limits, no legal advice, privacy, version and source.
5. **"Geplante Funktionen"**: one line per planned feature with a status ("in Arbeit" / "geplant"), only plans from this file and `new-topics-plan.md`; a "Mitwirken" link to the contributing guide (works once the repo is public and `CONTRIBUTING.md` exists).

### Topic groups

The model predicts 22 topics; the UI shows them in groups, so the overview stays short:

| Group | Topics |
|---|---|
| Withdrawal | withdrawal |
| Payment and prices | payment, prices, retentionOfTitle |
| Delivery | delivery |
| Warranty | warranty |
| Liability | liability |
| Personal data | personalData |
| Contract formation | conclusionOfContract, applicability, textStorage, contractLanguage |
| Law and disputes | applicableLaw, placeOfJurisdiction, arbitration |
| Other | age, changes, codeOfConduct, description, disposal, intellectualProperty, severability |

**Completeness check:** the 9 topics that at least 73% of the AGB-DE contracts contain: payment, conclusionOfContract, delivery, warranty, applicability, retentionOfTitle, withdrawal, prices, arbitration. A topic counts as found when at least one clause is predicted as it with confidence of 50% or more.

### API

- `POST /api/classify`: body `{"text": "..."}` or a multipart file upload (`.txt`, `.pdf`). Returns the clauses in document order (`id`, `title`, `text`, `topic`, `group`, `confidence`, `topic_2`, `confidence_2`, `unsure`), the group counts, the missing expected topics, timings and model info. Rejects empty input and inputs over a size limit with a clear message.
- `GET /api/health`: model name, whether it is loaded, version.
- No request body is logged; logs carry counts and timings only.

### Done when

- [x] The API classifies a pasted text and an uploaded `.txt` / `.pdf`, tested with a fake classifier (no model needed in tests).
- [x] The frontend builds (`npm run build`), type-checks, and shows the start screen, result screen and download page.
- [x] German UI after the Stitch design, light and dark, checked in a browser with a fake classifier (desktop, tablet, phone width).
- [x] A warning for text that is probably not German; the deployment mode decides the privacy statement.
- [ ] `clause-xray serve` serves API and built frontend on `localhost`; the browser loads nothing from outside.
- [ ] The user has tried it on a real shop AGB with the real model and is happy with the result.

### Not in step 1

Other AGB types, risk hints, notes, accounts, saving documents, the desktop build, hosting.

---

## Step 2: other AGB types (planned)

Notebook 04 showed that the 22 AGB-DE topics fit shops selling goods, but not services and subscriptions (termination, availability, user obligations). Notebook 05 checks this with a topic judge.

- **Model work first:** decide the new topics (judge results, reading the flagged clauses), write a short codebook, label 30-50 clauses per new topic, train new classifier rows on the frozen gbert encoder (old topics unchanged), evaluate on held-out shops.
- **App:** the new topics appear as their own groups (e.g. "Termination and contract term"). The completeness list depends on the kind of contract (shop, subscription, service): either chosen by the user on upload, or detected from the topics found.

## Step 3: read carefully and notes (planned)

Mark the parts a person should read slowly or write down: cancellation deadlines, automatic renewals, fees, liability limits.

- **Model work first:** AGB-DE's `void` label is weak (no published approach above F1 0.54), so a risk signal must be validated before it is shown. Options: simple rules on found topics and numbers (deadlines, amounts), or an LLM labeller measured against AGB-DE first.
- **App:** a "Read carefully" marker with a short reason, always labelled as a hint, never as a legal judgement. Personal notes per clause, kept on the device and exportable.

## Step 4: offline desktop app (in progress: built, not released)

Built for Windows (2026-12-20); how to build and run, system requirements and the release checklist are in [app.md](app.md#desktop-app-windows).

- **Model:** `clause-xray export-onnx` exports gbert to ONNX and quantizes it to int8 (dynamic quantization, onnxruntime); `clause-xray eval-onnx` compares PyTorch, ONNX fp32 and int8 on the AGB-DE test split (accuracy, macro-F1, agreement with PyTorch, ms per clause, size). The app runs it with onnxruntime and the `tokenizers` library, with the same tokenizer file, truncation (512) and batching as the PyTorch path; tests check identical token ids and identical labels for fp32. **Open:** the export and the comparison on the real model are still to be run.
- **Window and packaging: pywebview + PyInstaller instead of Tauri.** Tauri needs a Rust toolchain and the MSVC build tools on the build machine, and a separate way to bundle and start the Python model service (a sidecar). pywebview reuses the existing Python backend as it is: one process, uvicorn in a thread on a random loopback port, the window shows it, closing the window stops it. Trade-offs: a bigger download (Python, numpy, pandas and onnxruntime are bundled: about 140 MB without the model, Tauri's own shell is a few MB) and a start time of a few seconds instead of under one; in return no second language, one code path for Docker, `serve` and desktop, and the build runs with `uv` alone. PyInstaller one-folder (not one-file: faster start, fewer antivirus false positives), zipped as a portable release, plus an optional Inno Setup installer.
- **Offline proof:** a network guard in the app's process allows loopback only and counts blocked attempts; a test starts the app as packaged with the guard and an independent connection spy and classifies a sample; the built exe's `--self-test` reports the measured number of external connection attempts (0). The UI does not show a "0 external requests" badge yet: it would need a new field in `/api/health` and a frontend change; the measured number is in the self-test log.
- **Code signing via the SignPath Foundation** (user decision 2026-12-20): free for open-source projects; Windows then shows SignPath Foundation as the publisher. Prerequisites: public repository, OSI licence for the code (Apache-2.0), the fully automated build in GitHub Actions (`.github/workflows/release-windows.yml`, signing steps prepared but disabled), MFA on GitHub and SignPath, the application to SignPath, and the [code signing policy](code-signing-policy.md). **The Windows app is released signed only:** v0.1.0 ships without a desktop download; the desktop app follows in a later version once signing is approved. Update 2026-12-21: SignPath requires an existing release, so v0.2.0 goes out as an unsigned GitHub pre-release (draft from `release-windows.yml`, published by hand); the signed release follows after approval.
- **The download page** then points to the release files (`WINDOWS_RELEASE_URL` in `frontend/src/links.ts`).
- **Linux** (AppImage) later: the same Python code runs there (pywebview uses GTK/WebKit), but it needs its own build and test machine.

## Step 5: free public web version (released: 5b)

A public link for the demo, at no cost. Two stages:

- **5a, quick demo: the step 1 app on a free Hugging Face Space** (Docker, CPU). Needs a Dockerfile and the model uploaded; no code changes. Limits: the free Space sleeps when idle (slow first request after a pause), and uploaded text is processed on that server, so the page must say so instead of "stays on this computer".
- **5b, final: everything in the browser, static hosting on Vercel (released, v0.1.0, at [clause-xray.omartra.de](https://clause-xray.omartra.de)).** The int8 ONNX model from step 4 (about 110 MB) is published on the Hugging Face Hub and loaded by the browser once, after a click, then kept in the browser. The text never leaves the browser, there is no server to sleep or pay for, and 5a can then be retired. What was built (setup and commands: `docs/deploy-vercel.md`):
  - **Build-time mode.** `VITE_CLAUSE_XRAY_DEPLOYMENT=browser` gives the browser build: no `/api/health` call, no backend, no consent dialog (nothing is sent). The version is read from `pyproject.toml` at build time. Server builds are unchanged and leave the browser runtime out of their bundle (`frontend/src/browser/runtime.server.ts`).
  - **Model download only on request.** Before the model is stored, the start screen shows a notice (size, loaded once from Hugging Face, which sees the IP address, then kept in the browser) and the button "Modell herunterladen (ca. 110 MB)"; upload and text field stay off until the model is ready. No request goes to Hugging Face before the click (tested with a fetch spy and a fake worker). A stored model is started from the cache without asking ("Modell geladen", with "Modell aus dem Browser entfernen"). Errors (offline, blocked, storage full, out of memory, corrupt download) have German messages and the same button retries.
  - **Inference.** onnxruntime-web (wasm, one thread) and `@huggingface/tokenizers` in a Web Worker. Chosen over transformers.js because its loader fetches and caches models on first use on its own terms, while here the download must wait for a click, report progress, be checked against `export.json` (SHA-256 of every file) and be removable; the inference loop is a line-by-line port of the Python `OnnxClassifier` (truncation at 512 with [CLS]/[SEP], stable length sort, batches of 16, pad id from the config, softmax). Model files live in Cache Storage (`clause-xray-model`).
  - **Model on the Hub.** The same repo the desktop release build reads, `clause-x-ray/gbert-base-agb-onnx`, in the export folder's layout; `clause-xray publish-onnx` stages it (checks every file against `export.json`, writes a model card) and uploads with `--upload`. Repo and revision are build settings (`VITE_CLAUSE_XRAY_MODEL_REPO`, `VITE_CLAUSE_XRAY_MODEL_REVISION`).
  - **TypeScript ports** in `frontend/src/core/`: clause splitting, `clean_text`, `mask_entities`, `.txt` decoding (UTF-16 with or without BOM, UTF-8, Windows-1252), PDF page cleaning (text from pdf.js), the language check, the scope warning, the topic tables, the upload limits and the result overview, with the backend's German messages. `scripts/write_parity_fixture.py` writes Python input/output pairs (all strings of the Python tests, seeded random strings, hand-written encoding/PDF/error cases; no collected texts) to `frontend/src/core/__fixtures__/parity.json`; Vitest checks the ports against it and `tests/test_parity.py` fails when the fixture is stale.
  - **Hosting.** `vercel.json` builds the browser mode and sends a strict CSP (scripts and wasm from the site only, connections only to the site and the Hugging Face hosts of the download), `Referrer-Policy: no-referrer` and the usual security headers. No analytics. Deploys come only from CI (`.github/workflows/ci.yml`): production from `main`, previews for pull requests from this repository, never from forks, after ruff, pytest, typecheck, Vitest, both builds and the commit signature check passed.
  - **Open.** Multi-threaded wasm would need cross-origin isolation (COOP/COEP) and is not enabled; WebGPU is not used. The in-browser model has not been run against the real model yet: check that its results equal the desktop app's on a few AGB once the ONNX model is published.
- **Privacy statement per mode.** The backend reports where it runs (`CLAUSE_XRAY_DEPLOYMENT`, in `/api/health`); the frontend picks the text from one module, `frontend/src/privacy.tsx`. 5a runs with `hosted`: the page says the document is sent to the server and processed there, never "stays on this computer". 5b adds the third mode, `browser`, in the same module; it is set at build time, since there is no backend to ask.
- Why not the step 1 backend on Vercel: PyTorch plus the 440 MB model exceeds what serverless functions are made for (bundle size, model reload on every cold start).
- Check the free tiers' current limits and terms right before deploying; they change.

## Step 6: demo embedded in the author's website (planned, plan only)

A visitor of omartra.de opens Clause X-ray as a popup over the website and tries it on an AGB, without leaving the page. Two ways, depending on which web version exists.

**(a) iframe of the hosted web version (5a), in a modal.** A button on omartra.de opens a modal with an `<iframe>` of the 5a Space.
- The simplest option: no code from the app runs on the website, the app stays as it is.
- The document is sent to the 5a server, so the app runs in `hosted` mode and shows the hosted privacy text.
- Framing must be allowed for exactly one site. **Today it is blocked:** `server.py` sends `frame-ancestors 'none'` in the CSP (no X-Frame-Options header is set). A config setting (e.g. `CLAUSE_XRAY_FRAME_ANCESTORS=https://omartra.de`) would put that origin into `frame-ancestors`, and X-Frame-Options stays unset (it cannot name an origin). Never `*`: any site could then frame the app and overlay it.
- The free Space sleeps when idle, so the first request after a pause takes about a minute: the modal shows a loading state until `/api/health` answers.
- A public server needs rate limiting (per IP, and a cap on concurrent classifications), or one visitor can keep the free CPU busy for everyone.

**(b) Embeddable script or web component with the in-browser model (5b).** omartra.de loads one script that defines `<clause-xray-demo>`; the int8 ONNX model (about 110 MB) runs in the visitor's browser.
- Nothing leaves the visitor's browser, and there is no server cost and no limit.
- A big download: load the model only when the popup is opened, with a progress bar, and let the browser cache it.
- Heavy on phones (memory, battery, download size): on small screens offer the link to the full app instead, or warn before the download.
- The shadow DOM keeps the widget's styles apart from the website's, in both directions.

**Demo extras (both options).**
- A "Beispiel-AGB laden" button that fills in a public sample text, so a visitor can try it without their own document.
- "Demo" marked clearly in the popup.
- A link to the full app and to the download page.

**Recommendation.** (a) first, because it builds directly on 5a and needs only the frame setting, a loading state and rate limiting. Then (b) once 5b exists, because it removes the server from the demo entirely.

**Done when:**
- a button on omartra.de opens the demo in a modal, and closing it returns to the page (focus back on the button, Escape closes);
- the app can be framed by `https://omartra.de` only, tested with another origin that must be refused;
- the first request after the Space slept shows a loading state, not an error;
- rate limiting is on and tested;
- the sample AGB, the "Demo" mark and the link to the full app are there;
- for (b): the model loads only on opening, with progress, and no request leaves the browser after that (checked in the network tab).

## Step 7: small local AI assistant (planned, plan only)

A small language model from Liquid AI's LFM family ("Liquid Foundation Models"; exact model to be chosen) as an assistant in the desktop app (step 4), to help the user read the AGB.

- **Offline:** it runs on the user's computer; no document text leaves the machine.
- **What it does** is decided later; the UI promises nothing beyond "helps with reading".

**Open points, to settle before it ships:**
- which model size fits (quality against speed on a laptop CPU);
- the licence of the chosen model: to be checked before shipping, nothing is assumed here;
- the runtime (e.g. ONNX, or llama.cpp with GGUF) and how it is bundled with the desktop app;
- RAM and CPU needs on a laptop without GPU, measured, next to the gbert classifier.

## Step 8: community contributions and a model switcher (planned, plan only)

Contributions are open beyond our own pipeline: training data in any language and trained model weights are welcome, made with our pipeline or with anything else. The app gets a model switcher so such models can be used side by side with ours.

**What we accept (details in CONTRIBUTING.md):**
- **Training data in any language:** clause texts with topic labels. Contributors confirm they may share the text (public terms, no personal data) and that it is offered under a licence compatible with the AGB-DE data it would be mixed with (CC-BY-SA 4.0). Data stays separate per source and language, so every model can say what it was trained on.
- **Model weights:** any architecture or training method. Required: weights in a safe format (safetensors or ONNX; no pickle files, which can run code when loaded), a model card (base model, data, languages, licence, label set), and scores on the shared test set where the language allows it.
- **Labels:** the 22 AGB-DE topics, the new topics from `docs/codebook.md`, or a documented label set of its own.

**No agent signatures:** contributions (commits, pull requests, issues, model cards) must not carry signatures or attribution of AI agents or coding assistants, e.g. `Co-Authored-By:` trailers naming an AI tool, "Generated with ..." footers or bot sign-offs. Such pull requests are not accepted until the signatures are removed. A CI check on commit messages and the pull request text can enforce this.

**Requests for other kinds of documents** (e.g. rental contracts, employment contracts, privacy policies):
- A request comes with the data: labelled examples of that document type, following the data rules above. A request without data stays a wish, not a planned feature.
- The labels must be done by the contributor, with a short description of each label (what belongs in it and what not), so the labels can be checked and the model's mistakes can be read against them.
- The maintainer trains and evaluates a model on it with the project's pipeline (split by document, not by clause, as for AGB-DE) and publishes the scores with the model.
- If the scores are good enough, the document type ships as a feature with its own, separate model in the model switcher; the shop AGB model is never retrained on other document types.
- Minimum amount of data and the quality bar for shipping: to be set before the first request is accepted.

**Model switcher:**
- A model registry (a small manifest per model: name, languages, label set, licence, source, scores) instead of the one hard-coded model folder.
- The backend loads the chosen model and reports its manifest in `/api/health`; the frontend shows the active model and lets the user switch.
- Topic names and groups come from the model's label set, so a model with other or fewer topics still renders; unknown labels show as "Sonstiges".
- Local mode only offers models that are downloaded to the computer; nothing is fetched in the background without the user choosing it.
- The language check (today: German only, English rejected) moves into the model manifest: a model declares its languages, and the app warns when the text does not match.

**Open points, to settle before it ships:**
- review process for contributed data and weights (who checks licence, data rights and scores);
- where community models are hosted (Hugging Face Hub organisation or links to the contributors' own repos);
- how the shared test set extends to other languages;
- how much RAM switching costs (one model in memory at a time, or several).

## Step 9: topics overview (planned)

After an analysis, all 22 topics in one list ("Themenübersicht"), so a reader sees at a glance which topics the AGB cover and which they do not. Useful for customers, and for shop owners who check their own AGB.

- **One row per topic**, in the group order of the overview (`app/topics.py`). A topic with clauses: a check mark, its name and its number of clauses, linked to its first clause (the same jump as "Read first"). A topic without clauses: a cross and "nicht gefunden" (English: "not found").
- **Wording: "nicht gefunden" / "not found", never "fehlt" / "missing".** The model can miss a clause or file it under a neighbouring topic, so the app only knows what it did not find. "Fehlt" reads like a legal judgement that the AGB lack something; for a shop owner checking their own AGB that is exactly the wrong message. Same principle as the completeness list ("no clause about X found").
- **Unsure clauses count as they do in the completeness check:** a topic counts as found with at least one clause at or above the unsure threshold. A topic with only unsure clauses shows "nur unsichere Zuordnung" with a link to the first one, not a check mark.
- **Not a score.** Some topics, such as `codeOfConduct` or `disposal`, only apply to some shops; a cross there is no flaw. The overview shows what was found; which topics most shop AGB contain stays the job of the "Not found" completeness list (`EXPECTED_TOPICS`).
- **No API change:** every clause already carries its topic, and the topic names come with each result (server modes) or from `frontend/src/core/topics.ts` (browser build). The counts per topic are computed in the frontend.
- **Accessibility:** check mark and cross are not the only signal: each row says "gefunden, 3 Klauseln" or "nicht gefunden" in text, and the colours are not needed to read it.

**Done when:**
- a result shows all 22 topics, each with a count and a jump link or with "nicht gefunden";
- the words "fehlt" / "missing" appear nowhere in it (a test checks the rendered text);
- a topic with only unsure clauses is not shown as found;
- it works in the server modes and in the browser build, and in German and English.

## Step 10: "Daten und Quellen" page (planned)

A page that shows what the model and the project are built on: which data, which labels, which kinds of shops. Needed so that people who want to contribute data for a new kind of document (see step 8 and CONTRIBUTING.md) can see what exists and what does not.

- **Datasets, each with source and licence:**
  - **AGB-DE** (Braun and Matthes, ACL 2024, [github.com/DaBr01/AGB-DE](https://github.com/DaBr01/AGB-DE)): 3,764 clauses from 93 German consumer contracts of online shops, labelled by experts with 22 topics, CC BY-SA 4.0. The released model is trained on it. Split by contract: 17 contracts are the test set.
  - **45 collected shops:** 2,863 clauses from 45 public German AGB collected in 2026, shops not in AGB-DE. No expert labels; used to see where the 22 topics fit and where not (`docs/results.md`, sections 3 and 4) and as the source of the new topics (`docs/codebook.md`). Their texts belong to the shops and are not published, so the page lists counts and sectors only.
- **Labels:** the 22 topics in their groups, each with a one-line description (English: `TOPIC_TEXT_EN` in `frontend/src/core/topics.ts`; German descriptions do not exist yet and are written with this page), and the new topics once they ship (`termination`, `userObligations`, see `docs/new-topics-plan.md`).
- **Clauses per topic** in AGB-DE. The numbers are computed from the data by a script and committed (for example as a small JSON file the page reads), never typed in by hand, so they can be regenerated and checked.
- **Sectors covered and not covered:**
  - AGB-DE: online shops selling goods.
  - Collected shops, by sector (`docs/results.md`, section 3): goods (sports, photo and print, small webshops, tickets, pets, energy, furniture, electronics, pharmacy, fashion), services and subscriptions (dating, airlines and rail, gyms, car sharing, SaaS and apps, education, streaming, travel), and marketplaces, insurance and groceries. Most sectors have only 1-3 shops.
  - Not covered by training data: the released model is trained on AGB-DE only, so services, software and subscriptions appear only among the unlabelled collected shops, and documents other than shop AGB, such as rental or employment contracts, not at all. The page says so plainly and links CONTRIBUTING.md.
- **Static page:** bundled text and numbers, no request, available in German and English (step 11). Linked from the footer and from "So funktioniert es".

**Done when:**
- the page lists both datasets with source, size and licence, the 22 topics with descriptions, the clauses per topic from the committed numbers, and the covered and not covered sectors;
- every number on it can be traced to `docs/results.md`, `docs/codebook.md`, the README or the committed counts file;
- it links CONTRIBUTING.md for new data.

## Step 11: English interface (in progress)

The app in English as a second language, for readers who do not read German well and for contributors. The AGB themselves stay German: the model and the language check are unchanged, so an English interface does not mean English AGB.

**Setup (done):**
- **i18next with react-i18next**, translations bundled in the app: `frontend/src/i18n/de.json` and `en.json`, set up in `frontend/src/i18n/index.ts`. No loader plugin and no request: the local app makes no outgoing requests, and the Vercel CSP allows none for this.
- **German is the default and the fallback.** A key missing (or empty) in `en.json` shows the German text, so pages can move one at a time. The browser language is not used; English is chosen with the DE / EN switch in the header and remembered in `localStorage` (`clause-xray:language`).
- **`<html lang>` follows the language** (screen reader voice, hyphenation, browser translation). Parts that are German in the English interface say so with `lang="de"`: the legal pages and their footer links for good, and the root of every page, panel and dialog that is not translated yet, until its translation removes it. The shared links inside such pages (back link, GitHub and contribute links) set their own `lang`.
- **Typed keys:** `de.json` is the source of the key types, so `t()` with an unknown key fails `npm run typecheck`. `i18n.test.ts` checks that `en.json` has no key German lacks, keeps the placeholders, and is complete for the pages already translated.
- **Topic names:** `TOPIC_TEXT_EN` (name and one-line description per topic) and `GROUP_NAMES_EN` in `frontend/src/core/topics.ts`, next to the German tables they belong to. Empty means German. The result view swaps the names by topic id (`withTopicNames`); the API keeps sending German names.
- How to add a key or translate a page: CONTRIBUTING.md, "Translating".

**Translated:**
- Shell: header, footer, skip link, tab titles, language switch, back link, GitHub and contribute links.
- Planned features: "Geplante Funktionen" (`PlannedPage.tsx`).

**Open (one good first issue each):**
- Topic names: English names and one-line descriptions of the topics and groups (`TOPIC_TEXT_EN`, `GROUP_NAMES_EN` in `core/topics.ts`).
- Start screen: `StartScreen.tsx` and the two "unreachable" messages in `App.tsx`.
- Model panel: `ModelPanel.tsx` (browser version).
- Result view: `ResultView.tsx` and the number formatting in `api.ts`.
- How it works: "So funktioniert es" (`HowItWorksPage.tsx`).
- Download page: `DownloadPage.tsx`.
- Consent dialog: `ConsentDialog.tsx` (hosted version).
- Privacy texts: the privacy and disclaimer texts in `privacy.tsx`.

**Not translated, on purpose:** Impressum and Datenschutzerklärung. They are legal texts under German law and only the German wording is checked; they show in German with `lang="de"` in both languages.

**Messages from the backend and the browser core stay German for now.** The API sends German topic and group names (`app/topics.py`), completeness labels, the language warning and the input errors (`app/analyse.py`, `app/server.py`); the browser build produces the same German texts in `frontend/src/core/analyse.ts` and `frontend/src/browser/` (parity with Python is tested). Topic and group names are replaced in the frontend by id. For the other messages a later change could send a message code next to the German text, so the frontend can translate by code; that touches the parity fixture and is not part of the good first issues.

**Done when:** every page except the legal ones is translated, `i18n.test.ts` lists all their sections as complete, and the English texts have been read by someone who did not write them.
