# App plan

The goal of the app: **understand an AGB in seconds.** A user uploads the terms and conditions of a shop. The app splits them into clauses, tags each clause with its topic and shows what to read first. Everything runs locally: no clause leaves the machine.

The app is built in steps. Each step is small enough to review on its own, and later steps depend on model work that is not done yet.

| Step | What the user gets | Depends on | Status |
|---|---|---|---|
| 1 | Upload a shop AGB, see it classified and jump to the important parts; download button | gbert-base (done) | in progress |
| 2 | Other AGB types: services, subscriptions, platforms | new topics (topic judge, notebook 05; frozen-encoder head) | planned |
| 3 | "Read carefully" highlights and personal notes | a validated risk signal (`void` in AGB-DE is weak) | planned |
| 4 | Downloadable offline desktop app (Windows, Linux) | steps 1-2, ONNX export | planned |
| 5 | Free public web version | step 1 (5a), ONNX export (5b) | planned |

---

## Principles

- **Simple and calm.** Plain components, no decorative effects: no emojis, no glowing borders, no gradients, no animations beyond what the components do by default. Light theme by default, dark theme follows the system.
- **The document stays in front.** Classification is a way to navigate the text, not a replacement for it. The user should get to the right paragraph faster, then read it.
- **Honest about uncertainty.** Clauses the model is unsure about are marked as such. The completeness list is a checklist, not legal advice.
- **Local only.** The UI loads no external resources (no web fonts, CDNs or analytics), the API makes no outgoing requests, and uploaded text is never stored or logged.

## Stack

- **Backend:** FastAPI in `src/clause_xray/app/` (Python, next to the model code). Serves the API and, in production, the built frontend. Started with `uv run --group app --group encoder clause-xray serve` (`encoder` brings PyTorch and transformers for the model).
- **Model:** the fine-tuned gbert-base (`models/gbert-base-seed43/`, chosen by validation in notebook 03), loaded once at startup and run on CPU.
- **Clause splitting:** `collect.extract.split_clauses`, the splitter already used for the collected AGB (titles from headings, one clause per paragraph, as in AGB-DE).
- **Frontend:** React + TypeScript + Vite + [Mantine](https://mantine.dev) in `frontend/`. Mantine was chosen for a complete set of sober components (dropzone, tabs, badges, scroll areas) that need little custom styling.
- **Desktop (step 4):** Tauri wraps the same frontend; the model runs as ONNX in a bundled local service.

---

## Step 1: shop AGB, classified (current)

### What the user sees

1. **Start screen.** One sentence on what the app does, a drop zone for a file (`.txt`, `.pdf`) and a text area to paste the AGB instead. A note that everything stays on this computer. A "Download app" button in the header.
2. **Result screen**, two columns:
   - **Left: overview.**
     - *Read first:* the topic groups that matter most to a customer (withdrawal, warranty, liability, payment and prices, delivery), each with its number of clauses and a link that scrolls to its first clause.
     - *All topics:* every topic group with its clause count; clicking one filters the document to that group.
     - *Not found:* topics that most shop AGB contain but this one does not seem to (completeness check), phrased as "no clause about X found", not as an error.
   - **Right: the document.** All clauses in order, each with its heading, its text and a topic badge. Clauses below 50% confidence get a quiet "unsure" marker and show the second-best topic. Clicking a clause shows its details (topic, confidence, runner-up) in place.
   - A small status line: number of clauses, time taken, model name, "processed on this computer".
3. **Download page.** Reached from the header button. Lists the planned Windows and Linux builds. Until step 4 ships, the entries say "not available yet" instead of pointing to a file, and the page explains that the web version already runs locally.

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

## Step 4: offline desktop app (planned)

- Export gbert to ONNX with int8 quantization and re-check accuracy and speed.
- Package with Tauri: the frontend plus a local service with the ONNX model. Windows installer and Linux AppImage.
- Prove "offline": a visible "0 external requests" status and a test with the network disabled.
- The download page then points to the release files.

## Step 5: free public web version (planned)

A public link for the demo, at no cost. Two stages:

- **5a, quick demo: the step 1 app on a free Hugging Face Space** (Docker, CPU). Needs a Dockerfile and the model uploaded; no code changes. Limits: the free Space sleeps when idle (slow first request after a pause), and uploaded text is processed on that server, so the page must say so instead of "stays on this computer".
- **5b, final: everything in the browser, static hosting** (Vercel, Netlify, Cloudflare Pages or GitHub Pages). The int8 ONNX model from step 4 (about 110 MB) is published on the Hugging Face Hub and loaded by the browser once, then cached; inference runs with onnxruntime-web or transformers.js. The clause splitter is ported to TypeScript (with the Python tests as reference cases). The text never leaves the browser, there is no server to sleep or pay for, and 5a can then be retired.
- Why not the step 1 backend on Vercel: PyTorch plus the 440 MB model exceeds what serverless functions are made for (bundle size, model reload on every cold start).
- Check the free tiers' current limits and terms right before deploying; they change.
