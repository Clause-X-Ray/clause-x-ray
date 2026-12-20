# Deploy the hosted version to a Hugging Face Space

**Not in use (2026-12-20):** Docker Spaces need a paid Hugging Face plan, so the public
version is the in-browser build on Vercel ([deploy-vercel.md](deploy-vercel.md)). This setup is
kept for a later paid Space; its workflow only runs when started by hand.

The hosted version (app plan step 5a) is the normal app in `hosted` mode, running as a
Docker Space. Text entered there is sent to the Space and processed there; the app shows a
consent dialog and says so.

How it fits together:

- **Model repo** `clause-x-ray/gbert-base-agb`: the fine-tuned model plus a model card
  (CC-BY-SA 4.0, like AGB-DE). Uploaded once by hand with `clause-xray publish-model`.
- **Space** `clause-x-ray/clause-x-ray`: the app sources of one commit plus the Space card
  (`deploy/hf-space/README.md`). The Space builds the last stage of the `Dockerfile`
  (`space`), which downloads the model from the model repo at build time and runs
  `clause-xray serve` on port 7860 with `CLAUSE_XRAY_DEPLOYMENT=hosted`.
- **Deploy** `.github/workflows/deploy-space.yml` (manual only): runs ruff, the tests and the
  frontend build, then deploys that commit to the Space.

## One-time setup

1. **Organization.** Create the Hugging Face organization `clause-x-ray`
   (huggingface.co/organizations/new).
2. **Write token for yourself.** Create a token with write access to the organization
   (Settings, Access Tokens), then log in once on this computer:

       uv run --group encoder hf auth login

3. **Model.** Stage it and look at the folder (dry run, nothing is uploaded):

       uv run --group app --group encoder clause-xray publish-model

   This writes `runs/hf-model/` with the four model files and `README.md` (the model card).
   If it looks right, upload (about 440 MB, a few minutes):

       uv run --group app --group encoder clause-xray publish-model --upload

4. **Token for GitHub Actions.** Create a fine-grained token with write access to the Space
   repo `spaces/clause-x-ray/clause-x-ray` only. In the GitHub repo: Settings, Environments, create
   `hf-space`, add the secret `HF_TOKEN`.
5. **First deploy.** Either run the workflow "Deploy Space" by hand (Actions tab, Run
   workflow) or deploy from this computer:

       uv run --group app --group encoder clause-xray deploy-space            # dry run: runs/hf-space/
       uv run --group app --group encoder clause-xray deploy-space --upload

   The first upload creates the Space (Docker). The build takes about 10 minutes
   (PyTorch CPU wheels, frontend build, model download).
6. **Check.** Open the Space page and the direct URL (`https://clause-x-ray-clause-x-ray.hf.space`):
   the consent dialog appears, `/api/health` reports `"deployment": "hosted"`.

## Later updates

Run the workflow "Deploy Space (manual)" by hand. To change the model, upload a new version with
`publish-model --upload`, then rebuild the Space (Settings, Factory rebuild). To pin the
model to one revision, set the Space variable `MODEL_REVISION` to a commit of the model repo.

## Custom domain

A Space can be served on your own (sub)domain, for example `agb.example.de`. This is a paid
Hugging Face feature (PRO account or Team/Enterprise organization). Space settings, Custom
Domain, then add a CNAME record for the subdomain pointing to `hf.space` at your DNS host.
The Space must be public or protected.

## Notes

- **Privacy.** The app does not store or log document text (only counts and timings).
  Hugging Face runs the infrastructure; its terms and privacy policy apply, which is what
  the consent dialog asks for.
- **Free hardware sleeps** after a while without visitors; the first request afterwards waits
  for a cold start (model load).
- **Framing.** The hosted CSP allows `https://huggingface.co` to show the app in a frame (the
  Space page does that); no other site may frame it.
- **Legal (Germany).** A public site needs an Impressum and a privacy policy before it goes
  live. Link them from the app footer.
