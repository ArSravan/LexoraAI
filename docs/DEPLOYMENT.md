# Public demo on Streamlit Community Cloud

This page explains how Lexora AI runs as a public web demo, what changes compared with the local setup, and what was and was not verified.
The local setup (Ollama on your own machine, nothing leaves it) is unchanged and remains the default.

## What is different in the public demo

| | Local (default) | Public demo |
|---|---|---|
| Language model | Ollama on your machine | a hosted, OpenAI-compatible API chosen with three secrets |
| Processes | API (`main.py`) and UI (`app.py`) | one process: `streamlit_app.py` starts the API in a background thread, then runs `app.py` |
| Storage | `storage/` in the project | a temporary folder; it is empty after every restart |
| Documents | the ones you upload | the three public sample documents are loaded and indexed when the app starts; visitors may upload up to 10 MB per file |
| Privacy | nothing leaves the machine | **the question and the passages found for it are sent to the model provider** |
| Abuse limit | none | at most 60 questions per hour for the whole app (`LEXORA_DEMO_MAX_QUESTIONS_PER_HOUR`) |

Because of the privacy row the demo must only be used with public documents, and the app says so in a banner.

## The five steps

1. **Create the embedding seed (once, on your machine).** It saves the demo a few minutes at every start.
   ```bash
   python -m scripts.build_demo_seed
   ```
   This writes `deploy_seed/embeddings.sqlite` (a few MB). Commit it together with the other changes.
2. **Get a model API key.** Create a free key at a provider with an OpenAI-compatible API (for example Groq, Google AI Studio or
   OpenRouter) and note its base URL and one model name that the provider lists. The key is a password: it goes only into Streamlit Secrets
   (step 4), never into a file of the repository.
3. **Push the repository** with the deployment files (`streamlit_app.py`, `requirements.txt`, `packages.txt`, `.streamlit/config.toml`,
   `deploy_seed/`) to GitHub.
4. **Create the app** at <https://share.streamlit.io>: *Create app*, repository `ArSravan/LexoraAI`, branch `main`, main file path
   `streamlit_app.py`. Under *Advanced settings* choose Python 3.12 and paste the Secrets (the template is
   `.streamlit/secrets.toml.example`):
   ```toml
   LEXORA_LLM_BASE_URL = "https://api.groq.com/openai/v1"
   LEXORA_LLM_API_KEY = "your key"
   LEXORA_LLM_MODEL = "a model name from your provider"
   ```
5. **Wait and check.** The first build installs PyTorch and the other packages and takes several minutes. When the app opens, the sidebar
   shows *API online* and *Hosted model*, and the page *Cases and documents* shows the demo case being indexed. Open *Dashboard*: the
   memory figure must stay clearly below 2.7 GB. Then ask the three sample questions on the page *Ask*.

Put the app URL in the README and send it to whoever asked for it.

## What was verified, and what was not

Verified in the development container, with the full test suite and a real browser (Playwright screenshots of every page, desktop and phone width):

* the hosted-model client against a stub OpenAI-compatible server (streaming, JSON mode, token usage, 429 retry, refused parameters, errors without the key);
* the single-process start: the API thread, the demo case, the seeded embedding cache, the rate limit, the masking of the key in `/settings`;
* the redesigned interface running the real `streamlit_app.py` end to end with a stub model and fast fake embeddings;
* peak memory of the whole app with the sample documents indexed: **about 1.8 GB** with the fake embedding model. The two real models add
  roughly 0.3 to 0.5 GB, so expect 2.1 to 2.3 GB. This is an estimate: the model downloads were not reachable from the container, so the real figure has to be read
  from the Dashboard after the first deployment.

**Not verified** (the Streamlit documentation does not say, or it could not be tried from here):

* that the CPU-only PyTorch wheel is installed through `--extra-index-url` by the Community Cloud installer;
* that a background thread and a local HTTP port inside the app are allowed there (the app is written so that it needs both);
* the real build time, start time and answer latency on the free tier, and whether the 2.7 GB limit is respected with the real models;
* the behaviour of the hosted model: answers can differ from the local `qwen3.5:9b` results reported in the README, because the evaluation was run locally.

## If something fails

| Symptom | Cause and fix |
|---|---|
| The build fails or runs out of space while installing | PyTorch came from the default index. Check that the first line of `requirements.txt` is the `--extra-index-url` line. |
| *This app has gone over its resource limits* | The app uses more than the free tier allows. Lower `LEXORA_MAX_UPLOAD_MB`, remove one sample document, or deploy the same code as a Hugging Face Space (Docker; the repository already has a `Dockerfile`) which gives more memory. |
| Sidebar shows *API offline* | The API thread did not start. Open *Manage app* > logs; the first error is shown in the app and logged. |
| Sidebar shows *Hosted model* in red | Wrong base URL, key or model name. *Settings* > *Test the model connection* shows the provider's message. Fix the Secrets and reboot the app. |
| *The public demo answers at most 60 questions per hour* | The shared limit was reached; it clears by itself within the hour. |
| The demo case is empty after some time | The app was restarted after hibernation (12 hours without visitors) and re-indexes on start; give it a minute. |
| Scanned pages are not read | `packages.txt` must contain `tesseract-ocr` and `tesseract-ocr-eng`. |

## Keeping it safe

* The API key lives only in Streamlit Secrets. `.streamlit/secrets.toml` is in `.gitignore`. If a key was ever committed, revoke it at the provider.
* The app copies only `LEXORA_*` secrets into its environment and the Settings page shows the key as `(set)`.
* Text inside an uploaded PDF is treated as data, never as an instruction, as in the local setup.
