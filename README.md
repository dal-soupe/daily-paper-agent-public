# Daily Paper Agent Public

`Daily Paper Agent Public` is a lightweight, public-friendly version of the paper digest workflow.

It searches recent arXiv papers for the topics you care about, writes a short English summary for each new paper, and can commit the results back to the repository with GitHub Actions.

## Why This Public Version Exists

This repository is designed for public reuse:

- No private network dependency
- No self-hosted runner requirement
- No Tailscale setup
- No hard-coded local Codex path
- No personal author preferences or private endpoints

The default setup is intentionally simple.

## Minimal Setup

You only need to do **two things**:

1. Add one GitHub secret:
   - `OPENAI_API_KEY`
2. Edit the `topics` list in `paper_agent/config.json` if you want different research directions

Everything else already has sensible defaults.

## What It Does

- Searches arXiv by configurable topic queries
- Deduplicates papers that match multiple topics
- Generates structured English summaries with an OpenAI-compatible API
- Can summarize a single paper from a local file or URL
- Saves reports under `research_updates/`
- Commits new reports back to the repo automatically

## Project Layout

```text
daily-paper-agent-public/
├── .github/workflows/daily_digest.yml
├── paper_agent/
│   ├── config.json
│   ├── data/seen_papers.json
│   ├── __init__.py
│   └── run_digest.py
├── research_updates/
├── scripts/
│   └── push_updates.sh
├── README.md
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd daily-paper-agent-public
```

### 2. Add your API key

Local run:

```bash
export OPENAI_API_KEY=your_api_key_here
```

GitHub Actions:

1. Open `Settings -> Secrets and variables -> Actions`
2. Add a new repository secret:
   - `OPENAI_API_KEY`

### 3. (Optional) Change topics

Edit `paper_agent/config.json`.

The public default topics are:

- LLM training and alignment systems
- LLM inference and serving optimization
- Privacy-preserving ML systems

If you do nothing, the repo can already run with these defaults.

### 4. Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m paper_agent.run_digest
```

If you only want to test the search pipeline without calling an LLM:

```bash
python -m paper_agent.run_digest --skip-llm
```

If you want to summarize a single paper from a local file:

```bash
python -m paper_agent.run_digest --paper-file /path/to/paper.pdf
```

If you want to summarize a single paper from a URL:

```bash
python -m paper_agent.run_digest --paper-url https://arxiv.org/abs/2501.01234
```

Optional for single-paper mode:

```bash
python -m paper_agent.run_digest --paper-file /path/to/notes.txt --paper-title "Custom Paper Title"
```

## The Only Config Most Users Need

In `paper_agent/config.json`, most users only need to care about:

- `topics`
- `history_days`
- `max_papers_per_run`
- `summary_sections`

Recommended defaults are already included.

## Optional Advanced Config

The config also supports:

- `llm.provider`
- `llm.model`
- `llm.base_url`
- `llm.wire_api`
- `llm_search_report.enabled`

But these are optional.

By default:

- provider: `openai`
- base URL: OpenAI default
- summary backend: regular API call
- summary language: English
- extra `_llm` scouting report: disabled

That keeps setup simple and stable for public users.

## GitHub Actions

The workflow file is `.github/workflows/daily_digest.yml`.

It uses:

- `ubuntu-latest`
- a standard Python setup
- `workflow_dispatch` for manual runs

No self-hosted runner is required.

By default, the public template does **not** auto-run every day. It only supports manual runs, so the template repo itself stays quiet.

If you want your own derived repo to run automatically, add a `schedule` block back into `.github/workflows/daily_digest.yml`, for example:

```yaml
on:
  workflow_dispatch:
  schedule:
    - cron: "5 9 * * *"
      timezone: "Asia/Shanghai"
```

## Publish Your Own Public Repo

If `gh` is installed and authenticated, you can create a public repo directly:

```bash
gh repo create daily-paper-agent-public --public --source . --remote origin --push
```

Or create the repo in the GitHub web UI and then run:

```bash
git remote add origin <your-repo-url>
git push -u origin main
```

## Notes

- Do not commit real API keys into `config.json`
- Keep credentials in environment variables or GitHub secrets
- The public workflow is designed to be easy to fork and customize
