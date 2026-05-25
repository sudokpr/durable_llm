# LLM Router

Lightweight LLM orchestration framework for personal automation scripts. Built for reliable long-running usage of Gemini models in cron jobs, automation pipelines, and future AI infrastructure.

## Features

- **Automatic Model Fallback**: Gracefully survives Gemini API rate limits by retrying and falling back across models
- **Durable Batch Jobs**: Queue-based jobs persisted to disk, automatically retried after rate limit windows
- **Local Quota Tracking**: Track RPM/TPM/RPD per model with SQLite
- **YAML Configuration**: Simple, human-readable config for API keys, model ladder, retry behavior
- **Both Library and CLI**: Use as a Python library or command-line tool
- **Extensible Architecture**: Designed for future providers, modalities (image/TTS), and integrations

## Installation

```bash
# Create virtual environment
uv venv .venv
source .venv/bin/activate  # or `\.venv\Scripts\Activate.ps1` on Windows

# Install in editable mode
uv pip install -e .
```

## Quick Start

### 1. Initialize Config

```bash
# Create default config at ~/.llm_router/config.yaml
uv run llm-router init-config

# Or specify custom location
uv run llm-router init-config --config /path/to/config.yaml
```

### 2. Set API Key

Add to your config.yaml:
```yaml
api_key: "your-gemini-api-key"
```

Or set environment variable:
```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

### 3. Generate Text

```bash
# CLI mode
uv run llm-router generate "Explain quantum computing in simple terms"

# Library mode
```

python
from llm_router import generate_text

result = generate_text(
    prompt="Summarize this article",
    preferred_model="gemini-3-flash"
)
print(result.text)
```

## Configuration

Default location: `~/.llm_router/config.yaml`

```yaml
api_key: "${GEMINI_API_KEY}"

models:
  - name: gemini-3-flash
    rpm: 5
    tpm: 250000
    rpd: 20
    enabled: true
    tier: premium
    quality_rank: 9
    cost_preference: 3
    fallback_priority: 1
    intended_use: high-quality reasoning

  - name: gemini-2.5-flash-lite
    rpm: 10
    tpm: 250000
    rpd: 20
    enabled: true
    tier: standard
    quality_rank: 5
    cost_preference: 7
    fallback_priority: 3
    intended_use: cheap preprocessing

  # ... more models

retry:
  max_retries: 3
  initial_delay: 1.0
  max_delay: 60.0
  exponential_base: 2.0
  jitter: true

jobs:
  path: ~/.llm_router/jobs
  max_concurrent: 5
  retry_wait_base: 30.0
  max_retries: 10

quota:
  db_path: ~/.llm_router/quota.db
  track_tokens: true
```

## CLI Commands

```bash
# Generate text
uv run llm-router generate "Your prompt here"

# Submit batch job (persisted, retried automatically)
uv run llm-router batch-submit prompt.txt

# Check job status
uv run llm-router job-status <job_id>

# List all jobs
uv run llm-router jobs

# Check quota status
uv run llm-router quota-status
uv run llm-router quota-status --model gemini-3-flash

# View metrics
uv run llm-router metrics

# Run batch worker (processes queued jobs)
uv run llm-router worker --interval 5.0
```

## Library API

### Simple Text Generation

```python
from llm_router import generate_text

result = generate_text(
    prompt="Summarize this text",
    preferred_model="gemini-3-flash",
    temperature=0.7,
    max_tokens=2048
)

if result.success:
    print(result.text)
else:
    print(f"Error: {result.error.message}")
```

### Advanced Usage with Provider

```python
from llm_router import load_config
from llm_router.providers.gemini import GeminiProvider

config = load_config()
provider = GeminiProvider(config)

# Async generation
result = await provider.generate_text(
    prompt="Your prompt",
    preferred_model="gemini-3-flash"
)

# Sync generation
result = provider.generate_text_sync(
    prompt="Your prompt"
)
```

### Batch Jobs

```python
from llm_router import submit_batch_job, get_job_status

# Submit a durable job (survives restarts, auto-retried on rate limits)
job = submit_batch_job(
    prompt="Summarize this long text...",
    preferred_model="gemini-2.5-flash",
    metadata={"source": "reddit"}
)

print(f"Job ID: {job.id}")

# Check status later
job = get_job_status(job.id)
print(f"State: {job.state.value}")
```

### Custom Worker Loop

```python
import asyncio
from llm_router import load_config
from llm_router.providers.gemini import GeminiProvider
from llm_router.jobs import JobQueue, JobWorker

config = load_config()
provider = GeminiProvider(config)
queue = JobQueue(config.jobs)
worker = JobWorker(config, provider, queue)

async def run():
    while True:
        await worker.run_once()
        await asyncio.sleep(5)

asyncio.run(run())
```

## Cron Integration

### Example: Daily Reddit Digest

```bash
# crontab -e
0 8 * * * /path/to/venv/bin/python /path/to/reddit_digest.py >> /var/log/reddit_digest.log 2>&1
```

```python
# reddit_digest.py
from llm_router import load_config, submit_batch_job

config = load_config()

threads = [...]  # Fetch your threads

for thread in threads:
    submit_batch_job(
        prompt=f"Summarize this Reddit thread:\n\n{thread}",
        metadata={"scheduled": "daily_digest"}
    )

print(f"Submitted {len(threads)} summarization jobs")
```

### Example: Hourly Monitoring

```bash
# crontab -e
0 * * * * /path/to/venv/bin/python /path/to/monitor.py >> /var/log/monitor.log 2>&1
```

## Rate Limit Handling

The framework handles rate limits intelligently:

1. **Local Tracking**: Tracks RPM/TPM/RPD locally per model
2. **Graceful Retry**: Waits for rate limit window to pass
3. **Model Fallback**: If rate-limited, automatically tries next model in ladder
4. **Exponential Backoff**: Retries with increasing delays
5. **Durable Jobs**: Failed jobs are persisted and retried later

The model ladder is prioritized:
1. `gemini-3-flash` (highest quality)
2. `gemini-3.5-flash`
3. `gemini-2.5-flash`
4. `gemini-2.5-flash-lite`
5. `gemini-3.1-flash-lite` (cheapest, highest limits)

## Architecture

```
llm_router/
├── config/          # YAML config loading and dataclasses
├── providers/       # Provider implementations (Gemini only for now)
│   ├── gemini.py    # Gemini API client with retry/fallback
│   └── gemini_models.py  # Model catalog with rate limits
├── quota/           # SQLite-backed local quota tracking
├── jobs/            # Durable batch job system
├── metrics/         # Metrics collection
├── logging_config.py
├── utils.py         # Utility functions
├── cli.py           # CLI interface
└── __init__.py      # Library API exports
```

## Why This Design?

### Reliable Over Performant
- Cron jobs shouldn't fail because of temporary rate limits
- Durable jobs survive restarts and quota exhaustion
- Automatic fallback means you don't need manual intervention

### Simple Over Complex
- No distributed systems complexity
- Filesystem-based persistence (no Redis/Kafka needed)
- SQLite for quota tracking (no external DB)

### Human-Readable
- YAML config anyone can edit
- Logs meant for debugging, not just compliance
- Clear error messages explaining what went wrong

## Development

```bash
# Install dev dependencies
uv sync --group dev

# Run tests
uv run pytest

# Lint
uv run ruff check .

# Format
uv run ruff format .
```

## Future Extensibility

Architecture supports future additions:
- **Providers**: Local LLMs, OpenAI, Anthropic (just add new provider classes)
- **Modalities**: Image generation, embeddings, TTS (extensible provider interface)
- **Integrations**: Telegram bots, Slack, OpenClaw tooling (via job metadata)
- **Memory**: Conversation history, persistent context (job metadata hooks)

## License

MIT