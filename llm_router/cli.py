"""CLI interface for LLM Router."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click

from llm_router.config import load_config, create_example_config, DEFAULT_CONFIG_PATH
from llm_router.logging_config import setup_logging, get_logger
from llm_router.providers.gemini import GeminiProvider
from llm_router.jobs import JobQueue, JobWorker, list_jobs, JobState
from llm_router.quota import QuotaTracker
from llm_router.metrics import MetricsCollector
from llm_router.jobs import get_job_status as _get_job_status

logger = get_logger(__name__)


@click.group()
@click.version_option(version="0.1.0")
def main():
    """LLM Router - Lightweight LLM orchestration framework."""
    pass


@main.command()
@click.argument("prompt", type=str)
@click.option("--model", "-m", help="Preferred model to use")
@click.option("--temperature", "-t", default=0.7, help="Sampling temperature")
@click.option("--max-tokens", default=2048, help="Maximum tokens to generate")
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
def generate(prompt: str, model: str | None, temperature: float, max_tokens: int, config: str | None):
    """Generate text from a prompt."""
    try:
        config_path = Path(config) if config else None
        cfg = load_config(config_path)
        setup_logging(cfg.logging)

        if not cfg.api_key:
            click.echo("Error: GEMINI_API_KEY not set in config or environment", err=True)
            sys.exit(1)

        provider = GeminiProvider(cfg)

        async def run():
            result = await provider.generate_text(
                prompt=prompt,
                preferred_model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if result.success:
                click.echo(result.text)
            else:
                click.echo(f"Error: {result.error.message if result.error else 'Unknown error'}", err=True)
                sys.exit(1)

        asyncio.run(run())
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.argument("prompt_file", type=click.Path(exists=True))
@click.option("--model", "-m", help="Preferred model to use")
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
def batch_submit(prompt_file: str, model: str | None, config: str | None):
    """Submit a batch job from a file."""
    try:
        config_path = Path(config) if config else None
        cfg = load_config(config_path)
        setup_logging(cfg.logging)

        with open(prompt_file) as f:
            prompt = f.read().strip()

        from llm_router.jobs import submit_batch_job
        job = submit_batch_job(prompt, model, config=cfg)

        click.echo(f"Job submitted: {job.id}")
        click.echo(f"State: {job.state.value}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command(name="jobs")
@click.option("--state", "-s", help="Filter by job state")
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
def jobs_status(state: str | None, config: str | None):
    """Show job queue status."""
    try:
        config_path = Path(config) if config else None
        cfg = load_config(config_path)
        setup_logging(cfg.logging)

        queue = JobQueue(cfg.jobs)
        stats = queue.get_stats()

        click.echo("Job Queue Status:")
        click.echo("-" * 40)
        for state_name, count in stats.items():
            click.echo(f"  {state_name}: {count}")

        if state:
            job_state = JobState(state)
            jobs = queue.list_by_state(job_state)
            click.echo(f"\n{state} jobs:")
            for job in jobs[:10]:
                click.echo(f"  [{job.id}] {job.prompt[:50]}...")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.argument("job_id")
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
def job_status(job_id: str, config: str | None):
    """Show detailed status of a specific job."""
    try:
        config_path = Path(config) if config else None
        cfg = load_config(config_path)
        setup_logging(cfg.logging)

        job = _get_job_status(job_id, cfg)
        if not job:
            click.echo(f"Job {job_id} not found", err=True)
            sys.exit(1)

        click.echo(f"Job ID: {job.id}")
        click.echo(f"State: {job.state.value}")
        click.echo(f"Attempts: {job.attempts}/{job.max_retries}")
        click.echo(f"Preferred model: {job.preferred_model or 'default'}")
        if job.result_model:
            click.echo(f"Result model: {job.result_model}")
        if job.last_error:
            click.echo(f"Last error: {job.last_error}")
        if job.result:
            click.echo(f"\nResult:\n{job.result}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option("--model", "-m", help="Filter by model")
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
def quota_status(model: str | None, config: str | None):
    """Show quota status for models."""
    try:
        config_path = Path(config) if config else None
        cfg = load_config(config_path)
        setup_logging(cfg.logging)

        tracker = QuotaTracker(cfg.quota.db_path)

        if model:
            status = tracker.get_quota_status(model)
            click.echo(f"Quota status for {model}:")
            click.echo(f"  RPM: {status.rpm_used}/{status.rpm_limit} ({status.rpm_available} available)")
            click.echo(f"  TPM: {status.tpm_used}/{status.tpm_limit} ({status.tpm_available} available)")
            click.echo(f"  RPD: {status.rpd_used}/{status.rpd_limit} ({status.rpd_available} available)")
            click.echo(f"  Exhausted: {status.is_exhausted}")
            if status.retry_after:
                click.echo(f"  Retry after: {status.retry_after:.1f}s")
        else:
            statuses = tracker.get_all_statuses()
            click.echo("Quota Status:")
            click.echo("-" * 60)
            for model_name, status in statuses.items():
                exhaust_indicator = "EXHAUSTED" if status.is_exhausted else "ok"
                click.echo(f"  {model_name}: RPM {status.rpm_used}/{status.rpm_limit} | "
                          f"RPD {status.rpd_used}/{status.rpd_limit} | {exhaust_indicator}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
def metrics(config: str | None):
    """Show metrics summary."""
    try:
        config_path = Path(config) if config else None
        cfg = load_config(config_path)
        setup_logging(cfg.logging)

        metrics_collector = MetricsCollector()
        summary = metrics_collector.get_summary()

        click.echo("Metrics Summary:")
        click.echo("-" * 40)
        click.echo(f"  Uptime: {summary['uptime_seconds']:.1f}s")
        click.echo(f"  Total requests: {summary['requests_total']}")
        click.echo(f"  Successful: {summary['requests_success']}")
        click.echo(f"  Failed: {summary['requests_failure']}")
        click.echo(f"  Success rate: {summary['success_rate_percent']}%")
        click.echo(f"  Avg latency: {summary['average_latency_ms']}ms")
        click.echo(f"  Fallbacks: {summary['fallbacks_total']}")

        if summary.get("model_stats"):
            click.echo("\nPer-model stats:")
            for model, stats in summary["model_stats"].items():
                click.echo(f"  {model}: {stats['requests']} req, {stats['success']} ok, {stats['failures']} fail")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
def init_config(config: str | None):
    """Initialize a default config file."""
    try:
        config_path = Path(config) if config else DEFAULT_CONFIG_PATH
        path = create_example_config(config_path)
        click.echo(f"Config file created at: {path}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option("--interval", default=5.0, help="Polling interval in seconds")
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
def worker(interval: float, config: str | None):
    """Run the batch job worker."""
    try:
        config_path = Path(config) if config else None
        cfg = load_config(config_path)
        setup_logging(cfg.logging)

        if not cfg.api_key:
            click.echo("Error: GEMINI_API_KEY not set in config or environment", err=True)
            sys.exit(1)

        provider = GeminiProvider(cfg)
        queue = JobQueue(cfg.jobs)
        worker = JobWorker(cfg, provider, queue)

        click.echo(f"Starting worker with {interval}s interval...")
        asyncio.run(worker.run_loop(interval))
    except KeyboardInterrupt:
        click.echo("\nWorker stopped")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()