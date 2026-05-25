"""Example: Reddit thread summarizer with durable batch processing.

This script demonstrates:
- Submitting multiple summarization jobs as durable batch tasks
- Automatic fallback across models on rate limits
- Surviving process restarts and rate limit windows
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from llm_router import load_config, submit_batch_job, get_job_status
from llm_router.jobs import JobQueue, JobWorker
from llm_router.providers.gemini import GeminiProvider
from llm_router.utils import chunk_text, clean_markdown


async def summarize_chunk(provider: GeminiProvider, chunk: str) -> str:
    """Summarize a single chunk of text."""
    prompt = f"""Summarize the following content concisely, capturing the key points:

{chunk}

Summary:"""

    result = await provider.generate_text(
        prompt=prompt,
        preferred_model="gemini-2.5-flash",
    )
    return result.text if result.success else ""


async def summarize_long_text(provider: GeminiProvider, text: str) -> str:
    """Summarize long text by chunking, summarizing each chunk, then aggregating."""
    chunks = chunk_text(text, chunk_size=3000, overlap=200)

    if len(chunks) == 1:
        return await summarize_chunk(provider, chunks[0])

    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)}...")
        summary = await summarize_chunk(provider, chunk)
        if summary:
            chunk_summaries.append(summary)

    if not chunk_summaries:
        return ""

    aggregated = "\n\n".join(chunk_summaries)

    if len(aggregated) > 3000:
        final_prompt = f"""Combine these partial summaries into a coherent final summary:

{aggregated}

Final Summary:"""
    else:
        final_prompt = f"""Create a concise final summary from these section summaries:

{aggregated}

Final Summary:"""

    result = await provider.generate_text(
        prompt=final_prompt,
        preferred_model="gemini-3-flash",
    )
    return result.text if result.success else "\n\n".join(chunk_summaries)


def submit_reddit_digest(threads: list[str], config=None) -> list[str]:
    """Submit summarization jobs for multiple Reddit threads.

    Returns list of job IDs.
    """
    job_ids = []
    for thread in threads:
        prompt = f"""Summarize this Reddit thread with:
- Main topic/theme
- Key points discussed
- Community sentiment (if apparent)
- Any conclusions reached

Thread content:
{thread}"""

        job = submit_batch_job(
            prompt=prompt,
            preferred_model="gemini-2.5-flash",
            metadata={"type": "reddit_summarize"},
            config=config,
        )
        job_ids.append(job.id)

    return job_ids


def run_worker_until_complete(config=None, timeout: float = 300):
    """Run worker until all jobs complete or timeout reached."""
    import time

    provider = GeminiProvider(load_config() if config is None else config)
    queue = JobQueue(load_config().jobs if config is None else config.jobs)
    worker = JobWorker(load_config() if config is None else config, provider, queue)

    start = time.time()
    while time.time() - start < timeout:
        pending = len(queue.get_pending())
        retry_wait = len(queue.get_retry_waiting())

        if pending == 0 and retry_wait == 0:
            print("All jobs completed!")
            break

        print(f"Pending: {pending}, Waiting to retry: {retry_wait}")

        asyncio.run(worker.run_once())
        time.sleep(5)

    asyncio.run(worker.stop())


if __name__ == "__main__":
    sample_thread = """
    Title: TIL that octopus tentacles have their own "mini-brains"

    Comment: Actually more like distributed neural nodes. Each arm can taste,
    touch, and make simple decisions without the central brain. The central
    brain only issues high-level commands.

    Reply: This is why they're so intelligent despite having relatively
    few neurons compared to vertebrates. The intelligence is distributed.

    Another reply: The research is fascinating. They can solve puzzles,
    use tools, and even have been observed carrying coconut shells for
    later use as portable shelters.
    """

    print("Example 1: Single-shot async summarization")
    config = load_config()
    provider = GeminiProvider(config)

    async def main():
        summary = await summarize_long_text(provider, sample_thread * 10)
        print(f"\nSummary:\n{summary}")

    asyncio.run(main())

    print("\n" + "=" * 60)
    print("Example 2: Submitting batch jobs for later processing")
    job_ids = submit_reddit_digest([sample_thread, sample_thread * 5], config)
    print(f"Submitted job IDs: {job_ids}")
    print("Run 'uv run llm-router jobs' to check status")
    print("Run 'uv run llm-router worker' to process jobs")