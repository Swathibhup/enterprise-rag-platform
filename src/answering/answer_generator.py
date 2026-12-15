"""
Answer Generator
================
Generates answers from a prompt using OpenAI chat completions.

Supports two modes:
- Non-streaming (default): waits for the full response, returns a string.
- Streaming: yields text chunks as they arrive so callers can show
  progressive output without waiting for the full completion.
  Used by the FastAPI backend's SSE endpoint.
"""

import sys
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from openai import OpenAI

from src.utils.config import cfg

load_dotenv(override=True)

_SYSTEM_PROMPT = cfg("prompts.system_prompt", "You are an enterprise document intelligence assistant.")


class BedrockFallback:
    """
    Fallback answer model on Amazon Bedrock (Converse API), used when the
    OpenAI call fails (outage, quota, missing key). Enabled by setting
    BEDROCK_FALLBACK_MODEL (an inference-profile id such as
    us.anthropic.claude-haiku-5-5); credentials come from the task role.
    """

    def __init__(self, model_id: str | None = None, client=None):
        import os

        self.model_id = model_id or os.getenv("BEDROCK_FALLBACK_MODEL") or cfg("models.llm.fallback_model", "")
        self._client = client

    @property
    def enabled(self) -> bool:
        return bool(self.model_id)

    @property
    def client(self):
        if self._client is None:
            import os

            import boto3
            self._client = boto3.client("bedrock-runtime",
                                        region_name=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"))
        return self._client

    def _request(self, prompt: str) -> dict:
        return {
            "modelId": self.model_id,
            "system": [{"text": _SYSTEM_PROMPT}],
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": 2048, "temperature": 0},
        }

    def generate(self, prompt: str) -> str:
        resp = self.client.converse(**self._request(prompt))
        return "".join(part.get("text", "") for part in resp["output"]["message"]["content"])

    def stream(self, prompt: str) -> Generator[str, None, None]:
        resp = self.client.converse_stream(**self._request(prompt))
        for event in resp["stream"]:
            text = event.get("contentBlockDelta", {}).get("delta", {}).get("text")
            if text:
                yield text


class AnswerGenerator:

    def __init__(self, model_name: str | None = None, fallback: BedrockFallback | None = None):
        self._client    = None
        self.model_name = model_name or cfg("models.llm.answer_model", "gpt-4o-mini")
        self.fallback   = fallback or BedrockFallback()
        self.last_provider = "openai"

    @property
    def client(self):
        if self._client is None:
            self._client = OpenAI(timeout=90, max_retries=1)   # fail over to Bedrock instead of hanging
        return self._client

    def _log_fallback(self, exc: Exception) -> None:
        from src.utils.logger import get_logger
        get_logger("answer").warning("OpenAI failed (%s) — answering with Bedrock %s",
                                     type(exc).__name__, self.fallback.model_id)

    # ------------------------------------------------------------------
    # Non-streaming (CLI / evaluate.py)
    # ------------------------------------------------------------------

    def generate_answer(self, prompt: str) -> str:
        try:
            answer = self._openai_answer(prompt)
            self.last_provider = "openai"
            return answer
        except Exception as exc:
            if not self.fallback.enabled:
                raise
            self._log_fallback(exc)
            self.last_provider = "bedrock"
            return self.fallback.generate(prompt)

    def _openai_answer(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0,
        )
        return response.choices[0].message.content

    # ------------------------------------------------------------------
    # Streaming (FastAPI SSE endpoint)
    # ------------------------------------------------------------------

    def stream_answer(self, prompt: str) -> Generator[str, None, None]:
        """
        Yields text delta strings as they arrive from the API.
        First token arrives in ~300ms instead of waiting 3-5s for the full answer.

        Usage (FastAPI):
            async def event_generator():
                for chunk in generator.stream_answer(prompt):
                    yield f"data: {chunk}\n\n"
            return StreamingResponse(event_generator(), media_type="text/event-stream")

        Falls back to Bedrock if OpenAI fails before the first token.
        """
        started = False
        try:
            for delta in self._openai_stream(prompt):
                started = True
                yield delta
            self.last_provider = "openai"
        except Exception as exc:
            if started or not self.fallback.enabled:
                raise
            self._log_fallback(exc)
            self.last_provider = "bedrock"
            yield from self.fallback.stream(prompt)

    def _openai_stream(self, prompt: str) -> Generator[str, None, None]:
        stream = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_answer(self, answer: str, output_file) -> None:
        out = Path(output_file)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(answer, encoding="utf-8")

    # ------------------------------------------------------------------
    # CLI convenience: generate + print + save
    # ------------------------------------------------------------------

    def run(self, prompt: str, output_file) -> str:
        print("Generating answer...")

        # Stream to stdout so the CLI also gets progressive output
        chunks = []
        for delta in self.stream_answer(prompt):
            print(delta, end="", flush=True)
            chunks.append(delta)
        print()  # newline after stream ends

        answer = "".join(chunks)
        self.save_answer(answer, output_file)
        print(f"Answer saved to: {output_file}")
        return answer


if __name__ == "__main__":

    with open("data/prompts/latest_prompt.txt", "r", encoding="utf-8") as f:
        prompt = f.read()

    generator = AnswerGenerator(model_name="gpt-4o-mini")
    answer    = generator.run(prompt, "data/answers/latest_answer.txt")

    print("\n" + "=" * 80)
    print(answer)
