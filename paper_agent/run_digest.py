from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import requests
from zoneinfo import ZoneInfo


ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "daily-paper-agent/1.0"
LATEST_LLM_README_START = "<!-- LATEST_LLM_REPORT_START -->"
LATEST_LLM_README_END = "<!-- LATEST_LLM_REPORT_END -->"
DEFAULT_SUMMARY_SECTIONS = [
    "Background",
    "Problem",
    "Motivation",
    "Challenges",
    "Core Method",
    "Innovation",
    "Strengths vs. Weaknesses",
]
MISSING_INFO_TEXT = "Not clearly stated in the available text"
UNVERIFIED_TEXT = "Needs verification"
PAPER_SOURCE_TOPIC = "Single Paper"
ARXIV_TIMEOUT_SECONDS = 60
ARXIV_MAX_ATTEMPTS = 6
ARXIV_MIN_TOPIC_INTERVAL_SECONDS = 12.0
ARXIV_REQUEST_JITTER_SECONDS = 1.5
PROVIDER_CONFIGS = {
    "openai": {
        "base_url": "http://100.97.129.55:8080",
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_API_BASE_URL",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url_env": "DEEPSEEK_API_BASE_URL",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url_env": "OPENROUTER_API_BASE_URL",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "QWEN_API_KEY",
        "base_url_env": "QWEN_API_BASE_URL",
    },
}


@dataclass
class Paper:
    paper_id: str
    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    published_at: datetime
    abs_url: str
    pdf_url: str
    topics: set[str] = field(default_factory=set)
    summary: str = ""


def join_labels(labels: list[str]) -> str:
    return ", ".join(labels)


def load_env_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_ARXIV_SESSION: requests.Session | None = None
_LAST_ARXIV_REQUEST_AT = 0.0


def build_structured_summary_prompt(
    paper: Paper,
    *,
    summary_sections: list[str],
    target_chars: int,
) -> str:
    section_labels = "\n".join(f"- {section}" for section in summary_sections)
    return (
        "请基于下面的论文标题与摘要，输出结构化中文总结。\n"
        "要求：\n"
        f"1. 必须严格按下面 {len(summary_sections)} 个部分输出，每个部分单独一行，格式为 `- 部分名：内容`。\n"
        f"2. 每个部分控制在约 {target_chars} 个中文字符左右，允许上下浮动 50 个字符。\n"
        "3. 只能根据论文标题和原始摘要总结，不要编造不存在的信息。\n"
        "4. 如果原始摘要没有明确提到某个部分，请写“摘要未充分说明”，但仍然保留该部分。\n"
        "5. 语言尽量凝练、专业，适合科研日报阅读。\n"
        "6. 不要输出任何额外前言、结语或编号。\n\n"
        "固定部分如下：\n"
        f"{section_labels}\n\n"
        f"Title: {paper.title}\n"
        f"Authors: {', '.join(paper.authors[:8])}\n"
        f"Published: {paper.published_at.date().isoformat()}\n"
        f"Source text: {paper.abstract}"
    )


class OpenAICompatibleSummarizer:
    def __init__(
        self,
        llm_config: dict[str, Any],
        summary_language: str,
        target_chars: int,
        summary_sections: list[str] | None = None,
    ):
        provider = llm_config.get("provider", "deepseek").lower()
        if provider not in PROVIDER_CONFIGS:
            supported = ", ".join(sorted(PROVIDER_CONFIGS))
            raise ValueError(f"Unsupported provider '{provider}'. Supported providers: {supported}")

        provider_config = PROVIDER_CONFIGS[provider]
        api_key_env = provider_config["api_key_env"]
        base_url_env = provider_config["base_url_env"]
        api_key = (llm_config.get("api_key") or "").strip() or (os.environ.get(api_key_env) or "").strip()
        if not api_key:
            raise RuntimeError(
                f"Missing API key. Set {api_key_env} or provide llm.api_key in the config file."
            )

        default_base_url = provider_config["base_url"].rstrip("/")
        fallback_base_url_env = ""
        if provider == "openai":
            fallback_base_url_env = (os.environ.get("OPENAI_BASE_URL") or "").strip()

        self.base_url = (
            (llm_config.get("base_url") or "").strip()
            or (os.environ.get(base_url_env) or "").strip()
            or fallback_base_url_env
            or default_base_url
        )
        self.api_key = api_key
        self.model = llm_config.get("model", "").strip()
        self.review_model = llm_config.get("review_model", "").strip()
        if not self.model:
            raise ValueError("llm.model must be set in the config file.")
        self.wire_api = llm_config.get("wire_api", "chat_completions").strip().lower()
        self.allow_wire_api_fallback = bool(llm_config.get("allow_wire_api_fallback", True))
        self.reasoning_effort = llm_config.get("reasoning_effort", "").strip().lower()
        self.disable_response_storage = bool(llm_config.get("disable_response_storage", False))
        self.requires_openai_auth = bool(llm_config.get("requires_openai_auth", False))
        self.temperature = float(llm_config.get("temperature", 0.2))
        self.request_timeout = int(llm_config.get("request_timeout", 120))
        self.summary_language = summary_language
        self.target_chars = target_chars
        self.summary_sections = summary_sections or list(DEFAULT_SUMMARY_SECTIONS)
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        )
        if provider == "openrouter":
            self.session.headers.update(
                {
                    "HTTP-Referer": "https://github.com",
                    "X-Title": "Daily Paper Agent",
                }
            )

    def summarize(self, paper: Paper) -> str:
        if self.requires_openai_auth and not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required by the current provider configuration.")

        prompt = build_structured_summary_prompt(
            paper,
            summary_sections=self.summary_sections,
            target_chars=self.target_chars,
        )

        last_error_message = ""
        for attempt in range(3):
            for api_name in self._candidate_wire_apis():
                endpoint, payload = self._build_request(prompt, api_name)
                response = self.session.post(endpoint, json=payload, timeout=self.request_timeout)
                if response.ok:
                    data = self._decode_json_response(response, endpoint=endpoint)
                    content = self._extract_text(data)
                    return normalize_summary(content, self.summary_sections)

                last_error_message = response.text[:400]
                if self._should_try_fallback(api_name, response):
                    continue
                if attempt == 2:
                    raise RuntimeError(
                        f"LLM request failed with status {response.status_code}: {last_error_message}"
                    )
                break
            time.sleep(2 ** attempt)

        raise RuntimeError("Unreachable summarizer state.")

    def _decode_json_response(self, response: requests.Response, *, endpoint: str) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            content_type = response.headers.get("Content-Type", "")
            preview = response.text[:400].strip()
            if not preview:
                preview = "<empty response body>"
            raise RuntimeError(
                "LLM endpoint returned a successful HTTP response that was not JSON. "
                f"endpoint={endpoint} status={response.status_code} content_type={content_type!r} "
                f"body_preview={preview!r}"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError(
                "LLM endpoint returned JSON, but the top-level payload was not an object. "
                f"endpoint={endpoint} payload_head={json.dumps(data, ensure_ascii=False)[:400]}"
            )
        return data

    def plan_topics_from_brief(self, research_brief: str, topic_count: int) -> list[dict[str, str]]:
        prompt = (
            "Generate arXiv API search topics from the user's research interests.\n"
            "Return strict JSON with the shape {\"topics\": [...]} and no extra text.\n"
            f"Generate {topic_count} topics. Each topic must contain `name` and `query`.\n"
            "Requirements:\n"
            "1. `name` must be a short English phrase suitable for a digest heading.\n"
            "2. `query` must use valid arXiv `search_query` syntax with only `all:`, `cat:`, parentheses, `AND`, `OR`, and double quotes.\n"
            "3. Keep the queries focused on systems optimization, efficiency, throughput, latency, inference, or training pipeline optimization. Avoid overly broad queries.\n"
            "4. The search space should be able to include these four areas: rollout long-tail and resource allocation optimization; speculative decoding and inference acceleration; federated learning training pipeline optimization; GPU-FHE acceleration optimization.\n"
            "5. If the user's interests span multiple areas, do not collapse them into a single topic.\n"
            "6. Prefer these categories: cs.CL, cs.LG, cs.AI, cs.DC, and optionally cs.IR when useful.\n"
            "7. Avoid generating near-duplicate topics.\n"
            "8. Do not output markdown code fences.\n\n"
            f"User research interests: {research_brief}"
        )
        text = self._call_llm(prompt)
        payload = extract_json_payload(text)
        topics = payload.get("topics", []) if isinstance(payload, dict) else []
        cleaned_topics: list[dict[str, str]] = []
        for item in topics:
            if not isinstance(item, dict):
                continue
            name = compact(str(item.get("name", "")))
            query = compact(str(item.get("query", "")))
            if not name or not query:
                continue
            cleaned_topics.append({"name": name, "query": query})
        if not cleaned_topics:
            raise RuntimeError(f"LLM did not return usable topics: {text[:500]}")
        return cleaned_topics[:topic_count]

    def generate_llm_search_report(
        self,
        *,
        theme: str,
        history_days: int,
        paper_count: int,
        output_filename: str,
        summary_sections: list[str],
        use_web_search_tool: bool,
        include_web_search_sources: bool,
        existing_titles: list[str],
    ) -> str:
        prompt = build_literature_report_prompt(
            theme=theme,
            history_days=history_days,
            paper_count=paper_count,
            output_filename=output_filename,
            summary_sections=summary_sections,
            require_web_search=False,
            existing_titles=existing_titles,
        )
        request_options: dict[str, Any] = {}
        if use_web_search_tool:
            request_options["responses_only"] = {"tools": [{"type": "web_search"}]}
            if include_web_search_sources:
                request_options["responses_only"]["include"] = ["web_search_call.action.sources"]
        text, response_data = self._call_llm_with_response(prompt, request_options=request_options)
        report = normalize_markdown_report(text)
        return prepend_web_search_diagnostics(report, response_data)

    def _candidate_wire_apis(self) -> list[str]:
        candidates = [self.wire_api]
        if self.allow_wire_api_fallback and self.wire_api == "responses":
            candidates.append("chat_completions")
        return candidates

    def _should_try_fallback(self, api_name: str, response: requests.Response) -> bool:
        if not self.allow_wire_api_fallback or api_name != "responses":
            return False
        if response.status_code in {400, 403, 404, 405, 415}:
            return True
        body = response.text.lower()
        return "codex official clients" in body or "unsupported" in body or "not found" in body

    def _build_request(
        self,
        prompt: str,
        api_name: str,
        request_options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        system_prompt = (
            "You are a research intelligence assistant. Compress paper abstracts into dense, reliable, concise English summaries."
        )
        request_options = request_options or {}
        if api_name == "responses":
            payload: dict[str, Any] = {
                "model": self.model,
                "instructions": system_prompt,
                "input": prompt,
            }
            if self.disable_response_storage:
                payload["store"] = False
            if self.reasoning_effort:
                payload["reasoning"] = {"effort": self.reasoning_effort}
            payload.update(request_options.get("responses_only", {}))
            return f"{self.base_url.rstrip('/')}/responses", payload

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        return f"{self.base_url.rstrip('/')}/chat/completions", payload

    def _extract_text(self, data: dict[str, Any]) -> str:
        if isinstance(data.get("output_text"), str) and data["output_text"].strip():
            return data["output_text"]

        output = data.get("output")
        if isinstance(output, list):
            fragments: list[str] = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                content_items = item.get("content")
                if not isinstance(content_items, list):
                    continue
                for content in content_items:
                    if not isinstance(content, dict):
                        continue
                    text_value = content.get("text")
                    if isinstance(text_value, str):
                        fragments.append(text_value)
                    elif isinstance(text_value, dict):
                        nested = text_value.get("value")
                        if isinstance(nested, str):
                            fragments.append(nested)
            if fragments:
                return "\n".join(fragments).strip()

        if isinstance(data.get("text"), str) and data["text"].strip():
            return data["text"]

        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                message = choice.get("message", {})
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content
                if isinstance(content, list):
                    fragments = []
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        text_value = item.get("text")
                        if isinstance(text_value, str):
                            fragments.append(text_value)
                        elif isinstance(text_value, dict):
                            nested = text_value.get("value")
                            if isinstance(nested, str):
                                fragments.append(nested)
                    if fragments:
                        return "\n".join(fragments).strip()

                if isinstance(message.get("text"), str) and message["text"].strip():
                    return message["text"]

                delta = choice.get("delta")
                if isinstance(delta, dict):
                    if isinstance(delta.get("content"), str) and delta["content"].strip():
                        return delta["content"]
                    if isinstance(delta.get("text"), str) and delta["text"].strip():
                        return delta["text"]

            usage = data.get("usage", {})
            completion_tokens = usage.get("completion_tokens")
            if isinstance(completion_tokens, int) and completion_tokens > 0:
                raise RuntimeError(
                    "Model response reported completion tokens but did not expose any text field. "
                    "This likely means the current gateway returns a non-standard response shape. "
                    f"Raw response head: {json.dumps(data)[:800]}"
                )

        raise RuntimeError(f"Could not extract text from model response: {json.dumps(data)[:800]}")

    def _call_llm(
        self,
        prompt: str,
        *,
        request_options: dict[str, Any] | None = None,
    ) -> str:
        text, _ = self._call_llm_with_response(prompt, request_options=request_options)
        return text

    def _call_llm_with_response(
        self,
        prompt: str,
        *,
        request_options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        last_error_message = ""
        for attempt in range(3):
            for api_name in self._candidate_wire_apis():
                endpoint, payload = self._build_request(prompt, api_name, request_options=request_options)
                response = self.session.post(endpoint, json=payload, timeout=self.request_timeout)
                if response.ok:
                    data = self._decode_json_response(response, endpoint=endpoint)
                    return self._extract_text(data), data

                last_error_message = response.text[:400]
                if self._should_try_fallback(api_name, response):
                    continue
                if attempt == 2:
                    raise RuntimeError(
                        f"LLM request failed with status {response.status_code}: {last_error_message}"
                    )
                break
            time.sleep(2 ** attempt)
        raise RuntimeError("Unreachable LLM call state.")


def normalize_summary(text: str, target_sections: list[str]) -> str:
    normalized_lines = []
    seen_sections = set()
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip().strip('"').strip()
        if not line:
            continue
        if line.startswith(("-", "*")):
            line = line[1:].strip()
        matched_section = None
        for section in target_sections:
            if line.startswith(f"{section}:") or line.startswith(f"{section}："):
                matched_section = section
                break
        if matched_section is None:
            if normalized_lines:
                normalized_lines[-1] = normalized_lines[-1] + " " + line
            continue
        content = line.split("：", 1)[1] if "：" in line else line.split(":", 1)[1]
        normalized_lines.append(f"- {matched_section}: {content.strip()}")
        seen_sections.add(matched_section)

    for section in target_sections:
        if section not in seen_sections:
            normalized_lines.append(f"- {section}: {MISSING_INFO_TEXT}")

    return "\n".join(normalized_lines)


def extract_json_payload(text: str) -> dict[str, Any] | list[Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
    if not match:
        raise RuntimeError(f"Could not find JSON payload in LLM output: {text[:500]}")
    return json.loads(match.group(1))


def normalize_literature_candidates_payload(payload: dict[str, Any]) -> dict[str, Any]:
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise RuntimeError(
            f"Codex candidate search returned unusable JSON: {json.dumps(payload, ensure_ascii=False)[:1000]}"
        )

    normalized_candidates: list[dict[str, Any]] = []
    for item in raw_candidates:
        if not isinstance(item, dict):
            continue

        authors_value = item.get("authors")
        authors: list[str]
        if isinstance(authors_value, list):
            authors = [str(author).strip() for author in authors_value if str(author).strip()]
        elif isinstance(authors_value, str) and authors_value.strip():
            authors = [part.strip() for part in re.split(r"[;,，、]", authors_value) if part.strip()]
        else:
            authors = []
        if not authors:
            authors = [UNVERIFIED_TEXT]

        normalized_candidates.append(
            {
                "title": str(item.get("title", UNVERIFIED_TEXT)).strip() or UNVERIFIED_TEXT,
                "year": str(item.get("year", UNVERIFIED_TEXT)).strip() or UNVERIFIED_TEXT,
                "venue": str(item.get("venue", UNVERIFIED_TEXT)).strip() or UNVERIFIED_TEXT,
                "authors": authors,
                "identifier": str(item.get("identifier", UNVERIFIED_TEXT)).strip() or UNVERIFIED_TEXT,
                "link": str(item.get("link", UNVERIFIED_TEXT)).strip() or UNVERIFIED_TEXT,
                "summary": str(item.get("summary", UNVERIFIED_TEXT)).strip() or UNVERIFIED_TEXT,
                "relevance": str(item.get("relevance", UNVERIFIED_TEXT)).strip() or UNVERIFIED_TEXT,
                "tag": str(item.get("tag", UNVERIFIED_TEXT)).strip() or UNVERIFIED_TEXT,
                "priority": str(item.get("priority", "Optional")).strip() or "Optional",
            }
        )

    return {"candidates": normalized_candidates}


def normalize_markdown_report(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:markdown|md)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    return cleaned + "\n"


def resolve_codex_cli_path(*configs: dict[str, Any] | None) -> str | None:
    candidates: list[str | None] = []
    for config in configs:
        if config:
            candidates.append(config.get("codex_path"))
    extension_matches = sorted(
        Path.home().glob(".vscode/extensions/openai.chatgpt-*/bin/macos-aarch64/codex")
    )
    if extension_matches:
        candidates.append(str(extension_matches[-1]))
    candidates.extend(
        [
            os.environ.get("CODEX_PATH"),
            shutil.which("codex"),
        ]
    )
    return next((candidate for candidate in candidates if candidate and Path(candidate).exists()), None)


def run_codex_exec(
    *,
    codex_bin: str,
    project_root: Path,
    prompt: str,
    timeout_seconds: int,
    use_search: bool,
) -> str:
    with tempfile.NamedTemporaryFile(prefix="codex_run_", suffix=".md", delete=False) as tmp:
        output_path = Path(tmp.name)

    try:
        command = [codex_bin]
        if use_search:
            command.append("--search")
        command.extend(["exec", "-C", str(project_root), "-o", str(output_path), prompt])
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Codex CLI execution failed with exit code "
                f"{result.returncode}\nSTDOUT:\n{result.stdout[:4000]}\nSTDERR:\n{result.stderr[:4000]}"
            )
        if not output_path.exists():
            raise RuntimeError("Codex CLI did not produce an output file.")
        content = output_path.read_text(encoding="utf-8").strip()
        if not content:
            raise RuntimeError("Codex CLI returned an empty final message.")
        return content
    finally:
        try:
            output_path.unlink(missing_ok=True)
        except Exception:
            pass


def build_literature_report_prompt(
    *,
    theme: str,
    history_days: int,
    paper_count: int,
    output_filename: str,
    summary_sections: list[str],
    require_web_search: bool,
    existing_titles: list[str] | None = None,
    focus_prompt: str = "",
) -> str:
    section_labels = join_labels(summary_sections)
    search_clause = (
        "You must use web search to get up-to-date information.\n"
        if require_web_search
        else "If web search is available, prefer using it to get up-to-date information.\n"
    )
    scope_clause = (
        "The search must cover all of these five directions instead of collapsing into RL post-training alone: "
        "1) systems optimization in RLHF, RLVR, DPO, GRPO, PPO, or related post-training/alignment workflows; "
        "2) rollout budget allocation, resource allocation, long-tail rollout optimization, and test-time scaling; "
        "3) speculative decoding, self-speculative decoding, draft-target decoding, and inference acceleration; "
        "4) federated learning training pipeline optimization and compute-communication overlap; "
        "5) GPU fully homomorphic encryption (FHE) acceleration, including kernel fusion and memory access optimization.\n"
    )
    if focus_prompt:
        scope_clause = f"{focus_prompt}\n"
    return (
        f"For the theme \"{theme}\", find the {paper_count} most relevant papers from the last {history_days} days. "
        "Prioritize top conferences, top journals, strong technical reports, and representative surveys. "
        "Do not optimize for a specific author; optimize for relevance, recency, and systems value.\n"
        f"{scope_clause}"
        f"Write the result as Markdown body content suitable for saving as `{output_filename}`. Do not use code fences.\n"
        "Output requirements:\n"
        "1. Group papers by subtopic using level-2 headings.\n"
        "2. For each paper, include at least: title, year, venue/journal, authors, DOI or arXiv identifier, source link, a 1-2 sentence summary, and a note on relevance to the theme.\n"
        "3. Add a tag for each paper, such as baseline / survey / method / benchmark.\n"
        "4. Add a recommendation label at the end of each paper: must-read / optional / TBD.\n"
        f"5. Every paper must include these structured sections: {section_labels}.\n"
        f"6. If venue, DOI, or link cannot be verified, write \"{UNVERIFIED_TEXT}\" instead of inventing it.\n"
        f"7. {search_clause}"
        "8. The full output should read like a high-quality research assistant digest.\n"
    )


def build_literature_candidates_prompt(
    *,
    theme: str,
    history_days: int,
    paper_count: int,
    focus_prompt: str,
    existing_titles: list[str],
) -> str:
    dedupe_clause = ""
    if existing_titles:
        title_lines = "\n".join(f"- {title}" for title in existing_titles[:30])
        dedupe_clause = (
            "The following paper titles were already summarized recently. Avoid selecting them again when possible:\n"
            f"{title_lines}\n"
        )
    return (
        f"Use web search to find up to {paper_count} of the most relevant papers from the last {history_days} days for the theme \"{theme}\".\n"
        f"{focus_prompt}\n"
        "This step is only for lightweight candidate retrieval. Do not write a long-form survey.\n"
        "Return strict JSON only, with no code fences, using this shape:\n"
        '{"candidates": [{"title": "...", "year": "...", "venue": "...", "authors": ["..."], "identifier": "...", "link": "...", "summary": "...", "relevance": "...", "tag": "...", "priority": "must-read/optional/TBD"}]}'
        "\nRequirements:\n"
        "1. Return only the candidate list and no extra explanation.\n"
        f"2. Every paper must include an explicit `authors` field. Prefer the full author list; if only partial authors are available, provide at least the first three; if authors cannot be verified, use [\"{UNVERIFIED_TEXT}\"].\n"
        "3. Write exactly one sentence for the summary and one sentence for relevance.\n"
        f"4. If DOI, venue, or identifier cannot be verified, write \"{UNVERIFIED_TEXT}\".\n"
        "5. Do not exceed the requested candidate limit.\n"
        "6. Do not run any local file search commands.\n"
        f"{dedupe_clause}"
    )


def build_literature_report_from_candidates_prompt(
    *,
    theme: str,
    output_filename: str,
    candidates_payload: dict[str, Any],
    summary_sections: list[str],
) -> str:
    candidates_json = json.dumps(candidates_payload, ensure_ascii=False, indent=2)
    section_labels = join_labels(summary_sections)
    return (
        f"Using the pre-fetched candidate papers below, write a Markdown research digest for the theme \"{theme}\". The target filename is `{output_filename}`.\n"
        "Do not run web searches again and do not inspect local files. Use only the provided candidate list.\n"
        "Output requirements:\n"
        "1. Group papers by subtopic using level-2 headings.\n"
        "2. For each paper, preserve these fields: title, year, venue/journal, authors, DOI or arXiv identifier, source link, a 1-2 sentence summary, and a note on relevance to the theme.\n"
        f"3. If `authors` is [\"{UNVERIFIED_TEXT}\"], print `{UNVERIFIED_TEXT}` in the body; otherwise join the author list naturally.\n"
        "4. Add both a tag (baseline / survey / method / benchmark) and a recommendation level (must-read / optional / TBD) for each paper.\n"
        f"5. Every paper must include these structured summary sections: {section_labels}.\n"
        "6. Keep each structured section concise but substantive. Avoid empty generic wording.\n"
        "7. Do not output code fences.\n\n"
        f"Candidate list:\n{candidates_json}\n"
    )


def collect_existing_llm_titles_for_recent_days(
    output_dir: Path,
    generated_at_local: datetime,
    lookback_days: int,
) -> list[str]:
    year_dir = output_dir / str(generated_at_local.year)
    if not year_dir.exists():
        return []

    cutoff_date = generated_at_local.date() - timedelta(days=max(0, lookback_days - 1))
    titles: list[str] = []
    seen = set()
    for path in sorted(year_dir.glob("*_llm.md")):
        stem = path.stem
        try:
            report_date = datetime.strptime(stem.split("_", 1)[0], "%Y-%m-%d").date()
        except Exception:
            continue
        if report_date < cutoff_date or report_date > generated_at_local.date():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        for line in text.splitlines():
            stripped = line.strip()
            title = None
            if stripped.startswith("- Title:"):
                title = stripped.split(":", 1)[1].strip()
            if title:
                title = normalize_title_for_dedupe(title)
                if title and title not in seen:
                    titles.append(title)
                    seen.add(title)
    return titles


def normalize_title_for_dedupe(title: str) -> str | None:
    cleaned = title.strip().strip(" -")
    if not cleaned:
        return None
    blacklist_prefixes = (
        "Most worth reading right now",
        "Within the current theme",
        "Suggested follow-up verification",
        "Verification risks",
        'For "',
        "Recommended follow-up search",
        "Potentially missing but worth checking",
        "Short conclusion",
        "Research judgment and next steps",
    )
    if cleaned.startswith(blacklist_prefixes):
        return None
    if len(cleaned) < 8:
        return None
    return cleaned


def generate_codex_cli_search_report(
    *,
    project_root: Path,
    llm_search_config: dict[str, Any],
    theme: str,
    history_days: int,
    paper_count: int,
    output_filename: str,
    summary_sections: list[str],
    existing_titles: list[str],
    focus_prompt: str = "",
) -> str:
    codex_bin = resolve_codex_cli_path(llm_search_config)
    if not codex_bin:
        raise RuntimeError("Local codex CLI not found. Install Codex CLI or set llm_search_report.codex_path.")

    timeout_seconds = int(llm_search_config.get("codex_timeout_seconds", 900))
    search_timeout = max(60, int(timeout_seconds * 0.6))
    write_timeout = max(60, timeout_seconds - search_timeout)

    candidates_prompt = build_literature_candidates_prompt(
        theme=theme,
        history_days=history_days,
        paper_count=paper_count,
        focus_prompt=focus_prompt,
        existing_titles=existing_titles,
    )
    candidates_text = run_codex_exec(
        codex_bin=codex_bin,
        project_root=project_root,
        prompt=candidates_prompt,
        timeout_seconds=search_timeout,
        use_search=True,
    )
    raw_candidates_payload = extract_json_payload(candidates_text)
    if not isinstance(raw_candidates_payload, dict):
        raise RuntimeError(f"Codex candidate search returned unusable JSON: {candidates_text[:1000]}")
    candidates_payload = normalize_literature_candidates_payload(raw_candidates_payload)

    final_prompt = build_literature_report_from_candidates_prompt(
        theme=theme,
        output_filename=output_filename,
        candidates_payload=candidates_payload,
        summary_sections=summary_sections,
    )
    report = run_codex_exec(
        codex_bin=codex_bin,
        project_root=project_root,
        prompt=final_prompt,
        timeout_seconds=write_timeout,
        use_search=False,
    )
    return normalize_markdown_report(report)


def generate_codex_cli_paper_summary(
    *,
    project_root: Path,
    llm_config: dict[str, Any],
    llm_search_config: dict[str, Any],
    paper: Paper,
    summary_sections: list[str],
    target_chars: int,
) -> str:
    codex_bin = resolve_codex_cli_path(llm_config, llm_search_config)
    if not codex_bin:
        raise RuntimeError("Local codex CLI not found. Install Codex CLI or set llm.codex_path.")

    timeout_seconds = int(llm_config.get("codex_timeout_seconds", llm_search_config.get("codex_timeout_seconds", 900)))
    prompt = (
        build_structured_summary_prompt(
            paper,
            summary_sections=summary_sections,
            target_chars=target_chars,
        )
        + "\n\nDo not use web search and do not add any information beyond the provided source text."
    )
    content = run_codex_exec(
        codex_bin=codex_bin,
        project_root=project_root,
        prompt=prompt,
        timeout_seconds=timeout_seconds,
        use_search=False,
    )
    return normalize_summary(content, summary_sections)


def extract_web_search_sources(response_data: dict[str, Any]) -> list[str]:
    sources: list[str] = []
    output = response_data.get("output")
    if not isinstance(output, list):
        return sources

    for item in output:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type", "")
        if item_type == "web_search_call":
            action = item.get("action", {})
            action_sources = action.get("sources", [])
            if isinstance(action_sources, list):
                for source in action_sources:
                    if isinstance(source, dict):
                        url = source.get("url")
                        title = source.get("title")
                        if isinstance(url, str) and url:
                            label = f"{title} - {url}" if isinstance(title, str) and title else url
                            sources.append(label)
        content_items = item.get("content")
        if isinstance(content_items, list):
            for content in content_items:
                if not isinstance(content, dict):
                    continue
                source = content.get("source")
                if isinstance(source, dict):
                    url = source.get("url")
                    title = source.get("title")
                    if isinstance(url, str) and url:
                        label = f"{title} - {url}" if isinstance(title, str) and title else url
                        sources.append(label)
    deduped = []
    seen = set()
    for source in sources:
        if source not in seen:
            deduped.append(source)
            seen.add(source)
    return deduped


def prepend_web_search_diagnostics(report: str, response_data: dict[str, Any]) -> str:
    sources = extract_web_search_sources(response_data)
    header_lines = []
    if sources:
        header_lines.append("Detected a web_search tool call.")
        header_lines.append("")
        header_lines.append("Sources:")
        for source in sources[:20]:
            header_lines.append(f"- {source}")
        header_lines.append("")
    else:
        header_lines.append("No web_search tool call was detected in this run.")
        header_lines.append("")
    return "\n".join(header_lines) + report


def extract_versionless_id(arxiv_id: str) -> str:
    match = re.match(r"^(.*?)(v\d+)?$", arxiv_id)
    return match.group(1) if match else arxiv_id


def parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def get_arxiv_session() -> requests.Session:
    global _ARXIV_SESSION
    if _ARXIV_SESSION is None:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        _ARXIV_SESSION = session
    return _ARXIV_SESSION


def _compute_arxiv_wait_seconds(attempt: int, *, retry_after: str = "", rate_limited: bool) -> float:
    if retry_after.strip().isdigit():
        return float(retry_after.strip())
    base = 15.0 if rate_limited else 5.0
    max_wait = 180.0 if rate_limited else 45.0
    wait = min(max_wait, base * (2 ** attempt))
    return wait + random.uniform(0.0, ARXIV_REQUEST_JITTER_SECONDS)


def _respect_arxiv_spacing() -> None:
    global _LAST_ARXIV_REQUEST_AT
    now = time.monotonic()
    elapsed = now - _LAST_ARXIV_REQUEST_AT
    if elapsed < ARXIV_MIN_TOPIC_INTERVAL_SECONDS:
        time.sleep(ARXIV_MIN_TOPIC_INTERVAL_SECONDS - elapsed)
    _LAST_ARXIV_REQUEST_AT = time.monotonic()


def _arxiv_get(*, params: dict[str, Any]) -> requests.Response:
    _respect_arxiv_spacing()
    session = get_arxiv_session()
    response = session.get(
        ARXIV_API,
        params=params,
        timeout=ARXIV_TIMEOUT_SECONDS,
    )
    return response


def fetch_arxiv(query: str, max_results: int) -> list[Paper]:
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    last_error: Exception | None = None
    for attempt in range(ARXIV_MAX_ATTEMPTS):
        try:
            response = _arxiv_get(params=params)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "").strip()
                if attempt == ARXIV_MAX_ATTEMPTS - 1:
                    break
                wait_seconds = _compute_arxiv_wait_seconds(
                    attempt,
                    retry_after=retry_after,
                    rate_limited=True,
                )
                print(f"arXiv rate limit hit, retrying in {wait_seconds:.1f}s...")
                time.sleep(wait_seconds)
                continue

            response.raise_for_status()
            root = ET.fromstring(response.text)
            papers: list[Paper] = []
            for entry in root.findall("atom:entry", ATOM_NS):
                paper = parse_entry(entry)
                if paper is not None:
                    papers.append(paper)
            return papers
        except (requests.RequestException, ET.ParseError) as exc:
            last_error = exc
            if attempt == ARXIV_MAX_ATTEMPTS - 1:
                break
            wait_seconds = _compute_arxiv_wait_seconds(
                attempt,
                retry_after="",
                rate_limited=False,
            )
            print(f"arXiv request failed, retrying in {wait_seconds:.1f}s... ({exc})")
            time.sleep(wait_seconds)

    raise RuntimeError(f"Failed to fetch arXiv results for query: {query}") from last_error


def parse_entry(entry: ET.Element) -> Paper | None:
    title = compact(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
    abstract = compact(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))
    published = entry.findtext("atom:published", default="", namespaces=ATOM_NS)
    abs_url = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
    if not title or not abstract or not published or not abs_url:
        return None

    authors = []
    for author in entry.findall("atom:author", ATOM_NS):
        name = author.findtext("atom:name", default="", namespaces=ATOM_NS)
        if name:
            authors.append(name)

    pdf_url = ""
    for link in entry.findall("atom:link", ATOM_NS):
        if link.attrib.get("type") == "application/pdf" or link.attrib.get("title") == "pdf":
            pdf_url = link.attrib.get("href", "")
            break

    arxiv_id = abs_url.rsplit("/", 1)[-1]
    paper_id = extract_versionless_id(arxiv_id)
    return Paper(
        paper_id=paper_id,
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=authors,
        published_at=parse_datetime(published),
        abs_url=abs_url,
        pdf_url=pdf_url,
    )


def compact(value: str) -> str:
    return " ".join(value.split())


def infer_title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines():
        candidate = compact(line)
        if not candidate:
            continue
        word_count = len(candidate.split())
        if 2 <= word_count <= 40 and len(candidate) <= 240:
            return candidate[:240]
    return compact(fallback) or "Untitled Paper"


def extract_text_from_pdf(path: Path) -> str:
    result = subprocess.run(
        ["pdftotext", str(path), "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"pdftotext failed for {path}: {result.stderr[:500]}")
    text = result.stdout
    if not compact(text):
        raise RuntimeError(f"No extractable text found in PDF: {path}")
    return text


def extract_text_from_local_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_arxiv_id_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if "arxiv.org" not in host:
        return None
    match = re.search(r"/(?:abs|pdf)/([^/?#]+)", parsed.path)
    if not match:
        return None
    return match.group(1).removesuffix(".pdf")


def fetch_arxiv_paper_by_id(arxiv_id: str) -> Paper:
    params = {"id_list": arxiv_id}
    last_error: Exception | None = None
    for attempt in range(ARXIV_MAX_ATTEMPTS):
        try:
            response = _arxiv_get(params=params)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "").strip()
                if attempt == ARXIV_MAX_ATTEMPTS - 1:
                    break
                wait_seconds = _compute_arxiv_wait_seconds(
                    attempt,
                    retry_after=retry_after,
                    rate_limited=True,
                )
                print(f"arXiv rate limit hit while resolving id {arxiv_id}, retrying in {wait_seconds:.1f}s...")
                time.sleep(wait_seconds)
                continue

            response.raise_for_status()
            root = ET.fromstring(response.text)
            for entry in root.findall("atom:entry", ATOM_NS):
                paper = parse_entry(entry)
                if paper is not None:
                    return paper
            raise RuntimeError(f"No arXiv paper found for identifier: {arxiv_id}")
        except (requests.RequestException, ET.ParseError, RuntimeError) as exc:
            last_error = exc
            if attempt == ARXIV_MAX_ATTEMPTS - 1:
                break
            wait_seconds = _compute_arxiv_wait_seconds(
                attempt,
                retry_after="",
                rate_limited=False,
            )
            print(f"arXiv id lookup failed for {arxiv_id}, retrying in {wait_seconds:.1f}s... ({exc})")
            time.sleep(wait_seconds)

    raise RuntimeError(f"Failed to fetch arXiv paper by id: {arxiv_id}") from last_error


def truncate_text_for_abstract(text: str, limit: int = 5000) -> str:
    cleaned = compact(text)
    if len(cleaned) <= limit:
        return cleaned
    truncated = cleaned[:limit]
    last_period = max(truncated.rfind(". "), truncated.rfind("? "), truncated.rfind("! "))
    if last_period > int(limit * 0.6):
        truncated = truncated[: last_period + 1]
    return truncated.rstrip(" ,;:")


def build_single_paper_from_text(
    *,
    title: str,
    text: str,
    source_label: str,
    authors: list[str] | None = None,
    published_at: datetime | None = None,
    abs_url: str = "",
    pdf_url: str = "",
) -> Paper:
    normalized_title = compact(title) or source_label
    normalized_text = truncate_text_for_abstract(text)
    if not normalized_text:
        raise RuntimeError(f"No text could be extracted from {source_label}")
    return Paper(
        paper_id=re.sub(r"[^a-z0-9]+", "-", normalized_title.lower()).strip("-") or "single-paper",
        arxiv_id="N/A",
        title=normalized_title,
        abstract=normalized_text,
        authors=authors or ["Unknown"],
        published_at=published_at or datetime.now(timezone.utc),
        abs_url=abs_url,
        pdf_url=pdf_url,
        topics={PAPER_SOURCE_TOPIC},
    )


def load_single_paper_from_file(path: Path, title_override: str | None = None) -> Paper:
    resolved = path.expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise RuntimeError(f"Paper file not found: {path}")
    text = extract_text_from_local_file(resolved)
    title = compact(title_override or "") or infer_title_from_text(text, resolved.stem.replace("_", " "))
    return build_single_paper_from_text(
        title=title,
        text=text,
        source_label=str(resolved),
        abs_url=resolved.as_uri(),
        pdf_url=resolved.as_uri() if resolved.suffix.lower() == ".pdf" else "",
    )


def load_single_paper_from_url(url: str, title_override: str | None = None) -> Paper:
    normalized_url = compact(url)
    if not normalized_url:
        raise RuntimeError("The paper URL cannot be empty.")

    arxiv_id = extract_arxiv_id_from_url(normalized_url)
    if arxiv_id:
        paper = fetch_arxiv_paper_by_id(arxiv_id)
        if title_override:
            paper.title = compact(title_override)
        paper.topics.add(PAPER_SOURCE_TOPIC)
        return paper

    response = requests.get(normalized_url, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").lower()
    suffix = Path(urlparse(normalized_url).path).suffix.lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".tmp") as tmp:
        tmp.write(response.content)
        tmp_path = Path(tmp.name)

    try:
        if "pdf" in content_type or tmp_path.suffix.lower() == ".pdf":
            text = extract_text_from_pdf(tmp_path)
            fallback_title = tmp_path.stem
            pdf_url = normalized_url
        else:
            try:
                decoded = response.content.decode(response.encoding or "utf-8", errors="ignore")
            except Exception:
                decoded = response.text
            text = re.sub(r"<[^>]+>", "\n", decoded)
            fallback_title = urlparse(normalized_url).path.rsplit("/", 1)[-1] or normalized_url
            pdf_url = ""
    finally:
        tmp_path.unlink(missing_ok=True)

    title = compact(title_override or "") or infer_title_from_text(text, fallback_title)
    return build_single_paper_from_text(
        title=title,
        text=text,
        source_label=normalized_url,
        abs_url=normalized_url,
        pdf_url=pdf_url,
    )


def collect_new_papers(config: dict[str, Any], seen_state: dict[str, Any], cutoff: datetime) -> list[Paper]:
    seen_ids = set(seen_state.get("processed_ids", []))
    papers_by_id: dict[str, Paper] = {}
    topics = config.get("topics", [])
    max_results = int(config.get("max_results_per_topic", 12))
    for topic in topics:
        topic_name = topic["name"]
        query = topic["query"]
        print(f"Searching topic: {topic_name}")
        try:
            topic_papers = fetch_arxiv(query, max_results=max_results)
        except Exception as exc:
            print(f"Skipping topic '{topic_name}' because arXiv fetch failed: {exc}")
            continue

        for paper in topic_papers:
            if paper.published_at < cutoff:
                continue
            if paper.paper_id in seen_ids:
                continue
            if paper.paper_id not in papers_by_id:
                papers_by_id[paper.paper_id] = paper
            papers_by_id[paper.paper_id].topics.add(topic_name)
        time.sleep(ARXIV_MIN_TOPIC_INTERVAL_SECONDS + random.uniform(0.0, ARXIV_REQUEST_JITTER_SECONDS))

    papers = sorted(
        papers_by_id.values(),
        key=lambda item: item.published_at,
        reverse=True,
    )
    max_papers = int(config.get("max_papers_per_run", 8))
    return papers[:max_papers]


def resolve_topics_for_run(config: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    discovery_mode = config.get("discovery_mode", "static_topics")
    static_topics = config.get("topics", [])
    if discovery_mode != "llm_generated_topics":
        return static_topics, "static_topics"

    research_brief = compact(str(config.get("research_brief", "")))
    if not research_brief:
        if static_topics:
            return static_topics, "static_topics_fallback"
        raise RuntimeError("discovery_mode is llm_generated_topics but research_brief is empty.")

    try:
        planner = OpenAICompatibleSummarizer(
            llm_config=config["llm"],
            summary_language=config.get("summary_language", "en"),
            target_chars=int(config.get("summary_target_chars", 200)),
            summary_sections=config.get("summary_sections", DEFAULT_SUMMARY_SECTIONS),
        )
        topic_count = int(config.get("generated_topics_count", 4))
        topics = planner.plan_topics_from_brief(research_brief, topic_count)
        return topics, "llm_generated_topics"
    except Exception as exc:
        print(f"Topic planning failed, falling back to static topics: {exc}")
        if static_topics:
            return static_topics, "static_topics_fallback"
        raise


def summarize_papers(
    papers: list[Paper],
    config: dict[str, Any],
    *,
    skip_llm: bool,
) -> None:
    if not papers:
        return
    if skip_llm:
        for paper in papers:
            paper.summary = fallback_summary(paper, config.get("summary_sections", DEFAULT_SUMMARY_SECTIONS))
        return

    llm_config = config["llm"]
    summary_backend = str(llm_config.get("summary_backend", "model_api")).strip().lower()
    summary_sections = config.get("summary_sections", DEFAULT_SUMMARY_SECTIONS)
    target_chars = int(config.get("summary_target_chars", 100))
    if summary_backend == "codex_cli":
        project_root = Path(__file__).resolve().parents[1]
        llm_search_config = config.get("llm_search_report", {})
        for index, paper in enumerate(papers, start=1):
            print(f"Summarizing paper {index}/{len(papers)} with Codex CLI: {paper.title}")
            paper.summary = generate_codex_cli_paper_summary(
                project_root=project_root,
                llm_config=llm_config,
                llm_search_config=llm_search_config,
                paper=paper,
                summary_sections=summary_sections,
                target_chars=target_chars,
            )
        return

    summarizer = OpenAICompatibleSummarizer(
        llm_config=llm_config,
        summary_language=config.get("summary_language", "en"),
        target_chars=target_chars,
        summary_sections=summary_sections,
    )
    for index, paper in enumerate(papers, start=1):
        print(f"Summarizing paper {index}/{len(papers)}: {paper.title}")
        try:
            paper.summary = summarizer.summarize(paper)
        except Exception as exc:
            print(f"LLM summarization failed for paper {index}/{len(papers)}; using fallback summary. ({exc})")
            paper.summary = fallback_summary(paper, summary_sections)


def fallback_summary(paper: Paper, summary_sections: list[str]) -> str:
    abstract_excerpt = paper.abstract[:220].rstrip(" ,.;:")
    lower_map = {
        "background": f"The paper is situated in the research setting described by {paper.title}, and the available text mainly outlines the task context and high-level objective.",
        "problem": MISSING_INFO_TEXT,
        "motivation": "The authors aim to address limitations in efficiency, quality, or applicability found in prior approaches.",
        "challenge": MISSING_INFO_TEXT,
        "core method": f"[LLM skipped; excerpt from the source text] {abstract_excerpt}...",
        "method": f"[LLM skipped; excerpt from the source text] {abstract_excerpt}...",
        "approach": f"[LLM skipped; excerpt from the source text] {abstract_excerpt}...",
        "innovation": MISSING_INFO_TEXT,
        "contribution": MISSING_INFO_TEXT,
        "strength": "LLM summarization was skipped, so the available text alone is insufficient for a reliable strengths/weaknesses comparison.",
        "weakness": "LLM summarization was skipped, so the available text alone is insufficient for a reliable strengths/weaknesses comparison.",
        "limitation": "LLM summarization was skipped, so the available text alone is insufficient for a reliable strengths/weaknesses comparison.",
        "comparison": "LLM summarization was skipped, so the available text alone is insufficient for a reliable strengths/weaknesses comparison.",
    }

    def fallback_line(section: str) -> str:
        normalized = section.strip().lower()
        for keyword, text in lower_map.items():
            if keyword in normalized:
                return text
        return MISSING_INFO_TEXT

    return "\n".join(f"- {section}: {fallback_line(section)}" for section in summary_sections)


def render_report(
    papers: list[Paper],
    config: dict[str, Any],
    generated_at_local: datetime,
    cutoff_local: datetime,
    effective_topics: list[dict[str, str]],
    discovery_source: str,
) -> str:
    lines = [
        "# Daily Paper Digest",
        "",
        f"- Generated at: {generated_at_local.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- Search window: last {config.get('history_days', 2)} day(s)",
        f"- Cutoff time: {cutoff_local.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- Active topics: {len(effective_topics)}",
        f"- Topic source: {discovery_source}",
        f"- New papers: {len(papers)}",
        "",
    ]

    if effective_topics:
        lines.append("## Topics Used This Run")
        lines.append("")
        for topic in effective_topics:
            lines.append(f"- {topic['name']}: `{topic['query']}`")
        lines.append("")

    if not papers:
        lines.extend(
            [
                "No new papers matched the configured filters in this run.",
                "",
                "You can rerun later or increase `history_days` to widen the search window.",
                "",
            ]
        )
        return "\n".join(lines)

    for index, paper in enumerate(papers, start=1):
        authors = ", ".join(paper.authors[:6])
        if len(paper.authors) > 6:
            authors += ", ..."
        topic_line = ", ".join(sorted(paper.topics)) or PAPER_SOURCE_TOPIC
        lines.extend(
            [
                f"## {index}. {paper.title}",
                "",
                f"- Topic: {topic_line}",
                f"- Published: {paper.published_at.astimezone(generated_at_local.tzinfo).strftime('%Y-%m-%d %H:%M %Z')}",
                f"- Authors: {authors}",
                f"- Identifier: {paper.arxiv_id}",
                f"- Source: {paper.abs_url or 'N/A'}",
                f"- PDF: {paper.pdf_url or paper.abs_url or 'N/A'}",
                "",
                "### Structured Summary",
                "",
                paper.summary,
                "",
            ]
        )
    return "\n".join(lines)


def render_single_paper_report(
    paper: Paper,
    config: dict[str, Any],
    generated_at_local: datetime,
    source_description: str,
) -> str:
    lines = [
        "# Single Paper Summary",
        "",
        f"- Generated at: {generated_at_local.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- Source input: {source_description}",
        f"- Identifier: {paper.arxiv_id}",
        f"- Published: {paper.published_at.astimezone(generated_at_local.tzinfo).strftime('%Y-%m-%d %H:%M %Z')}",
        f"- Authors: {', '.join(paper.authors)}",
        f"- Source URL: {paper.abs_url or 'N/A'}",
        f"- PDF URL: {paper.pdf_url or 'N/A'}",
        "",
        f"## {paper.title}",
        "",
        "### Structured Summary",
        "",
        paper.summary,
        "",
    ]
    return "\n".join(lines)


def write_report(output_dir: Path, generated_at_local: datetime, report: str) -> Path:
    return write_named_report(output_dir, generated_at_local, report, suffix="")


def write_named_report(
    output_dir: Path,
    generated_at_local: datetime,
    report: str,
    *,
    suffix: str,
) -> Path:
    year_dir = output_dir / str(generated_at_local.year)
    year_dir.mkdir(parents=True, exist_ok=True)
    timestamp = generated_at_local.strftime("%Y-%m-%d_%H-%M-%S")
    report_path = year_dir / f"{timestamp}{suffix}.md"
    report_path.write_text(report + "\n", encoding="utf-8")
    latest_name = "latest.md" if not suffix else f"latest{suffix}.md"
    latest_path = output_dir / latest_name
    shutil.copyfile(report_path, latest_path)
    update_index(output_dir)
    return report_path


def update_index(output_dir: Path) -> None:
    report_paths = sorted(
        [
            path
            for path in output_dir.rglob("*.md")
            if path.name not in {"latest.md", "latest_llm.md", "latest_single.md", "index.md", "README.md"}
        ],
        reverse=True,
    )
    lines = [
        "# Research Updates Index",
        "",
        "Browse generated reports by date:",
        "",
    ]
    if not report_paths:
        lines.append("No reports yet.")
    else:
        for path in report_paths[:60]:
            rel = path.relative_to(output_dir)
            label = rel.stem
            lines.append(f"- [{label}]({rel.as_posix()})")
    lines.append("")
    (output_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")


def update_root_readme_with_latest_llm(project_root: Path, llm_report_path: Path | None) -> None:
    if llm_report_path is None or not llm_report_path.exists():
        return

    readme_path = project_root / "README.md"
    if not readme_path.exists():
        return

    latest_report = llm_report_path.read_text(encoding="utf-8").strip()
    managed_block = (
        f"{LATEST_LLM_README_START}\n"
        "## Latest LLM Report\n\n"
        f"{latest_report}\n"
        f"{LATEST_LLM_README_END}\n"
    )

    readme_text = readme_path.read_text(encoding="utf-8").rstrip() + "\n"
    pattern = re.compile(
        rf"\n?{re.escape(LATEST_LLM_README_START)}.*?{re.escape(LATEST_LLM_README_END)}\n?",
        re.DOTALL,
    )
    if pattern.search(readme_text):
        updated = pattern.sub("\n" + managed_block, readme_text).rstrip() + "\n"
    else:
        updated = readme_text.rstrip() + "\n\n" + managed_block
    readme_path.write_text(updated, encoding="utf-8")


def maybe_generate_llm_search_report(
    config: dict[str, Any],
    generated_at_local: datetime,
    output_dir: Path,
    *,
    skip_llm: bool,
    llm_group: str | None = None,
    manual_run: bool = False,
) -> Path | None:
    llm_search_config = config.get("llm_search_report", {})
    if skip_llm or not llm_search_config or not llm_search_config.get("enabled", False):
        return None

    theme = compact(str(llm_search_config.get("theme", "")))
    if not theme:
        topic_names = [topic["name"] for topic in config.get("topics", []) if topic.get("name")]
        theme = "; ".join(topic_names) if topic_names else "Large-model systems optimization"

    history_days = int(llm_search_config.get("history_days", config.get("history_days", 7)))
    paper_count = int(llm_search_config.get("paper_count", 10))
    use_web_search_tool = bool(llm_search_config.get("use_web_search_tool", True))
    include_web_search_sources = bool(llm_search_config.get("include_web_search_sources", True))
    backend = str(llm_search_config.get("backend", "model_api")).strip().lower()
    rotation_mode = str(llm_search_config.get("rotation_mode", "all")).strip().lower()
    summary_sections = config.get("summary_sections", DEFAULT_SUMMARY_SECTIONS)
    timestamp = generated_at_local.strftime("%Y-%m-%d_%H-%M-%S")
    output_filename = f"{timestamp}_llm.md"
    existing_titles = collect_existing_llm_titles_for_recent_days(
        output_dir,
        generated_at_local,
        lookback_days=3,
    )

    try:
        groups = llm_search_config.get("groups") or []
        group_paths: list[Path] = []
        if not groups:
            groups = [
                {
                    "name": "default",
                    "suffix": "_llm",
                    "theme": theme,
                    "focus_prompt": "",
                }
            ]

        if llm_group:
            requested = llm_group.strip().lower()
            if requested == "group1":
                groups = [groups[0]]
            elif requested == "group2":
                groups = [groups[1]] if len(groups) > 1 else [groups[0]]
            elif requested == "all":
                pass
            else:
                raise RuntimeError(f"Unsupported --llm-group value: {llm_group}")
        elif manual_run and len(groups) > 1:
            pass
        elif rotation_mode == "alternate_daily" and len(groups) > 1:
            if generated_at_local.hour < 15:
                groups = [groups[0]]
            else:
                groups = [groups[1]]

        for group in groups:
            group_theme = compact(str(group.get("theme", theme))) or theme
            group_suffix = str(group.get("suffix", "_llm")).strip() or "_llm"
            group_focus_prompt = compact(str(group.get("focus_prompt", "")))
            group_paper_count = int(group.get("paper_count", paper_count))
            group_output_filename = f"{timestamp}{group_suffix}.md"

            if backend == "codex_cli":
                project_root = Path(__file__).resolve().parents[1]
                llm_report = generate_codex_cli_search_report(
                    project_root=project_root,
                    llm_search_config=llm_search_config,
                    theme=group_theme,
                    history_days=history_days,
                    paper_count=group_paper_count,
                    output_filename=group_output_filename,
                    summary_sections=summary_sections,
                    existing_titles=existing_titles,
                    focus_prompt=group_focus_prompt,
                )
            else:
                summarizer = OpenAICompatibleSummarizer(
                    llm_config=config["llm"],
                    summary_language=config.get("summary_language", "en"),
                    target_chars=int(config.get("summary_target_chars", 200)),
                    summary_sections=summary_sections,
                )
                llm_report = summarizer.generate_llm_search_report(
                    theme=group_theme,
                    history_days=history_days,
                    paper_count=group_paper_count,
                    output_filename=group_output_filename,
                    summary_sections=summary_sections,
                    use_web_search_tool=use_web_search_tool,
                    include_web_search_sources=include_web_search_sources,
                    existing_titles=existing_titles,
                )
            group_paths.append(write_named_report(output_dir, generated_at_local, llm_report, suffix=group_suffix))

        if len(group_paths) == 1:
            return group_paths[0]

        combined_lines = ["# Grouped LLM Research Digest", ""]
        for group_path in group_paths:
            combined_lines.append(f"## {group_path.stem}")
            combined_lines.append("")
            combined_lines.append(group_path.read_text(encoding="utf-8").strip())
            combined_lines.append("")
        combined_report = "\n".join(combined_lines).rstrip() + "\n"
        return write_named_report(output_dir, generated_at_local, combined_report, suffix="_llm")
    except Exception as exc:
        print(f"LLM search report generation failed and will be skipped: {exc}")
        return None


def update_seen_state(
    seen_state: dict[str, Any],
    papers: list[Paper],
    generated_at_utc: datetime,
) -> dict[str, Any]:
    state = {
        "processed_ids": list(seen_state.get("processed_ids", [])),
        "updated_at": generated_at_utc.isoformat(),
        "papers": dict(seen_state.get("papers", {})),
    }
    processed_ids = set(state["processed_ids"])
    for paper in papers:
        processed_ids.add(paper.paper_id)
        state["papers"][paper.paper_id] = {
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "published_at": paper.published_at.isoformat(),
            "topics": sorted(paper.topics),
            "last_seen_at": generated_at_utc.isoformat(),
        }
    state["processed_ids"] = sorted(processed_ids)
    return state


def build_single_paper_config(config: dict[str, Any], title_override: str | None = None) -> dict[str, Any]:
    single_config = dict(config)
    single_config.setdefault("summary_language", "en")
    single_config.setdefault("summary_sections", list(DEFAULT_SUMMARY_SECTIONS))
    if title_override:
        single_config["single_paper_title"] = compact(title_override)
    return single_config


def run_single_paper_mode(
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    now_local: datetime,
) -> int:
    source_count = int(bool(args.paper_file)) + int(bool(args.paper_url))
    if source_count != 1:
        raise RuntimeError("Specify exactly one of --paper-file or --paper-url.")

    single_config = build_single_paper_config(config, args.paper_title)
    if args.paper_file:
        paper = load_single_paper_from_file(args.paper_file, title_override=args.paper_title)
        source_description = str(args.paper_file)
    else:
        paper = load_single_paper_from_url(args.paper_url, title_override=args.paper_title)
        source_description = args.paper_url

    summarize_papers([paper], single_config, skip_llm=args.skip_llm)
    report = render_single_paper_report(paper, single_config, now_local, source_description)
    report_path = write_named_report(args.output_dir, now_local, report, suffix="_single")
    print(f"Wrote single-paper report to {report_path}")
    return 0


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate daily research paper digests and single-paper summaries.")
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "paper_agent" / "config.json",
        help="Path to the config JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "research_updates",
        help="Directory used for markdown reports.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=project_root / "paper_agent" / "data" / "seen_papers.json",
        help="JSON file that stores processed paper ids.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip the LLM summary call and use a local fallback summary instead.",
    )
    parser.add_argument(
        "--history-days",
        type=int,
        default=None,
        help="Optional override for the history window in days.",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="Optional override for the maximum number of papers per run.",
    )
    parser.add_argument(
        "--llm-group",
        type=str,
        default=None,
        help="Optional LLM report group override: group1, group2, or all.",
    )
    parser.add_argument(
        "--paper-file",
        type=Path,
        default=None,
        help="Summarize a single local paper file instead of running the daily digest. Supports text files and PDFs.",
    )
    parser.add_argument(
        "--paper-url",
        type=str,
        default=None,
        help="Summarize a single paper from a URL instead of running the daily digest. arXiv URLs are resolved via the API when possible.",
    )
    parser.add_argument(
        "--paper-title",
        type=str,
        default=None,
        help="Optional title override for single-paper mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    load_env_file(project_root / ".env.local")
    config = load_json(args.config, default={})
    if not config:
        raise RuntimeError(f"Config file not found or empty: {args.config}")

    if args.history_days is not None:
        config["history_days"] = args.history_days
    if args.max_papers is not None:
        config["max_papers_per_run"] = args.max_papers

    timezone_name = config.get("timezone", "Asia/Shanghai")
    local_tz = ZoneInfo(timezone_name)
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc.astimezone(local_tz)

    if args.paper_file or args.paper_url:
        return run_single_paper_mode(args=args, config=config, now_local=now_local)

    github_event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip().lower()
    manual_run = not github_event_name or github_event_name == "workflow_dispatch"
    cutoff_utc = now_utc - timedelta(days=int(config.get("history_days", 2)))
    cutoff_local = cutoff_utc.astimezone(local_tz)
    effective_topics, discovery_source = resolve_topics_for_run(config)
    effective_config = dict(config)
    effective_config["topics"] = effective_topics

    seen_state = load_json(
        args.state_file,
        default={"processed_ids": [], "updated_at": None, "papers": {}},
    )
    papers = collect_new_papers(effective_config, seen_state, cutoff_utc)
    summarize_papers(papers, effective_config, skip_llm=args.skip_llm)
    report = render_report(
        papers,
        effective_config,
        now_local,
        cutoff_local,
        effective_topics=effective_topics,
        discovery_source=discovery_source,
    )
    report_path = write_report(args.output_dir, now_local, report)
    llm_report_path = maybe_generate_llm_search_report(
        effective_config,
        now_local,
        args.output_dir,
        skip_llm=args.skip_llm,
        llm_group=args.llm_group,
        manual_run=manual_run,
    )
    update_root_readme_with_latest_llm(project_root, llm_report_path)
    updated_state = update_seen_state(seen_state, papers, now_utc)
    save_json(args.state_file, updated_state)

    print(f"Wrote report to {report_path}")
    if llm_report_path is not None:
        print(f"Wrote LLM search report to {llm_report_path}")
    print(f"Processed {len(papers)} new paper(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
