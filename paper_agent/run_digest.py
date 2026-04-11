from __future__ import annotations

import argparse
import json
import os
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
from urllib.parse import urlencode

import requests
from zoneinfo import ZoneInfo


ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "daily-paper-agent/1.0"
LATEST_LLM_README_START = "<!-- LATEST_LLM_REPORT_START -->"
LATEST_LLM_README_END = "<!-- LATEST_LLM_REPORT_END -->"
DEFAULT_SUMMARY_SECTIONS = [
    "背景",
    "问题",
    "动机",
    "挑战",
    "核心方法",
    "创新点",
    "优缺点对比",
]
PROVIDER_CONFIGS = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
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
        f"标题：{paper.title}\n"
        f"作者：{', '.join(paper.authors[:8])}\n"
        f"发布时间：{paper.published_at.date().isoformat()}\n"
        f"原始摘要：{paper.abstract}"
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
        self.base_url = (
            (llm_config.get("base_url") or "").strip()
            or (os.environ.get(base_url_env) or "").strip()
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
                    data = response.json()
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

    def plan_topics_from_brief(self, research_brief: str, topic_count: int) -> list[dict[str, str]]:
        prompt = (
            "你需要根据用户的研究兴趣，为 arXiv API 生成检索主题。\n"
            "请输出严格 JSON，对象格式为 {\"topics\": [...]}，不要输出任何额外解释。\n"
            f"请生成 {topic_count} 个主题，每个主题都必须包含两个字段：`name` 和 `query`。\n"
            "要求：\n"
            "1. `name` 用英文短语，适合做日报小标题。\n"
            "2. `query` 必须是 arXiv API 可用的 `search_query` 语法，只使用 `all:`、`cat:`、括号、`AND`、`OR` 与英文双引号。\n"
            "3. 查询要尽量聚焦“系统优化、效率、吞吐、延迟、推理或训练流水线优化”，避免过宽泛。\n"
            "4. 搜索范围不能只限于强化学习后训练，必须能够覆盖以下五类方向：RLHF/RLVR/DPO/GRPO/PPO 后训练系统优化；rollout 长尾与资源分配优化；speculative decoding 与推理加速；联邦学习训练流程优化；GPU-FHE 加速优化。\n"
            "5. 如果用户兴趣同时包含多个方向，不要把它们错误压缩成单一 RL 后训练主题。\n"
            "4. 优先使用这些分类：cs.CL, cs.LG, cs.AI, cs.DC, 必要时可补充 cs.IR。\n"
            "6. 不要生成彼此几乎完全重复的主题。\n"
            "7. 不要输出 markdown 代码块。\n\n"
            f"用户研究兴趣：{research_brief}"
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
        section_labels = "、".join(summary_sections)
        prompt = (
            build_literature_report_prompt(
                theme=theme,
                history_days=history_days,
                paper_count=paper_count,
                output_filename=output_filename,
                summary_sections=summary_sections,
                require_web_search=False,
                existing_titles=existing_titles,
            )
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
        system_prompt = "你是一名科研情报助手，擅长把论文摘要压缩成高密度、可信、简洁的中文摘要。"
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
                    data = response.json()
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


def normalize_summary(text: str, target_chars: list[str]) -> str:
    normalized_lines = []
    seen_sections = set()
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip().strip('"').strip()
        if not line:
            continue
        if line.startswith(("-", "*")):
            line = line[1:].strip()
        matched_section = None
        for section in target_chars:
            if line.startswith(f"{section}:") or line.startswith(f"{section}："):
                matched_section = section
                break
        if matched_section is None:
            if normalized_lines:
                normalized_lines[-1] = normalized_lines[-1] + " " + line
            continue
        content = line.split("：", 1)[1] if "：" in line else line.split(":", 1)[1]
        normalized_lines.append(f"- {matched_section}：{content.strip()}")
        seen_sections.add(matched_section)

    for section in target_chars:
        if section not in seen_sections:
            normalized_lines.append(f"- {section}：摘要未充分说明。")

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
            authors = ["待核验"]

        normalized_candidates.append(
            {
                "title": str(item.get("title", "待核验")).strip() or "待核验",
                "year": str(item.get("year", "待核验")).strip() or "待核验",
                "venue": str(item.get("venue", "待核验")).strip() or "待核验",
                "authors": authors,
                "identifier": str(item.get("identifier", "待核验")).strip() or "待核验",
                "link": str(item.get("link", "待核验")).strip() or "待核验",
                "summary": str(item.get("summary", "待核验")).strip() or "待核验",
                "relevance": str(item.get("relevance", "待核验")).strip() or "待核验",
                "tag": str(item.get("tag", "待核验")).strip() or "待核验",
                "priority": str(item.get("priority", "待定")).strip() or "待定",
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
    section_labels = "、".join(summary_sections)
    search_clause = (
        "必须使用网页搜索获取最新信息。\n"
        if require_web_search
        else "若支持网页搜索，请优先使用网页搜索获取最新信息。\n"
    )
    scope_clause = (
        "搜索范围必须同时覆盖以下 5 个方向，不要错误地只聚焦强化学习后训练："
        "1）RLHF、RLVR、DPO、GRPO、PPO 等后训练或对齐流程中的系统优化；"
        "2）rollout budget allocation、resource allocation、长尾 rollout 优化、test-time scaling；"
        "3）speculative decoding、self-speculative decoding、draft-target decoding、推理加速；"
        "4）联邦学习（Federated Learning）训练流程优化、计算通信重叠；"
        "5）GPU 上全同态加密（FHE）的加速优化，包括 kernel fusion、memory access optimization 等。\n"
    )
    if focus_prompt:
        scope_clause = f"{focus_prompt}\n"
    return (
        f"请围绕“{theme}”主题，检索近 {history_days} 天内的 {paper_count} 篇最相关论文，"
        "优先覆盖 CCF-A 类顶会、顶刊、高质量论文与有代表性的综述/技术报告。"
        "不必刻意优先某位作者，而应优先保证主题相关性、时效性与系统优化价值。\n"
        f"{scope_clause}"
        f"请将结果写成适合保存为 `{output_filename}` 的 Markdown 正文，不要输出代码块。\n"
        "输出要求：\n"
        "1. 按子方向分组，每个子方向用二级标题。\n"
        "2. 每篇论文至少包含：标题、年份、会议/期刊、作者、DOI 或 arXiv 编号、原文链接、1-2 句摘要、与主题的相关性说明。\n"
        "3. 每篇论文都要添加标签，如 baseline / survey / method / benchmark。\n"
        "4. 每篇论文最后要额外标注：必读 / 可选 / 待定。\n"
        f"5. 每篇论文必须使用以下部分逐项概括：{section_labels}。\n"
        "6. 如果会议/期刊、DOI、链接等信息无法确认，请写“待核验”，不要编造。\n"
        f"7. {search_clause}"
        "8. 整篇输出要像一份高质量的研究助理日报，适合直接阅读。\n"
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
            "以下论文标题近期已经总结过，请尽量不要再次选择：\n"
            f"{title_lines}\n"
        )
    return (
        f"请使用网页搜索，围绕“{theme}”主题，在近 {history_days} 天内找到最多 {paper_count} 篇最相关论文。\n"
        f"{focus_prompt}\n"
        "这一步只做轻量候选检索，不要写成长综述。\n"
        "输出必须是严格 JSON，不要输出代码块，格式如下：\n"
        "{\"candidates\": [{\"title\": \"...\", \"year\": \"...\", \"venue\": \"...\", \"authors\": [\"...\"], \"identifier\": \"...\", \"link\": \"...\", \"summary\": \"...\", \"relevance\": \"...\", \"tag\": \"...\", \"priority\": \"必读/可选/待定\"}]}\n"
        "要求：\n"
        "1. 只返回候选论文列表，不要附加额外解释。\n"
        "2. 每篇论文都必须显式包含 authors 字段，尽量给出完整作者列表；如果只能确认部分作者，至少给出前 3 位；如果完全无法确认，写 [\"待核验\"]，不要省略该字段。\n"
        "3. 每篇论文只写一句摘要和一句相关性说明。\n"
        "4. 如果 DOI/会议/编号无法确认，写“待核验”。\n"
        "5. 候选数量不超过要求上限。\n"
        "6. 不要执行任何本地文件检索命令。\n"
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
    section_labels = "、".join(summary_sections)
    return (
        f"请基于下面已经检索好的候选论文列表，为主题“{theme}”生成一份 Markdown 研究助理日报，保存文件名目标为 `{output_filename}`。\n"
        "这一步不要再次联网搜索，也不要查本地文件，只根据给定候选列表组织输出。\n"
        "输出要求：\n"
        "1. 按子方向分组，每个子方向用二级标题。\n"
        "2. 每篇论文保留这些字段：标题、年份、会议/期刊、作者、DOI 或 arXiv 编号、原文链接、1-2 句摘要、与主题的相关性说明。\n"
        "3. 候选列表里的 authors 若是数组，请在正文中自然连接成作者列表；只有当候选里明确是 [\"待核验\"] 时，才输出“待核验”。\n"
        "4. 每篇论文都要标注标签（baseline / survey / method / benchmark）和推荐级别（必读 / 可选 / 待定）。\n"
        f"5. 每篇论文必须补充以下结构化总结部分：{section_labels}。\n"
        "6. 每个结构化部分尽量简洁，但要有实质信息，不要只写空泛套话。\n"
        "7. 不要输出代码块。\n\n"
        f"候选列表：\n{candidates_json}\n"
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
            if stripped.startswith("- 标题："):
                title = stripped.split("：", 1)[1].strip()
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
        "当前最值得",
        "当前主题下",
        "后续联网核验建议",
        "核验风险说明",
        "对“",
        "对\"",
        "建议后续重点补检索",
        "可能遗漏但值得补看",
        "简短结论",
        "研究判断与跟进建议",
    )
    if cleaned.startswith(blacklist_prefixes):
        return None
    # 只保留更像论文标题的条目：长度适中，且不以明显说明性短语开头。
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
        + "\n\n请不要使用网页搜索，也不要补充摘要之外的外部信息。"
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
        header_lines.append("已检测到 web_search 工具调用。")
        header_lines.append("")
        header_lines.append("检索来源：")
        for source in sources[:20]:
            header_lines.append(f"- {source}")
        header_lines.append("")
    else:
        header_lines.append("本次未检测到 web_search 工具调用。")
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


def fetch_arxiv(query: str, max_results: int) -> list[Paper]:
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urlencode(params)}"
    last_error: Exception | None = None
    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=60,
            )
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "").strip()
                if attempt == max_attempts - 1:
                    break
                wait_seconds = int(retry_after) if retry_after.isdigit() else 3 * (attempt + 1)
                print(f"arXiv rate limit hit, retrying in {wait_seconds}s...")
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
            if attempt == max_attempts - 1:
                break
            wait_seconds = 3 * (attempt + 1)
            print(f"arXiv request failed, retrying in {wait_seconds}s... ({exc})")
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
        time.sleep(3)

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
            summary_language=config.get("summary_language", "zh-CN"),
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
            paper.summary = fallback_summary(paper)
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
        summary_language=config.get("summary_language", "zh-CN"),
        target_chars=target_chars,
        summary_sections=summary_sections,
    )
    for index, paper in enumerate(papers, start=1):
        print(f"Summarizing paper {index}/{len(papers)}: {paper.title}")
        paper.summary = summarizer.summarize(paper)


def fallback_summary(paper: Paper) -> str:
    abstract_excerpt = paper.abstract[:220].rstrip(" ,.;:")
    return "\n".join(
        [
            f"- 背景：论文围绕 {paper.title} 所涉及的研究场景展开，原始摘要主要描述了任务背景与研究目标。",
            "- 问题：摘要未充分说明。",
            "- 动机：作者希望解决现有方法在效率、效果或适用范围上的不足。",
            "- 挑战：摘要未充分说明。",
            f"- 核心方法：[未调用 LLM，以下为原文摘要节选] {abstract_excerpt}...",
            "- 创新点：摘要未充分说明。",
            "- 优缺点对比：未调用 LLM，建议人工结合原文进一步判断方法优势与局限。",
        ]
    )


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
        f"- 生成时间: {generated_at_local.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- 检索窗口: 最近 {config.get('history_days', 2)} 天",
        f"- 截止时间: {cutoff_local.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- 关注主题数: {len(effective_topics)}",
        f"- 主题来源: {discovery_source}",
        f"- 新论文数量: {len(papers)}",
        "",
    ]

    if effective_topics:
        lines.append("## 本次检索主题")
        lines.append("")
        for topic in effective_topics:
            lines.append(f"- {topic['name']}: `{topic['query']}`")
        lines.append("")

    if not papers:
        lines.extend(
            [
                "今天没有检索到满足条件的新论文。",
                "",
                "可以稍后手动重跑，或者把 `history_days` 调大一点。",
                "",
            ]
        )
        return "\n".join(lines)

    for index, paper in enumerate(papers, start=1):
        authors = ", ".join(paper.authors[:6])
        if len(paper.authors) > 6:
            authors += ", ..."
        topic_line = ", ".join(sorted(paper.topics))
        lines.extend(
            [
                f"## {index}. {paper.title}",
                "",
                f"- 方向: {topic_line}",
                f"- 发布时间: {paper.published_at.astimezone(generated_at_local.tzinfo).strftime('%Y-%m-%d %H:%M %Z')}",
                f"- 作者: {authors}",
                f"- arXiv: [{paper.arxiv_id}]({paper.abs_url})",
                f"- PDF: [link]({paper.pdf_url or paper.abs_url})",
                "",
                "### 结构化总结",
                "",
                paper.summary,
                "",
            ]
        )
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
            if path.name not in {"latest.md", "latest_llm.md", "index.md", "README.md"}
        ],
        reverse=True,
    )
    lines = [
        "# Research Updates Index",
        "",
        "按日期查看历史快报：",
        "",
    ]
    if not report_paths:
        lines.append("暂无日报。")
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
        theme = "；".join(topic_names) if topic_names else "大语言模型系统优化"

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
                    summary_language=config.get("summary_language", "zh-CN"),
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

        combined_lines = ["# 大模型系统优化分组研究助理日报", ""]
        for group_path in group_paths:
            combined_lines.append(f"## {group_path.stem}")
            combined_lines.append("")
            combined_lines.append(group_path.read_text(encoding='utf-8').strip())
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


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate a daily research paper digest.")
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
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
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
