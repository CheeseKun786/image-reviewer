# -*- coding: utf-8 -*-
"""
图片合规审核模块 — 调用多供应商视觉 API 审核电话卡 + 护照图片。

支持供应商：
- anthropic（Claude，默认）
- openai（兼容 DeepSeek、通义千问、GLM、OpenAI 等）

用法：
    from image_reviewer import ImageReviewer, ReviewResult

    # 使用 Anthropic（Claude）
    reviewer = ImageReviewer(provider="anthropic")
    result = reviewer.review("path/to/image.jpg")

    # 使用 DeepSeek
    reviewer = ImageReviewer(
        provider="openai",
        api_key="sk-xxx",
        model="deepseek-vl2",
        base_url="https://api.deepseek.com",
    )
    result = reviewer.review(phone_card="card.jpg", passport="passport.jpg")
    print(result.model_dump_json(indent=2))
"""

import os
import base64
import json
import logging
from pathlib import Path
from typing import Optional, Union

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from passport_prompts import SYSTEM_PROMPT, REVIEW_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

class ItemResult(BaseModel):
    """单个物品（电话卡/护照）的审核结果"""
    name: str = Field(description="物品名称：phone_card 或 passport")
    passed: bool = Field(description="该物品是否合规")
    reasons: list[str] = Field(default_factory=list, description="如果不合规，列出具体原因")


class ReviewResult(BaseModel):
    """整体审核结果"""
    passed: bool = Field(description="全部物品均合规则为 True")
    items: list[ItemResult] = Field(description="每个物品的独立审核结果")
    summary: str = Field(default="", description="综合评语（通过/不通过及原因）")

    @classmethod
    def from_api_response(cls, text: str) -> "ReviewResult":
        """从 API 返回的 JSON 文本解析结果（兼容可能出现的 markdown 代码块包裹）"""
        cleaned = text.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1]
            if "```" in cleaned:
                cleaned = cleaned.split("```")[0]
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1]
            if "```" in cleaned:
                cleaned = cleaned.split("```")[0]

        cleaned = cleaned.strip()
        data = json.loads(cleaned)
        return cls(**data)



# ---------------------------------------------------------------------------
# 供应商抽象层
# ---------------------------------------------------------------------------

class _AnthropicBackend:
    """Anthropic (Claude) 后端"""

    PROVIDER = "anthropic"

    def __init__(self, api_key: str, model: str, max_tokens: int, **_ignored):
        from anthropic import Anthropic
        self.model = model
        self.max_tokens = max_tokens
        self.client = Anthropic(api_key=api_key)

    @staticmethod
    def _build_content(image_paths: list[tuple[str, str]], prompt_text: str) -> list:
        """构建 Anthropic 格式的 content 块"""
        content = [{"type": "text", "text": prompt_text}]
        for data, mtype in image_paths:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": mtype, "data": data},
            })
        return content

    def call(self, content: list, system_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
        )
        return response.content[0].text


class _OpenAIBackend:
    """OpenAI 兼容后端（DeepSeek / 通义千问 / GLM / OpenAI 等）"""

    PROVIDER = "openai"

    def __init__(self, api_key: str, model: str, max_tokens: int, base_url: Optional[str] = None, timeout: int = 300):
        from openai import OpenAI
        kwargs = {
            "api_key": api_key,
            "timeout": timeout,
        }
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model
        self.max_tokens = max_tokens

    @staticmethod
    def _build_content(image_paths: list[tuple[str, str]], prompt_text: str) -> list:
        """构建 OpenAI 格式的 content 块（data URI）"""
        content = [{"type": "text", "text": prompt_text}]
        for data, mtype in image_paths:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mtype};base64,{data}"},
            })
        return content

    def call(self, content: list, system_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        )
        return response.choices[0].message.content or ""


# 供应商注册表
_BACKENDS = {
    "anthropic": _AnthropicBackend,
    "openai": _OpenAIBackend,
}


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _first_env_var(names: list[str]) -> Optional[str]:
    """依次尝试多个环境变量名，返回第一个有值的"""
    for name in names:
        val = os.getenv(name)
        if val:
            return val
    return None


# ---------------------------------------------------------------------------
# 图片编码（共用）
# ---------------------------------------------------------------------------

def _resolve_image_source(source: Union[str, Path]) -> Path:
    """
    解析图片来源：如果是 URL 则下载到临时文件，否则返回本地路径。
    """
    import tempfile
    import urllib.request
    import ssl

    # 去除首尾空白及可能混入的反引号/引号，避免 URL 被破坏导致 403
    s = str(source).strip().strip("`'\"").strip()
    if s.startswith(("http://", "https://")):
        logger.info("正在下载图片: %s", s[:80])
        # 忽略 SSL 证书验证（兼容自签名证书等场景）
        ctx = ssl._create_unverified_context()
        # 添加浏览器 UA 头和 Referer，避免被 CDN（如腾讯云 COS）拦截
        req = urllib.request.Request(s, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://www.huoban.com/",
        })
        resp = urllib.request.urlopen(req, timeout=30, context=ctx)
        content_type = resp.headers.get("Content-Type", "")

        # 从 Content-Type 推断后缀
        ext_map = {"image/png": ".png", "image/jpeg": ".jpg",
                   "image/webp": ".webp", "image/gif": ".gif", "image/bmp": ".bmp"}
        ext = ".jpg"
        for ct, e in ext_map.items():
            if ct in content_type:
                ext = e
                break

        data = resp.read()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
        tmp.write(data)
        tmp.close()
        logger.info("图片下载完成: %s (%.1fKB)", tmp.name, len(data) / 1024)
        return Path(tmp.name)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"图片文件不存在: {path}")
        return path


def _encode_image(
    image_path: Union[str, Path],
    max_long_side: int = 0,
    max_file_size: int = 3 * 1024 * 1024,
    jpeg_quality: int = 92,
    raw_mode: bool = False,
) -> tuple[str, str]:
    """
    将图片编码为 base64，返回 (base64_data, media_type)。

    支持本地文件路径和 HTTP/HTTPS URL。

    参数：
        raw_mode: True = 完全不做任何压缩/转格式，原样 base64 编码发送
                  适合对审核精度要求极高的场景（如反光检测）
    """
    import io
    from PIL import Image

    path = _resolve_image_source(image_path)

    orig_size = path.stat().st_size

    # ---- RAW 模式：原样发送，不做任何处理 ----
    if raw_mode:
        suffix = path.suffix.lower()
        type_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                     ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}
        media_type = type_map.get(suffix, "image/jpeg")
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        logger.info(
            "RAW 模式: %s (%.1fMB) → %s base64 (%.1fMB)",
            path.name, orig_size / 1024 / 1024, media_type,
            len(data) * 3 / 4 / 1024 / 1024,
        )
        return data, media_type

    # ---- 常规模式：轻微压缩 ----
    img = Image.open(path)
    w, h = img.size

    # 1. 仅当设置了 max_long_side > 0 时才缩放（默认不缩放）
    if max_long_side > 0 and max(w, h) > max_long_side:
        scale = max_long_side / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        logger.info("图片已缩放: %dx%d → %dx%d", w, h, new_w, new_h)

    # 2. 统一转 RGB 并压缩为 JPEG
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    data = base64.b64encode(buf.getvalue()).decode("utf-8")
    file_size = len(buf.getvalue())

    # 3. 仅当体积 > max_file_size 时降质（默认 3MB）
    quality = jpeg_quality
    while file_size > max_file_size and quality > 70:
        quality -= 5
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        data = base64.b64encode(buf.getvalue()).decode("utf-8")
        file_size = len(buf.getvalue())
        logger.info("大图降质: 质量降至 %d，当前 %.1fMB", quality, file_size / 1024 / 1024)

    logger.info(
        "图片编码完成: %s (%d×%d, 原%.1fMB) → JPEG base64 (%.1fKB)",
        path.name, w, h, orig_size / 1024 / 1024, file_size / 1024,
    )
    return data, "image/jpeg"


# ---------------------------------------------------------------------------
# 默认值
# ---------------------------------------------------------------------------

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-6",
    "openai": "deepseek-chat",
}

ENV_KEY_MAP = {
    "anthropic": (["ANTHROPIC_API_KEY"], "CLAUDE_MODEL"),
    "openai": (["OPENAI_API_KEY", "DASHSCOPE_API_KEY"], "OPENAI_MODEL"),
}

ENV_BASE_URL = {
    "openai": "OPENAI_BASE_URL",
}


# ---------------------------------------------------------------------------
# 审核器
# ---------------------------------------------------------------------------

class ImageReviewer:
    """调用视觉 API 对图片进行合规审核（支持多供应商）"""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 1024,
        raw_mode: bool = False,
        timeout: int = 300,
    ):
        """
        Args:
            provider: 供应商名称，可选 "anthropic"(默认) / "openai"
            api_key: API Key，不传则从对应环境变量读取
            model: 模型名，不传则从环境变量或使用默认值
            base_url: API 地址（仅 openai 模式需要），留空则使用 SDK 默认
            max_tokens: 最大输出 token 数
            raw_mode: True = 图片原样发送，不做任何压缩/转格式
            timeout: API 请求超时秒数（默认 300 秒，raw 模式大图建议加大）
        """
        load_dotenv()

        self.provider = (provider or os.getenv("PROVIDER") or "anthropic").lower()
        if self.provider not in _BACKENDS:
            raise ValueError(
                f"不支持的供应商: {self.provider}。可选: {', '.join(_BACKENDS)}"
            )

        backend_cls = _BACKENDS[self.provider]

        # 确定 API Key（支持多个备选环境变量）
        key_envs = ENV_KEY_MAP[self.provider][0]
        api_key = api_key or _first_env_var(key_envs)
        if not api_key:
            env_names = " / ".join(key_envs)
            raise ValueError(
                f"需要设置 {env_names} 环境变量，或通过 api_key 参数传入。"
            )

        # 确定模型
        model_env = ENV_KEY_MAP[self.provider][1]
        self.model = (
            model
            or os.getenv(model_env)
            or DEFAULT_MODELS[self.provider]
        )

        # 确定 base_url（仅 openai 需要）
        base_url_env = ENV_BASE_URL.get(self.provider)
        resolved_base_url = base_url or (os.getenv(base_url_env) if base_url_env else None)

        self.max_tokens = max_tokens
        self.raw_mode = raw_mode
        self._backend = backend_cls(
            api_key=api_key,
            model=self.model,
            max_tokens=max_tokens,
            base_url=resolved_base_url,
            timeout=timeout,
        )

    # ---- 图片编码 ----

    def _collect_image_paths(
        self,
        image_path: Optional[Union[str, Path]] = None,
        phone_card: Optional[Union[str, Path]] = None,
        passport: Optional[Union[str, Path]] = None,
    ) -> list[tuple[str, str]]:
        """
        收集并编码所有图片，返回 [(base64_data, media_type), ...]
        支持三种模式：
        1. 单张图片（包含电话卡+护照）：传入 image_path
        2. 两张图片分别传入：传入 phone_card 和/或 passport
        """
        paths = []
        if image_path:
            paths.append(image_path)
        if phone_card:
            paths.append(phone_card)
        if passport:
            paths.append(passport)

        if not paths:
            raise ValueError("请至少提供一张图片（image_path / phone_card / passport）")

        return [_encode_image(p, raw_mode=self.raw_mode) for p in paths]

    # ---- 核心审核方法 ----

    def review(
        self,
        image_path: Optional[Union[str, Path]] = None,
        phone_card: Optional[Union[str, Path]] = None,
        passport: Optional[Union[str, Path]] = None,
    ) -> ReviewResult:
        """
        审核图片合规性。

        Args:
            image_path: 单张图片路径（同时包含电话卡和护照）
            phone_card: 电话卡图片路径（单独传入）
            passport: 护照图片路径（单独传入）

        Returns:
            ReviewResult 结构化审核结果
        """
        encoded_images = self._collect_image_paths(
            image_path=image_path,
            phone_card=phone_card,
            passport=passport,
        )

        logger.info(
            "正在调用 %s API 审核图片... model=%s, images=%d",
            self.provider, self.model, len(encoded_images),
        )

        content = self._backend._build_content(encoded_images, REVIEW_PROMPT_TEMPLATE)
        text = self._backend.call(content, SYSTEM_PROMPT)

        logger.debug("API 原始响应:\n%s", text)

        result = ReviewResult.from_api_response(text)
        items_summary = ", ".join(
            f"{i.name}={'OK' if i.passed else 'FAIL'}" for i in result.items
        )
        logger.info("审核完成: passed=%s, %s", result.passed, items_summary)
        return result

    # ---- 便捷方法 ----

    def review_single(self, image_path: Union[str, Path]) -> ReviewResult:
        """审核一张同时包含电话卡和护照的图片"""
        return self.review(image_path=image_path)

    def review_separate(
        self,
        phone_card: Union[str, Path],
        passport: Union[str, Path],
    ) -> ReviewResult:
        """分别传入电话卡和护照图片进行审核"""
        return self.review(phone_card=phone_card, passport=passport)


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

def review_image(
    image_path: Union[str, Path],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
) -> ReviewResult:
    """一键审核单张图片"""
    reviewer = ImageReviewer(
        provider=provider, api_key=api_key, model=model, base_url=base_url,
    )
    return reviewer.review(image_path=image_path)


def review_images(
    phone_card: Union[str, Path],
    passport: Union[str, Path],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
) -> ReviewResult:
    """一键审核两张分开的图片"""
    reviewer = ImageReviewer(
        provider=provider, api_key=api_key, model=model, base_url=base_url,
    )
    return reviewer.review(phone_card=phone_card, passport=passport)
