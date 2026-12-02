# -*- coding: utf-8 -*-
"""
图片审核 Web API — 部署到宝塔后可通过 HTTP 调用。

支持在请求时动态选择供应商（Claude / Qwen / DeepSeek 等）。

启动方式（本地调试）：
    python server.py

部署到宝塔后，通过 宝塔 → 网站 → Python 项目 来管理。
"""

import json
import os
import sys
import tempfile
import time
import logging
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

# 读取 .env 文件（本地开发用，服务器上用宝塔环境变量替代）
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

from flask import Flask, request, jsonify

from image_reviewer import ImageReviewer

from passport_prompts import SYSTEM_PROMPT as PASSPORT_SYSTEM_PROMPT, REVIEW_PROMPT_TEMPLATE as PASSPORT_REVIEW_PROMPT_TEMPLATE
from passport_tel_prompts import SYSTEM_PROMPT as PASSPORT_TEL_SYSTEM_PROMPT, REVIEW_PROMPT_TEMPLATE as PASSPORT_TEL_REVIEW_PROMPT_TEMPLATE
from imei_prompts import SYSTEM_PROMPT as IMEI_SYSTEM_PROMPT, REVIEW_PROMPT_TEMPLATE as IMEI_REVIEW_PROMPT_TEMPLATE
from invoice_prompts import INVOICE_SYSTEM_PROMPT, INVOICE_RECOGNIZE_TEMPLATE
from invoice_prompts import INVOICE_IMAGE_SYSTEM_PROMPT, INVOICE_IMAGE_RECOGNIZE_PROMPT

# ========== 日志配置 ==========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ========== 多模型配置（参考 translate_excel.py / 阿里百炼优先 → DeepSeek 降级）=====
QUOTA_EXHAUSTED_KEYWORDS = [
    "quota", "insufficient", "balance", "token limit", "exceeded",
    "account", "billing", "credit", "rate limit", "too many requests",
    "充值", "余额不足", "配额不足", "已用完",
]

# 运行时缓存：{模型索引: 禁用时间戳}，5分钟后自动恢复
_disabled_model_indices = {}
DISABLE_RECOVERY_SECONDS = 300  # 5分钟后自动恢复重试


def _is_quota_error(status_code, response_text):
    """判断响应是否为配额耗尽错误"""
    if status_code == 402:
        return True
    text_lower = (response_text or "").lower()
    for kw in QUOTA_EXHAUSTED_KEYWORDS:
        if kw.lower() in text_lower:
            return True
    return False


def _is_model_disabled(config_idx):
    """检查模型是否被禁用，超过恢复时间则自动解禁"""
    if config_idx not in _disabled_model_indices:
        return False
    disabled_time = _disabled_model_indices[config_idx]
    if time.time() - disabled_time > DISABLE_RECOVERY_SECONDS:
        logger.info(f"模型 #{config_idx} 禁用已超过 {DISABLE_RECOVERY_SECONDS}s，自动恢复")
        del _disabled_model_indices[config_idx]
        return False
    return True


def _disable_model(config_idx, reason=""):
    """禁用模型并记录时间"""
    _disabled_model_indices[config_idx] = time.time()
    logger.warning(f"模型 #{config_idx} 被禁用，原因: {reason}，{DISABLE_RECOVERY_SECONDS}s 后自动恢复")


def _get_llm_configs():
    """从环境变量构建模型配置列表，阿里百炼多模型自动降级"""
    configs = []

    bailian_key = os.getenv("BAILIAN_API_KEY", "")
    bailian_url = os.getenv("BAILIAN_BASE_URL", "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    if not bailian_key:
        return configs

    # 阿里百炼模型列表：按优先级排列，前一个失败自动降级到下一个
    bailian_models = [
        os.getenv("BAILIAN_MODEL", "deepseek-v4-flash-0731"),  # 主模型
        "deepseek-v4.1-flash",
        "deepseek-v4-pro-0813",
        "deepseek-v4-pro",
    ]
    for model_name in bailian_models:
        configs.append({
            "provider": "ali_bailian",
            "api_key": bailian_key,
            "base_url": bailian_url,
            "model": model_name,
            "max_retries": 1,
        })

    return configs


def _call_llm_for_invoice(prompt, system_prompt):
    """多模型降级调用，支持自动恢复"""
    from openai import OpenAI

    llm_configs = _get_llm_configs()
    if not llm_configs:
        logger.error("未配置任何 AI 模型，请检查环境变量")
        return None, None, None

    last_error = None
    for config_idx, model_cfg in enumerate(llm_configs):
        # 检查是否被禁用（会自动恢复）
        if _is_model_disabled(config_idx):
            continue

        retries = model_cfg.get("max_retries", 3)
        provider = model_cfg["provider"]
        model_name = model_cfg["model"]
        client = OpenAI(api_key=model_cfg["api_key"], base_url=model_cfg["base_url"], timeout=45)

        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                    max_tokens=2048,
                )
                result = (response.choices[0].message.content or "").strip()
                logger.info(f"✅ {provider}/{model_name} 调用成功，返回 {len(result)} 字符")
                return result, provider, model_name

            except Exception as e:
                msg = str(e)
                last_error = msg
                # 配额耗尽 → 跳至下一个模型
                if _is_quota_error(0, msg):
                    logger.warning(f"⚠️ {provider} 配额不足/限流，切换备用模型")
                    _disable_model(config_idx, "配额不足")
                    break
                if "429" in msg or "rate" in msg.lower():
                    wait = 2 ** attempt
                    logger.warning(f"⚠️ {provider} 限流，等待 {wait}s 后重试...")
                    time.sleep(wait)
                else:
                    logger.error(f"❌ {provider}/{model_name} API 错误: {msg[:200]}")
                    time.sleep(1)

        # 所有重试失败 → 标记禁用（5分钟后自动恢复）
        _disable_model(config_idx, f"重试失败: {last_error[:100] if last_error else 'unknown'}")

    logger.error(f"所有 AI 模型均不可用，最后错误: {last_error}")
    return None, None, None


def _call_llm_for_review(image_url, system_prompt, review_prompt, review_name="图片"):
    """通用图片审核调用（支持护照、IMEI 等）。
    参考 /recognize-invoice 的降级逻辑，但发送图片 base64 而非纯文本。
    返回 (result_dict, error_msg) — 成功时 result_dict 有值、error_msg 为 None；失败时反之。
    """
    from openai import OpenAI
    from image_reviewer import _resolve_image_source, _encode_image

    # 1. 下载并编码图片（压缩后发送，降低 token 消耗、缓解 TPM 限流）
    try:
        image_path = _resolve_image_source(image_url)
        b64_data, media_type = _encode_image(
            str(image_path),
            max_long_side=1600,
            jpeg_quality=85,
            raw_mode=False,
        )
    except Exception as e:
        logger.error(f"{review_name}审核 — 图片下载/编码失败: {e}")
        return None, f"图片下载或编码失败: {e}"

    llm_configs = _get_llm_configs()
    if not llm_configs:
        logger.error("未配置任何 AI 模型，请检查环境变量")
        return None, "未配置任何 AI 模型，请检查环境变量（BAILIAN_API_KEY 等）"

    # 审核专用模型（可通过环境变量覆盖，默认 qwen3.7-plus）
    # 兼容旧配置 PASSPORT_MODEL，优先读取 REVIEW_MODEL
    review_model = os.getenv("REVIEW_MODEL") or os.getenv("PASSPORT_MODEL", "qwen3.7-plus")

    last_error = None
    for config_idx, model_cfg in enumerate(llm_configs):
        if _is_model_disabled(config_idx):
            # 记录被跳过的模型，避免最终 last_error 为 None 掩盖真实原因
            last_error = f"模型 #{config_idx} ({model_cfg['model']}) 处于禁用恢复期"
            logger.info(f"跳过已禁用模型 #{config_idx} ({model_cfg['model']})")
            continue

        retries = model_cfg.get("max_retries", 1)
        provider = model_cfg["provider"]
        # 百炼用审核专用模型，其他供应商保持原配置
        model_name = review_model if provider == "ali_bailian" else model_cfg["model"]
        client = OpenAI(
            api_key=model_cfg["api_key"],
            base_url=model_cfg["base_url"],
            timeout=360
        )

        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": [
                            {"type": "text", "text": review_prompt},
                            {"type": "image_url", "image_url": {
                                "url": f"data:{media_type};base64,{b64_data}"
                            }},
                        ]},
                    ],
                    temperature=0.1,
                    max_tokens=1024,
                )
                result_text = (response.choices[0].message.content or "").strip()
                logger.info(f"✅ {provider}/{model_name} {review_name}审核成功，返回 {len(result_text)} 字符")

                parsed = _parse_review_result(result_text)
                if parsed:
                    parsed["_provider"] = provider
                    parsed["_model"] = model_name
                    return parsed, None

                # JSON 解析失败，记录日志并尝试下一个模型
                logger.warning(f"{review_name}审核结果 JSON 解析失败，原始响应: {result_text[:200]}")
                last_error = f"JSON 解析失败: {result_text[:100]}"

            except Exception as e:
                msg = str(e)
                last_error = msg
                if _is_quota_error(0, msg):
                    logger.warning(f"⚠️ {provider} 配额不足/限流，切换备用模型")
                    _disable_model(config_idx, "配额不足")
                    break
                if "429" in msg or "rate" in msg.lower():
                    wait = 2 ** attempt
                    logger.warning(f"️ {provider} 限流，等待 {wait}s 后重试...")
                    time.sleep(wait)
                else:
                    logger.error(f"❌ {provider}/{model_name} API 错误: {msg[:200]}")
                    time.sleep(1)

        _disable_model(config_idx, f"重试失败: {last_error[:100] if last_error else 'unknown'}")

    logger.error(f"所有 AI 模型均不可用，最后错误: {last_error}")
    return None, f"所有 AI 模型均不可用（最后错误: {last_error}）"


def _parse_review_result(text):
    """解析通用审核 JSON 结果，兼容 markdown 包裹、中文标点等"""
    cleaned = text.strip()
    # 剥离 markdown 代码块包裹
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:]) if len(lines) > 1 else cleaned
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

    # 提取 JSON：从第一个 { 到最后一个 }
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start:end + 1]

    # 替换中文标点（AI 偶尔混用）
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")

    try:
        data = json.loads(cleaned)
        return {
            "passed": data.get("passed", False),
            "items": data.get("items", []),
            "summary": data.get("summary", ""),
        }
    except json.JSONDecodeError:
        return None


def _call_llm_for_invoice_image(image_b64, media_type):
    """识别发票图片中的开票信息。返回 (result_dict, error_msg)。"""
    from openai import OpenAI

    llm_configs = _get_llm_configs()
    if not llm_configs:
        return None, "未配置任何 AI 模型"

    # 发票图片识别用视觉模型
    invoice_vision_model = os.getenv("INVOICE_VISION_MODEL", "qwen3.7-plus")

    last_error = None
    for config_idx, model_cfg in enumerate(llm_configs):
        if _is_model_disabled(config_idx):
            continue

        retries = model_cfg.get("max_retries", 1)
        provider = model_cfg["provider"]
        model_name = invoice_vision_model if provider == "ali_bailian" else model_cfg["model"]
        client = OpenAI(
            api_key=model_cfg["api_key"],
            base_url=model_cfg["base_url"],
            timeout=180
        )

        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": INVOICE_IMAGE_SYSTEM_PROMPT},
                        {"role": "user", "content": [
                            {"type": "text", "text": INVOICE_IMAGE_RECOGNIZE_PROMPT},
                            {"type": "image_url", "image_url": {
                                "url": f"data:{media_type};base64,{image_b64}"
                            }},
                        ]},
                    ],
                    temperature=0.1,
                    max_tokens=2048,
                )
                result_text = (response.choices[0].message.content or "").strip()
                logger.info(f"发票图片识别成功 ({provider}/{model_name})，返回 {len(result_text)} 字符")

                parsed = _parse_invoice_result(result_text)
                if parsed:
                    parsed["_provider"] = provider
                    parsed["_model"] = model_name
                    return parsed, None

                logger.warning(f"发票图片 JSON 解析失败: {result_text[:200]}")
                last_error = f"JSON 解析失败: {result_text[:100]}"

            except Exception as e:
                msg = str(e)
                last_error = msg
                if _is_quota_error(0, msg):
                    logger.warning(f"⚠️ {provider} 配额不足/限流，切换备用模型")
                    _disable_model(config_idx, "配额不足")
                    break
                if "429" in msg or "rate" in msg.lower():
                    wait = 2 ** attempt
                    logger.warning(f"⚠️ {provider} 限流，等待 {wait}s 后重试...")
                    time.sleep(wait)
                else:
                    logger.error(f"❌ {provider}/{model_name} API 错误: {msg[:200]}")
                    time.sleep(1)

        _disable_model(config_idx, f"重试失败: {last_error[:100] if last_error else 'unknown'}")

    logger.error(f"所有 AI 模型均不可用，最后错误: {last_error}")
    return None, f"所有 AI 模型均不可用（最后错误: {last_error}）"


def _parse_invoice_result(text):
    """解析发票识别的 JSON 结果，兼容各种格式异常"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:]) if len(lines) > 1 else cleaned
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start:end + 1]

    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


app = Flask(__name__)

# ---------- 默认审核器 ----------

def create_default_reviewer():
    """从环境变量创建默认审核器"""
    provider = os.getenv("PROVIDER", "anthropic")
    kwargs = {"provider": provider}

    if provider == "anthropic":
        kwargs["api_key"] = os.getenv("ANTHROPIC_API_KEY")
    elif provider == "openai":
        kwargs["api_key"] = os.getenv("OPENAI_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")

    kwargs["model"] = os.getenv("MODEL")
    kwargs["raw_mode"] = os.getenv("RAW_MODE", "true").lower() == "true"
    kwargs["timeout"] = int(os.getenv("TIMEOUT", "300"))

    return ImageReviewer(**{k: v for k, v in kwargs.items() if v is not None})


default_reviewer = None  # 延迟初始化
PROVIDER_DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-6",
    "openai": "qwen3.6-plus",
}

# 支持的图片格式
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ---------- 路由 ----------

@app.route("/review", methods=["POST"])
def review_image():
    """
    审核图片。支持两种方式：
    1. 上传文件：POST multipart/form-data，字段名 image
    2. 传 URL：POST form-data 或 JSON，字段名 url

    其他参数：
      - provider: anthropic / openai（可选）
      - model:    模型名（可选）

    返回 JSON：
      {
        "passed": true/false,
        "items": [...],
        "summary": "..."
      }
    """
    tmp_path = None
    try:
        # ---- 获取图片：上传文件 或 URL ----
        image_source = None
        ext = ".jpg"

        if "image" in request.files:
            file = request.files["image"]
            if file.filename == "":
                return jsonify({"error": "未选择文件"}), 400
            ext = Path(file.filename).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                return jsonify({
                    "error": f"不支持的图片格式: {ext}，支持: {', '.join(ALLOWED_EXTENSIONS)}"
                }), 400
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            tmp_path = tmp.name
            file.save(tmp_path)
            image_source = tmp_path

        elif "url" in request.form or "url" in request.json:
            url = request.form.get("url") or request.json.get("url")
            from image_reviewer import _resolve_image_source
            image_source = str(_resolve_image_source(url))
            ext = Path(image_source).suffix.lower()
            tmp_path = image_source  # 让 finally 清理

        else:
            return jsonify({"error": "请上传图片文件（字段名 image）或传入图片 URL（字段名 url）"}), 400

        # ---- 选择供应商 ----
        provider = request.form.get("provider") or (request.json.get("provider") if request.is_json else None) or os.getenv("PROVIDER", "anthropic")
        model = request.form.get("model") or (request.json.get("model") if request.is_json else None)

        if provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            reviewer = ImageReviewer(
                provider="anthropic",
                api_key=api_key,
                model=model or os.getenv("MODEL") or "claude-sonnet-4-6",
                raw_mode=True,
                timeout=300,
            )
        elif provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
            reviewer = ImageReviewer(
                provider="openai",
                api_key=api_key,
                model=model or os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "qwen3.6-plus",
                base_url=os.getenv("OPENAI_BASE_URL"),
                raw_mode=True,
                timeout=300,
            )
        else:
            return jsonify({"error": f"不支持的供应商: {provider}，可选 anthropic / openai"}), 400

        if not api_key:
            return jsonify({"error": f"供应商 {provider} 的 API Key 未配置"}), 500

        # ---- 执行审核 ----
        result = reviewer.review(image_path=image_source)

        resp = result.model_dump()
        resp["_provider"] = provider
        resp["_model"] = reviewer.model
        return jsonify(resp)

    except Exception as e:
        logger.error(f"图片审核异常: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except:
                pass


@app.route("/recognize-invoice-image", methods=["POST"])
def recognize_invoice_image():
    """
    AI 识别发票图片 — 从截图/照片中提取开票信息。
    接收 base64 图片，调用视觉模型识别。

    请求：POST JSON { "image": "base64字符串", "media_type": "image/png" }
    返回：{ "order_no": "", "goods_name": "", ... }
    """
    try:
        data = request.get_json(silent=True) or {}
        image_b64 = (data.get("image") or "").strip()
        media_type = (data.get("media_type") or "image/png").strip()

        if not image_b64:
            return jsonify({"error": "请提供图片 base64 数据"}), 400

        # 去除 data:xxx;base64, 前缀
        if "," in image_b64 and image_b64.startswith("data:"):
            header, image_b64 = image_b64.split(",", 1)
            if ";" in header:
                media_type = header.split(";")[0].replace("data:", "")

        logger.info(f"收到发票图片识别请求，图片格式: {media_type}")

        result, error_msg = _call_llm_for_invoice_image(image_b64, media_type)

        if result is None:
            return jsonify({"error": error_msg or "识别失败"}), 500

        # 补齐缺省字段
        defaults = {
            "order_no": "", "goods_name": "", "goods_num": 0,
            "unit_price": "", "price": "", "in_company": "",
            "invoice_no": "", "in_address": "", "in_mobile": "",
            "in_bank": "", "in_account": "", "email": "",
            "ship_price": "", "invoice_type": 2, "desc": "",
            "goods_items": [],
        }
        for key, default in defaults.items():
            result.setdefault(key, default)

        logger.info(f"发票图片识别完成: model={result.get('_model')}")
        return jsonify(result)

    except Exception as e:
        logger.error(f"发票图片识别异常: {e}", exc_info=True)
        return jsonify({"error": f"识别失败: {str(e)}"}), 500


@app.route("/health", methods=["GET"])
def health():
    """健康检查 — 显示模型可用状态"""
    global default_reviewer
    if default_reviewer is None:
        try:
            default_reviewer = create_default_reviewer()
        except Exception as e:
            return jsonify({
                "status": "warning",
                "message": f"审核器初始化失败: {e}",
                "hint": "请检查环境变量是否配置正确",
            })

    # 统计模型可用性
    llm_configs = _get_llm_configs()
    model_status = []
    for idx, cfg in enumerate(llm_configs):
        disabled = _is_model_disabled(idx)
        model_status.append({
            "provider": cfg["provider"],
            "model": cfg["model"],
            "available": not disabled,
            "disabled_since": datetime.fromtimestamp(_disabled_model_indices[idx]).strftime('%H:%M:%S') if idx in _disabled_model_indices else None,
        })

    return jsonify({
        "status": "ok",
        "default_provider": default_reviewer.provider,
        "default_model": default_reviewer.model,
        "llm_models": model_status,
    })


@app.route("/recognize-invoice", methods=["POST"])
def recognize_invoice():
    """
    AI 识别发票信息 — 从任意格式的粘贴文本中提取发票相关字段。
    支持多模型自动降级：阿里百炼 → DeepSeek（参考 translate_excel.py 逻辑）。

    请求：POST JSON { "text": "粘贴的文本内容..." }
    返回：{ "order_no": "", "goods_name": "", ... }
    """
    try:
        data = request.get_json(silent=True) or {}
        raw_text = (data.get("text") or "").strip()

        if not raw_text:
            return jsonify({"error": "请输入要识别的文本"}), 400

        logger.info(f"收到发票识别请求，文本长度: {len(raw_text)}")

        prompt = INVOICE_RECOGNIZE_TEMPLATE.format(raw_text=raw_text)
        result_text, provider, model_name = _call_llm_for_invoice(prompt, INVOICE_SYSTEM_PROMPT)

        if result_text is None:
            return jsonify({"error": "所有 AI 模型均不可用，请稍后重试"}), 500

        # 剥离可能的 markdown 包裹
        if result_text.startswith("```"):
            lines = result_text.split("\n")
            result_text = "\n".join(lines[1:]) if len(lines) > 1 else result_text
            if result_text.endswith("```"):
                result_text = result_text[:-3].strip()

        # 提取 JSON：从第一个 { 到最后一个 }
        start = result_text.find("{")
        end = result_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            result_text = result_text[start:end + 1]

        # 替换中文标点为英文标点（AI 偶尔混用）
        result_text = result_text.replace("\u201c", '"').replace("\u201d", '"')  # 中文双引号
        result_text = result_text.replace("\u2018", "'").replace("\u2019", "'")  # 中文单引号

        try:
            result = json.loads(result_text)
        except json.JSONDecodeError:
            # JSON 解析失败，降级为正则逐字段提取
            import re
            result = {}
            field_patterns = {
                "order_no": r'"order_no"\s*:\s*"([^"]*)"',
                "goods_name": r'"goods_name"\s*:\s*"([^"]*)"',
                "goods_num": r'"goods_num"\s*:\s*(\d+)',
                "unit_price": r'"unit_price"\s*:\s*"([^"]*)"',
                "price": r'"price"\s*:\s*"([^"]*)"',
                "in_company": r'"in_company"\s*:\s*"([^"]*)"',
                "invoice_no": r'"invoice_no"\s*:\s*"([^"]*)"',
                "in_address": r'"in_address"\s*:\s*"([^"]*)"',
                "in_mobile": r'"in_mobile"\s*:\s*"([^"]*)"',
                "in_bank": r'"in_bank"\s*:\s*"([^"]*)"',
                "in_account": r'"in_account"\s*:\s*"([^"]*)"',
                "email": r'"email"\s*:\s*"([^"]*)"',
                "ship_price": r'"ship_price"\s*:\s*"([^"]*)"',
                "invoice_type": r'"invoice_type"\s*:\s*(\d+)',
                "desc": r'"desc"\s*:\s*"([^"]*)"',
            }
            for field, pattern in field_patterns.items():
                m = re.search(pattern, result_text)
                if m:
                    val = m.group(1)
                    if field in ("goods_num", "invoice_type"):
                        result[field] = int(val)
                    else:
                        result[field] = val

        # 补齐缺省字段
        defaults = {
            "order_no": "", "goods_name": "", "goods_num": 0,
            "unit_price": "", "price": "", "in_company": "",
            "invoice_no": "", "in_address": "", "in_mobile": "",
            "in_bank": "", "in_account": "", "email": "",
            "ship_price": "", "invoice_type": 2, "desc": "",
            "goods_items": [],
        }
        for key, default in defaults.items():
            result.setdefault(key, default)

        result["_provider"] = provider
        result["_model"] = model_name
        logger.info(f"发票识别成功，使用 {provider}/{model_name}")
        return jsonify(result)

    except json.JSONDecodeError:
        return jsonify({"error": "AI 返回格式异常，请重试"}), 500
    except Exception as e:
        logger.error(f"发票识别异常: {e}", exc_info=True)
        return jsonify({"error": f"识别失败: {str(e)}"}), 500


@app.route("/review-passport", methods=["POST"])
def review_passport():
    """
    AI 审核护照图片 — 使用阿里百炼 qwen3.7-plus。
    支持两种上传方式：
      1. 传 URL：POST form-data / JSON，字段名 url
      2. 传文件：POST multipart/form-data，字段名 image

    可选参数 prompt_type：
      - tel     → 印尼 Telkomsel 提示词（passport_tel_prompts）
      - 其他/缺省 → 意大利 Windtre 提示词（passport_prompts）

    返回：{ "passed": true/false, "items": [...], "summary": "..." }
    """
    tmp_path = None
    try:
        image_url = None

        # 情况 1：直接上传文件
        if "image" in request.files:
            file = request.files["image"]
            if file.filename == "":
                return jsonify({"error": "未选择文件"}), 400
            ext = Path(file.filename).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                return jsonify({
                    "error": f"不支持的图片格式: {ext}，支持: {', '.join(ALLOWED_EXTENSIONS)}"
                }), 400
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            tmp_path = tmp.name
            file.save(tmp_path)
            image_url = tmp_path

        # 情况 2：传 URL
        if image_url is None:
            data = request.get_json(silent=True) or {}
            image_url = (data.get("url") or request.form.get("url") or "").strip()

        if not image_url:
            return jsonify({"error": "请提供图片 URL（字段名 url）或上传图片文件（字段名 image）"}), 400

        # 按 prompt_type 选择提示词：tel → 印尼，其他 → 意大利
        data = request.get_json(silent=True) or {}
        prompt_type = (request.form.get("prompt_type") or data.get("prompt_type") or "").strip()
        if prompt_type == "tel":
            system_prompt, review_prompt, review_name = (
                PASSPORT_TEL_SYSTEM_PROMPT, PASSPORT_TEL_REVIEW_PROMPT_TEMPLATE, "护照(印尼)"
            )
        else:
            system_prompt, review_prompt, review_name = (
                PASSPORT_SYSTEM_PROMPT, PASSPORT_REVIEW_PROMPT_TEMPLATE, "护照(意大利)"
            )

        logger.info(f"收到护照审核请求[{review_name}]，图片来源: {str(image_url)[:100]}...")

        result, error_msg = _call_llm_for_review(
            image_url,
            system_prompt,
            review_prompt,
            review_name=review_name
        )

        if result is None:
            return jsonify({"error": error_msg or "审核失败"}), 500

        logger.info(f"护照审核[{review_name}]完成: passed={result.get('passed')}, model={result.get('_model')}")
        return jsonify(result)

    except Exception as e:
        logger.error(f"护照审核异常: {e}", exc_info=True)
        return jsonify({"error": f"审核失败: {str(e)}"}), 500

    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


@app.route("/review-imei", methods=["POST"])
def review_imei():
    """
    AI 审核 IMEI 照片 — 使用阿里百炼 qwen3.7-plus。
    支持两种上传方式：
      1. 传 URL：POST form-data / JSON，字段名 url
      2. 传文件：POST multipart/form-data，字段名 image

    返回：{ "passed": true/false, "items": [...], "summary": "..." }
    """
    tmp_path = None
    try:
        image_url = None

        # 情况 1：直接上传文件
        if "image" in request.files:
            file = request.files["image"]
            if file.filename == "":
                return jsonify({"error": "未选择文件"}), 400
            ext = Path(file.filename).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                return jsonify({
                    "error": f"不支持的图片格式: {ext}，支持: {', '.join(ALLOWED_EXTENSIONS)}"
                }), 400
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            tmp_path = tmp.name
            file.save(tmp_path)
            image_url = tmp_path

        # 情况 2：传 URL
        if image_url is None:
            data = request.get_json(silent=True) or {}
            image_url = (data.get("url") or request.form.get("url") or "").strip()

        if not image_url:
            return jsonify({"error": "请提供图片 URL（字段名 url）或上传图片文件（字段名 image）"}), 400

        logger.info(f"收到 IMEI 审核请求，图片来源: {str(image_url)[:100]}...")

        result, error_msg = _call_llm_for_review(
            image_url,
            IMEI_SYSTEM_PROMPT,
            IMEI_REVIEW_PROMPT_TEMPLATE,
            review_name="IMEI"
        )

        if result is None:
            return jsonify({"error": error_msg or "审核失败"}), 500

        logger.info(f"IMEI 审核完成: passed={result.get('passed')}, model={result.get('_model')}")
        return jsonify(result)

    except Exception as e:
        logger.error(f"IMEI 审核异常: {e}", exc_info=True)
        return jsonify({"error": f"审核失败: {str(e)}"}), 500

    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


@app.route("/", methods=["GET"])
def index():
    return """
    <h1>图片合规审核 API</h1>
    <p>支持动态切换供应商</p>
    <hr>
    <h3>📌 调用示例</h3>
    <pre>
# Claude
curl -X POST https://你的域名/review \\
  -F "image=@图片.jpg" \\
  -F "provider=anthropic" \\
  -F "model=claude-opus-4-7"

# Qwen
curl -X POST https://你的域名/review \\
  -F "image=@图片.jpg" \\
  -F "provider=openai" \\
  -F "model=qwen3.6-plus"
    </pre>
    <hr>
    <h3>🧪 在线测试</h3>
    <form action="/review" method="post" enctype="multipart/form-data">
        <p>
            供应商:
            <select name="provider">
                <option value="anthropic">Claude</option>
                <option value="openai">Qwen</option>
            </select>
        </p>
        <p>模型: <input name="model" placeholder="留空用默认模型" size="30"></p>
        <p><input type="file" name="image" accept="image/*"></p>
        <button type="submit">提交审核</button>
    </form>
    """


# ---------- 启动 ----------

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print(f"启动审核 API 服务: http://0.0.0.0:{port}")
    if default_reviewer is None:
        try:
            default_reviewer = create_default_reviewer()
        except Exception as e:
            print(f"  审核器初始化失败: {e}（访问 /health 查看详情）")
    if default_reviewer:
        print(f"  默认供应商: {default_reviewer.provider}")
        print(f"  默认模型: {default_reviewer.model}")
    print()
    print("  请求时可通过 provider 参数切换:")
    print("    - provider=anthropic → Claude")
    print("    - provider=openai    → Qwen / DeepSeek")
    print()

    # 打印 LLM 模型配置
    llm_configs = _get_llm_configs()
    print(f"  发票识别 LLM 模型配置 ({len(llm_configs)} 个):")
    for cfg in llm_configs:
        print(f"    - {cfg['provider']}/{cfg['model']}")
    if not llm_configs:
        print("    ⚠️ 未配置任何模型，请检查环境变量")
    print()
    app.run(host="0.0.0.0", port=port, debug=False)
