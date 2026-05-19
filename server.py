# -*- coding: utf-8 -*-
"""
图片审核 Web API — 部署到宝塔后可通过 HTTP 调用。

支持在请求时动态选择供应商（Claude / Qwen / DeepSeek 等）。

启动方式（本地调试）：
    python server.py

部署到宝塔后，通过 宝塔 → 网站 → Python 项目 来管理。
"""

import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

# 读取 .env 文件（本地开发用，服务器上用宝塔环境变量替代）
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

from flask import Flask, request, jsonify

from image_reviewer import ImageReviewer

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
        return jsonify({"error": str(e)}), 500

    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except:
                pass


@app.route("/health", methods=["GET"])
def health():
    """健康检查"""
    # 延迟初始化默认审核器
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

    return jsonify({
        "status": "ok",
        "default_provider": default_reviewer.provider,
        "default_model": default_reviewer.model,
    })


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
    app.run(host="0.0.0.0", port=port, debug=False)
