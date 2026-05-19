# 图片合规审核工具

调用视觉 API（支持多供应商）审核**电话卡（SIM卡）+ 护照**图片是否满足系统要求。

## 功能

- ✅ 审核电话卡图片：号码、二维码、条形码、条形码下方数字是否清晰可见
- ✅ 审核护照图片：页面是否遮挡、图像是否清晰、号码和头像是否可辨认
- ✅ **多供应商支持**：Anthropic Claude / DeepSeek / 通义千问 / GLM / OpenAI
- ✅ 支持单张图片（电话卡+护照在同一张）或分开传入两张图片
- ✅ 批量审核目录中所有图片
- ✅ 返回结构化 JSON 结果，含通过/不通过及具体原因

## 快速开始

### 1. 安装依赖

```bash
cd image-reviewer
pip install -r requirements.txt
```

### 2. 设置供应商和 API Key

```bash
cp .env.example .env
```

编辑 `.env`，选择供应商并填入对应 Key：

**选项 A — Anthropic（Claude，默认）**
```ini
PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

**选项 B — DeepSeek**
```ini
PROVIDER=openai
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
OPENAI_MODEL=deepseek-vl2
OPENAI_BASE_URL=https://api.deepseek.com
```

**选项 C — 通义千问**
```ini
PROVIDER=openai
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
OPENAI_MODEL=qwen-vl-plus
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

**选项 D — 其他 OpenAI 兼容服务**
```ini
PROVIDER=openai
OPENAI_API_KEY=sk-xxx
OPENAI_MODEL=your-model-name
OPENAI_BASE_URL=https://your-api-endpoint/v1
```

### 3. 运行审核

```bash
# 使用 .env 中的默认供应商
python review_cli.py --image ../test_samples/combined.jpg

# 临时切换到 DeepSeek
python review_cli.py --image test.jpg --provider openai --base-url https://api.deepseek.com

# 分开传入两张图片
python review_cli.py --phone-card card.jpg --passport passport.jpg

# 批量审核目录
python review_cli.py --batch-dir ./samples

# JSON 格式输出
python review_cli.py --image test.jpg --json
```

## 作为模块使用

```python
from image_reviewer import ImageReviewer

# 使用 Anthropic（Claude）
reviewer = ImageReviewer(provider="anthropic")
result = reviewer.review("path/to/image.jpg")

# 或使用 DeepSeek
reviewer = ImageReviewer(
    provider="openai",
    model="deepseek-vl2",
    base_url="https://api.deepseek.com",
)
result = reviewer.review(phone_card="card.jpg", passport="passport.jpg")

print(f"是否通过: {result.passed}")
for item in result.items:
    print(f"  {item.name}: {'OK' if item.passed else 'FAIL'}")
    if not item.passed:
        for reason in item.reasons:
            print(f"    - {reason}")
```

## 审核标准

| 物品 | 要求 |
|------|------|
| 电话卡 | 号码清晰可见、二维码清晰可见、条形码清晰可见、条形码下方数字清晰可见 |
| 护照 | 页面无遮挡、图像清晰、证件号码可辨认、头像照片可辨认 |

任何一项不满足即判定为 **不通过**，并在 `reasons` 中列出具体原因。

## 项目结构

```
image-reviewer/
├── image_reviewer.py   # 核心审核模块（供应商抽象 + Claude / OpenAI 后端）
├── review_cli.py       # 命令行工具
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量模板（含多供应商配置示例）
└── README.md           # 本文件
```
