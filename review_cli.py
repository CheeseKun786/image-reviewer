#!/usr/bin/env python3
"""
电话卡 + 护照图片合规审核 CLI

用法：
  # 默认 Anthropic（Claude）
  python review_cli.py --image samples/combined.jpg

  # DeepSeek
  python review_cli.py --image test.jpg --provider openai --base-url https://api.deepseek.com

  # 两张图片分开
  python review_cli.py --phone-card card.jpg --passport passport.jpg

  # 批量审核目录中的图片
  python review_cli.py --batch-dir ./samples

  # 输出为 JSON
  python review_cli.py --image test.jpg --json
"""

import argparse
import json
import sys
import logging
from pathlib import Path

from image_reviewer import ImageReviewer


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


BATCH_IGNORE_ERRORS = (FileNotFoundError, ValueError, json.JSONDecodeError, KeyError, IndexError)


def batch_review(directory: str, reviewer: ImageReviewer) -> list[dict]:
    """批量审核目录中的图片"""
    img_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    path = Path(directory)
    images = sorted(
        [f for f in path.iterdir() if f.suffix.lower() in img_extensions]
    )

    if not images:
        print(f"  目录中未找到图片文件: {directory}")
        return []

    results = []
    for img in images:
        label = f"  [{img.name}]"
        try:
            result = reviewer.review(image_path=img)
            passed_str = "PASS" if result.passed else "FAIL"
            print(f"{label} {passed_str}  {result.summary[:60]}")
            results.append({
                "file": str(img),
                "result": result.model_dump(),
            })
        except BATCH_IGNORE_ERRORS as e:
            print(f"{label} ERROR: {e}")
            results.append({
                "file": str(img),
                "error": str(e),
            })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="电话卡 + 护照图片合规审核工具（支持多供应商）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  %(prog)s --image sample.jpg
  %(prog)s --phone-card card.jpg --passport passport.jpg
  %(prog)s --batch-dir ./samples --json
  %(prog)s --image test.jpg --provider openai --base-url https://api.deepseek.com
        """,
    )

    # 供应商
    provider_group = parser.add_argument_group("供应商配置")
    provider_group.add_argument(
        "--provider",
        default=None,
        choices=["anthropic", "openai"],
        help="API 供应商: anthropic (默认) / openai（DeepSeek/通义千问等）",
    )
    provider_group.add_argument(
        "--base-url",
        default=None,
        help="API 地址（仅 openai 模式需要），如 https://api.deepseek.com",
    )

    # 输入方式
    input_group = parser.add_argument_group("输入方式")
    input_group.add_argument(
        "--image", "-i",
        help="单张图片路径（同时包含电话卡和护照）",
    )
    input_group.add_argument(
        "--phone-card", "-c",
        help="电话卡图片路径",
    )
    input_group.add_argument(
        "--passport", "-p",
        help="护照图片路径",
    )
    input_group.add_argument(
        "--batch-dir", "-b",
        help="批量审核目录中的所有图片",
    )

    # 选项
    parser.add_argument(
        "--model", "-m",
        default=None,
        help="模型名称（覆盖环境变量或默认值）",
    )
    parser.add_argument(
        "--json", "-j",
        action="store_true",
        help="以 JSON 格式输出结果",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="原图模式：不压缩不转格式，原样发送（最高精度，但较慢）",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="API 请求超时秒数（默认 300，raw 模式大图建议加大）",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="输出调试信息",
    )

    args = parser.parse_args()

    setup_logging(args.verbose)

    # 检查输入
    has_single = args.image is not None
    has_separate = args.phone_card is not None or args.passport is not None
    has_batch = args.batch_dir is not None

    if sum([has_single, has_separate, has_batch]) != 1:
        parser.error("请选择且仅选择一种输入方式：--image / --phone-card+--passport / --batch-dir")

    try:
        reviewer_kwargs = {
            "provider": args.provider,
            "model": args.model,
            "raw_mode": args.raw,
            "timeout": args.timeout,
        }
        if args.base_url:
            reviewer_kwargs["base_url"] = args.base_url

        reviewer = ImageReviewer(**reviewer_kwargs)

        # ---- 单张图片 ----
        if args.image:
            result = reviewer.review(image_path=args.image)
            if args.json:
                print(result.model_dump_json(indent=2))
            else:
                _print_result(result, args.image)

        # ---- 分开的图片 ----
        elif args.phone_card or args.passport:
            result = reviewer.review(
                phone_card=args.phone_card,
                passport=args.passport,
            )
            label = f"phone_card={args.phone_card}, passport={args.passport}"
            if args.json:
                print(result.model_dump_json(indent=2))
            else:
                _print_result(result, label)

        # ---- 批量审核 ----
        elif args.batch_dir:
            results = batch_review(args.batch_dir, reviewer)
            if args.json:
                print(json.dumps(results, ensure_ascii=False, indent=2))
            else:
                passed = sum(1 for r in results if r.get("result", {}).get("passed"))
                failed = sum(1 for r in results if r.get("result", {}).get("passed") is False)
                errors = sum(1 for r in results if "error" in r)
                total = len(results)
                print(f"\n{'='*40}")
                print(f"  批量审核完成: 共 {total} 张")
                print(f"  PASS: {passed}  FAIL: {failed}", end="")
                if errors:
                    print(f"  ERROR: {errors}", end="")
                print()

    except FileNotFoundError as e:
        print(f"ERROR: 文件未找到 - {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"ERROR: 配置错误 - {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if args.verbose:
            raise
        sys.exit(1)


def _print_result(result, label: str):
    """友好打印审核结果"""
    border = "=" * 50
    status = "PASS" if result.passed else "FAIL"
    print(f"\n{border}")
    print(f"  审核结果: {status}")
    print(f"  文件: {label}")
    print(f"  供应商: {result.summary}")
    print(border)

    for item in result.items:
        icon = "[OK]" if item.passed else "[x]"
        print(f"\n  {icon} {item.name}:")
        if item.passed:
            print(f"      合规")
        else:
            for reason in item.reasons:
                print(f"      - {reason}")

    print(f"\n  Summary: {result.summary}")
    print(border)


if __name__ == "__main__":
    main()
