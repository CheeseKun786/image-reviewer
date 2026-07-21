# -*- coding: utf-8 -*-
"""
提示词兼容模块 — 实际内容已拆分到 passport_prompts.py 和 invoice_prompts.py
保留此文件仅为向后兼容。
"""

from passport_prompts import SYSTEM_PROMPT, REVIEW_PROMPT_TEMPLATE  # noqa: F401
from invoice_prompts import INVOICE_SYSTEM_PROMPT, INVOICE_RECOGNIZE_TEMPLATE  # noqa: F401
