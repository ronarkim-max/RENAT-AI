llama.cpp b12977 (MIT, see LICENSE): LoRA->GGUF conversion scripts and gguf-py, unmodified, used on the PC to convert RENAT LoRA adapters for llama-server --lora.
- 2026-12-13: conversion/qwen.py honours RENAT_NO_SHARED_MERGE=1 or an output path containing "no-shared-merge" (skip _merge_shared_input) for LoRA-compatible bases (F-028).
