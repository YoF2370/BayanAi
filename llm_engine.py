#!/usr/bin/env python3
"""
LLM backend wrapper for BayanAI.

Supports two backends, selectable via config key "llm_backend":
  - "ollama"   (default): streams tokens via the ollama python client
  - "llamacpp": streams tokens via llama-cpp-python (GGUF models, e.g. LFM-3B)

llama_cpp is imported lazily so that importing this module (and main.py)
never fails when the optional dependency is not installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Dict


class LLMEngine:
    def __init__(self, config: dict):
        self.cfg = config
        self.backend = str(config.get("llm_backend", "ollama")).lower()
        self._llama = None  # lazy Llama instance
        self._ollama = None  # lazy ollama module

    # -- lazy accessors -------------------------------------------------
    def _get_llama(self):
        if self._llama is None:
            model_path = self.cfg.get("llamacpp_model_path", "")
            if not model_path:
                raise RuntimeError(
                    "llm_backend is 'llamacpp' but 'llamacpp_model_path' is not set in config.json. "
                    "Set it to a valid GGUF file, or change llm_backend to 'ollama'."
                )
            p = Path(model_path)
            if not p.is_file():
                raise FileNotFoundError(
                    f"Llama.cpp model file not found: {model_path}. "
                    "Download it manually (it requires HuggingFace access for LFM-3B), "
                    "or change config.json 'llm_backend' to 'ollama'."
                )
            if p.stat().st_size < 1024 * 1024:
                raise ValueError(
                    f"Llama.cpp model looks corrupt or incomplete: {model_path} "
                    f"({p.stat().st_size} bytes). Re-download it, or change "
                    "config.json 'llm_backend' to 'ollama'."
                )
            with open(p, "rb") as f:
                if f.read(4) != b"GGUF":
                    raise ValueError(
                        f"Llama.cpp model is not a valid GGUF file: {model_path}. "
                        "Re-download it, or change config.json 'llm_backend' to 'ollama'."
                    )
            from llama_cpp import Llama
            self._llama = Llama(
                model_path=str(p),
                n_ctx=int(self.cfg.get("llamacpp_n_ctx", 2048)),
                n_threads=int(self.cfg.get("llamacpp_n_threads", 2)),
                n_gpu_layers=int(self.cfg.get("llamacpp_n_gpu_layers", 0)),
                verbose=False,
            )
        return self._llama

    def _get_ollama(self):
        if self._ollama is None:
            import ollama
            self._ollama = ollama
        return self._ollama

    # -- public API -----------------------------------------------------
    def chat_stream(self, messages: List[Dict], options: dict) -> Iterator[str]:
        if self.backend == "llamacpp":
            try:
                yield from self._chat_stream_llamacpp(messages, options)
                return
            except Exception as e:
                # Never let a broken local GGUF mute the assistant: fall back to Ollama.
                print(
                    f"\n[LLM] llama.cpp backend unavailable ({e}); "
                    f"falling back to Ollama ({self.cfg.get('llm_model', 'qwen2.5:3b')}) ..."
                )
                self.backend = "ollama"
        yield from self._chat_stream_ollama(messages, options)

    def _chat_stream_llamacpp(self, messages: List[Dict], options: dict) -> Iterator[str]:
        llama = self._get_llama()
        prompt = self._messages_to_prompt(messages)
        stream = llama(
            prompt,
            max_tokens=int(options.get("num_predict", 120)),
            temperature=float(options.get("temperature", 0.4)),
            top_p=float(options.get("top_p", 0.9)),
            repeat_penalty=float(options.get("repeat_penalty", 1.1)),
            stream=True,
        )
        for chunk in stream:
            token = chunk["choices"][0]["text"]
            if token:
                yield token

    def _chat_stream_ollama(self, messages: List[Dict], options: dict) -> Iterator[str]:
        ollama = self._get_ollama()
        stream = ollama.chat(
            model=self.cfg["llm_model"],
            messages=messages,
            stream=True,
            options=options,
        )
        for chunk in stream:
            token = chunk["message"]["content"]
            if token:
                yield token

    def _messages_to_prompt(self, messages: List[Dict]) -> str:
        """Flatten chat messages into a ChatML-style prompt for llama.cpp."""
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                parts.append(f"<|im_start|>system\n{content}<|im_end|>")
            elif role == "user":
                parts.append(f"<|im_start|>user\n{content}<|im_end|>")
            elif role == "assistant":
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)