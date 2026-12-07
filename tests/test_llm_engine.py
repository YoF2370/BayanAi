#!/usr/bin/env python3
"""Simple test to verify llm_engine works with both backends.

Ollama is the default/working backend. The llama.cpp GGUF (LFM-3B) requires
manual download from HuggingFace, so this test asserts that a missing/corrupt
GGUF raises a clear error and that the engine gracefully falls back to Ollama.
"""

import os
import sys

# Add the project root to the path
sys.path.insert(0, '/home/yof/Documents/GitHub/BayanAi')


def test_ollama_backend():
    """Test the default Ollama backend (should work out of the box)."""
    print("Testing Ollama backend...")
    try:
        from main import CONFIG
        backend = str(CONFIG.get("llm_backend", "ollama")).lower()
        assert backend == "ollama", f"Expected ollama, got {backend}"
        assert CONFIG["llm_model"] == "qwen2.5:3b", f"Expected qwen2.5:3b, got {CONFIG['llm_model']}"

        # End-to-end: one tiny streamed turn through Ollama
        from llm_engine import LLMEngine
        engine = LLMEngine(CONFIG)
        chunks = list(engine.chat_stream(
            [{"role": "user", "content": "Say exactly: ping"}],
            options={"num_predict": 5},
        ))
        text = "".join(chunks).strip()
        assert text, "Ollama returned no tokens"
        print(f"✓ Ollama backend works (reply: {text[:60]!r})")
        return True
    except Exception as e:
        print(f"✗ Ollama backend test failed: {e}")
        return False


def test_llamacpp_missing_model():
    """Missing GGUF -> clear error, then graceful fallback to Ollama."""
    print("Testing llama.cpp backend with missing GGUF...")
    try:
        from main import CONFIG
        bad_cfg = dict(CONFIG)
        bad_cfg["llm_backend"] = "llamacpp"
        bad_cfg["llamacpp_model_path"] = "./models/does-not-exist.gguf"

        from llm_engine import LLMEngine
        engine = LLMEngine(bad_cfg)

        # Accessing the llama model must fail with a clear, actionable error
        try:
            engine._get_llama()
            print("✗ Expected FileNotFoundError for missing GGUF, got none")
            return False
        except FileNotFoundError as e:
            assert "ollama" in str(e).lower(), f"Error should mention ollama fallback: {e}"
            print(f"✓ Clear error for missing GGUF: {str(e)[:80]}...")

        # chat_stream must fall back to Ollama instead of dying
        chunks = list(engine.chat_stream(
            [{"role": "user", "content": "Say exactly: pong"}],
            options={"num_predict": 5},
        ))
        text = "".join(chunks).strip()
        assert text, "Fallback to Ollama returned no tokens"
        assert engine.backend == "ollama", "Engine should have switched backend to ollama"
        print(f"✓ Graceful Ollama fallback works (reply: {text[:60]!r})")
        return True
    except Exception as e:
        print(f"✗ llama.cpp missing-model test failed: {e}")
        return False


def test_llamacpp_corrupt_model():
    """Corrupt (non-GGUF, tiny) file -> clear validation error."""
    print("Testing llama.cpp backend with corrupt GGUF...")
    try:
        import tempfile
        from llm_engine import LLMEngine

        fd, bad_path = tempfile.mkstemp(suffix=".gguf")
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(b"Invalid username or password.")  # mimic the old bad download
        try:
            bad_cfg = {"llm_backend": "llamacpp", "llamacpp_model_path": bad_path,
                       "llamacpp_n_ctx": 2048, "llamacpp_n_threads": 2,
                       "llamacpp_n_gpu_layers": 0}
            engine = LLMEngine(bad_cfg)
            try:
                engine._get_llama()
                print("✗ Expected ValueError for corrupt GGUF, got none")
                return False
            except ValueError as e:
                assert "GGUF" in str(e) or "corrupt" in str(e).lower(), f"Unclear error: {e}"
                print(f"✓ Clear error for corrupt GGUF: {str(e)[:90]}...")
            return True
        finally:
            os.unlink(bad_path)
    except Exception as e:
        print(f"✗ llama.cpp corrupt-model test failed: {e}")
        return False


def main():
    print("=== LLM Engine Integration Test ===")
    results = [
        test_ollama_backend(),
        test_llamacpp_missing_model(),
        test_llamacpp_corrupt_model(),
    ]
    print()
    if all(results):
        print("✅ All tests passed! LLM engine integration is ready.")
        return 0
    else:
        print("❌ Some tests failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
