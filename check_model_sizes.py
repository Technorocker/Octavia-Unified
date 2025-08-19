#!/usr/bin/env python3
"""Check available model sizes to find best fit for Tesla P40"""
from ollama import Client


def check_model_sizes():
    """Check sizes of all available models"""
    print("=== Available Models and Sizes ===")
    print("Tesla P40 VRAM: 22.5GB available")
    print()

    # Check Tesla P40 models
    tesla_client = Client(host="http://localhost:4000")
    models = tesla_client.list()

    suitable_models = []

    for model in models.get("models", []):
        try:
            if hasattr(model, "size"):
                size_bytes = model.size
                size_gb = size_bytes / (1024**3)

                if hasattr(model, "model"):
                    model_name = model.model
                else:
                    model_name = str(model)

                status = "  FITS" if size_gb < 22.0 else "❌ TOO BIG"
                print(f"{model_name:40} {size_gb:6.1f}GB  {status}")

                if size_gb < 22.0:
                    suitable_models.append((model_name, size_gb))

        except Exception as e:
            print(f"Error checking {model}: {e}")

    print(f"\n=== Best Options for Tesla P40 (< 22GB) ===")
    suitable_models.sort(key=lambda x: x[1], reverse=True)  # Largest first

    for model_name, size_gb in suitable_models:
        if "dolphin" in model_name.lower() or "uncensored" in model_name.lower():
            category = "  UNCENSORED"
        elif any(term in model_name.lower() for term in ["code", "coder"]):
            category = "💻 CODE"
        elif any(term in model_name.lower() for term in ["embed", "minilm"]):
            category = "🔍 EMBEDDING"
        elif any(
            term in model_name.lower() for term in ["llama", "mistral", "mixtral"]
        ):
            category = "🧠 REASONING"
        else:
            category = "📝 GENERAL"

        print(f"{category} {model_name:35} {size_gb:6.1f}GB")


if __name__ == "__main__":
    check_model_sizes()
