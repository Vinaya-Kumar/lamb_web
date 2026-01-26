# interface/ray_tasks/model_registry.py

MODEL_REGISTRY = {
    # Lightweight GPT
    "gpt2": {
        "hf_id": "gpt2",
        "type": "causal_lm",
    },

    # Lightweight Llama-family (open + commonly accessible)
    "tinyllama": {
        "hf_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "type": "causal_lm",
    },

    # Optional: even smaller for CPU demos
    "distilgpt2": {
        "hf_id": "distilgpt2",
        "type": "causal_lm",
    },
}

DEFAULT_MODEL_KEY = "gpt2"
