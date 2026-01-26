'''import ray
# next_token.py
@ray.remote
def next_token_predict(model_name, text_input, max_new_tokens=20):
    """
    Generate next tokens for a given text input.
    model_name: e.g., 'gpt'
    text_input: string
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
    except ImportError:
        return "Transformers not installed."

    # Load model & tokenizer (can cache for efficiency)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    inputs = tokenizer(text_input, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
'''

import ray

@ray.remote
def next_token_predict(model_name, text_input, max_new_tokens=20):
    """
    model_name: Hugging Face model id (e.g., 'gpt2', 'distilgpt2', 'TinyLlama/...').
    text_input: plain string
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
    except ImportError:
        return "Transformers not installed."

    # --- Validate input type ---
    if isinstance(text_input, bytes):
        try:
            text_input = text_input.decode("utf-8")
        except UnicodeDecodeError:
            text_input = text_input.decode("utf-8", errors="replace")
    else:
        text_input = str(text_input)

    # --- Simple cache per Ray worker process ---
    global _MODEL_CACHE
    try:
        _MODEL_CACHE
    except NameError:
        _MODEL_CACHE = {}

    if model_name in _MODEL_CACHE:
        tokenizer, model = _MODEL_CACHE[model_name]
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()

        # GPT-2 often has no pad token set; safe default for generation
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        _MODEL_CACHE[model_name] = (tokenizer, model)

    inputs = tokenizer(text_input, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            pad_token_id=tokenizer.pad_token_id,
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)
