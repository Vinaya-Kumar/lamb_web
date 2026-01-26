'''import os
from django.shortcuts import render
from django.http import JsonResponse
from django.conf import settings
import ray

from interface.ray_tasks.ray_init import init_ray
#from interface.ray_tasks.next_token import next_token_predict
#from interface.ray_tasks.embeddings import generate_embeddings
#from training.ml.dispatcher import dispatch_tasks

def index(request):
    if request.method == "POST":
        model = request.POST.get("model")
        tasks = request.POST.getlist("task")
        uploaded_file = request.FILES.get("input_file")

        input_data = uploaded_file.read()

        # 🔑 Init Ray once
        init_ray()

        results = {}

        if "next_token" in tasks:
            from interface.ray_tasks.next_token import next_token_predict
            ref = next_token_predict.remote(model, input_data)
            results["next_token"] = ray.get(ref)

        if "embeddings" in tasks:
            from interface.ray_tasks.embeddings import generate_embeddings
            ref = generate_embeddings.remote(model, input_data)
            results["embeddings"] = ray.get(ref)

        return JsonResponse(results)

    return render(request, "interface/index.html")
    '''
'''import os

from django.shortcuts import render
from django.http import JsonResponse
import ray

from interface.ray_tasks.ray_init import init_ray

# Friendly key -> HF model id mapping
MODEL_REGISTRY = {
    "gpt2": "gpt2",
    "distilgpt2": "distilgpt2",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}

DEFAULT_MODEL_KEY = "gpt2"


def _read_uploaded_as_text(uploaded_file) -> str:
    """
    Read uploaded file and convert to text for NLP models.
    Tries UTF-8 first; falls back with replacement characters.
    """
    if not uploaded_file:
        return ""

    raw = uploaded_file.read()
    if isinstance(raw, bytes):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="replace")

    # If Django returns str (rare), keep it
    return str(raw)


def index(request):
    if request.method == "POST":
        model_key = request.POST.get("model", DEFAULT_MODEL_KEY)
        tasks = request.POST.getlist("task")
        uploaded_file = request.FILES.get("input_file")

        # Convert uploaded file -> string input for tokenizer
        text_input = _read_uploaded_as_text(uploaded_file)

        # Validate model key; fallback if unknown
        if model_key not in MODEL_REGISTRY:
            model_key = DEFAULT_MODEL_KEY

        hf_model_id = MODEL_REGISTRY[model_key]

        # Init Ray once
        init_ray()

        results = {"model": model_key, "hf_model_id": hf_model_id}

        if "next_token" in tasks:
            from interface.ray_tasks.next_token import next_token_predict
            ref = next_token_predict.remote(hf_model_id, text_input)
            results["next_token"] = ray.get(ref)

        if "embeddings" in tasks:
            from interface.ray_tasks.embeddings import generate_embeddings
            ref = generate_embeddings.remote(hf_model_id, text_input)
            results["embeddings"] = ray.get(ref)

        return JsonResponse(results)

    return render(request, "interface/index.html")
'''
from django.shortcuts import render
import ray
from interface.ray_tasks.ray_init import init_ray

def index(request):
    context = {}

    if request.method == "POST":
        model = request.POST.get("model")
        tasks = request.POST.getlist("task")
        uploaded_file = request.FILES.get("input_file")

        # Convert to string (IMPORTANT)
        raw = uploaded_file.read() if uploaded_file else b""
        try:
            text_input = raw.decode("utf-8")
        except Exception:
            text_input = raw.decode("utf-8", errors="replace")

        init_ray()

        results = {}

        if "next_token" in tasks:
            from interface.ray_tasks.next_token import next_token_predict
            ref = next_token_predict.remote(model, text_input)
            results["next_token"] = ray.get(ref)

        if "embeddings" in tasks:
            from interface.ray_tasks.embeddings import generate_embeddings
            ref = generate_embeddings.remote(model, text_input)
            results["embeddings"] = ray.get(ref)

        context["results"] = results

    return render(request, "interface/index.html", context)
