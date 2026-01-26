# embeddings.py
@ray.remote
def generate_embeddings(model_name, input_data):
    """
    Generate embeddings for text or images
    """
    try:
        from sentence_transformers import SentenceTransformer
        from PIL import Image
    except ImportError:
        return "Required libraries not installed."

    # Text embedding
    if isinstance(input_data, str):
        model = SentenceTransformer(model_name)
        return model.encode([input_data])[0]

    # Image embedding
    elif isinstance(input_data, Image.Image):
        model = SentenceTransformer(model_name)  # for simplicity, or use CLIP
        return model.encode([input_data])[0]

    else:
        return None
