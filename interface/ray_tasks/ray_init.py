'''import ray

def init_ray():
    if not ray.is_initialized():
        ray.init(
            ignore_reinit_error=True,
            include_dashboard=False
        )'''

'''def init_ray():
    import ray
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
'''
def init_ray():
    try:
        import ray
    except ImportError:
        print("Ray is not installed, skipping initialization.")
        return None

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    return ray

