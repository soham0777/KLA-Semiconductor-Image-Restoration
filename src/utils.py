import os
import random
import numpy as np

def set_seed(seed=42):
    """
    Sets deterministic seed across random, numpy, and environment variables.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def load_checkpoint_state(model, checkpoint_path):
    """
    Safely loads checkpoint weights into model instance.
    """
    if os.path.exists(checkpoint_path):
        weights = np.load(checkpoint_path)
        model.load_state_dict({k: weights[k] for k in weights.files})
        return True
    return False
