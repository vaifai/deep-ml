import numpy as np

def simple_self_attention(X: list[list[float]]) -> list[list[float]]:
    """
    Compute context vectors using simple self-attention (no trainable weights).

    Args:
        X: Input embeddings of shape (T, d) as a list of lists.

    Returns:
        Context vectors of shape (T, d) as a list of lists.
    """
    X_arr = np.array(X, dtype=float)
    if X_arr.size == 0:
        return []
    
    scores = X_arr @ X_arr.T

    shifted = scores - np.max(scores,axis=1,keepdims=True)
    exp_scores = np.exp(shifted)
    att_weights = exp_scores/np.sum(exp_scores, axis=1,keepdims=True)

    context = att_weights @ X_arr
    return context.tolist()

