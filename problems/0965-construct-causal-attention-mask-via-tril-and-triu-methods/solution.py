import numpy as np

def causal_mask_attention(attn_weights: np.ndarray, method: str = 'tril') -> list:
    """Apply causal masking two ways and return the resulting attention matrix as a nested list."""
    attn_weights = np.array(attn_weights, dtype=np.float64)
    masked_attn_weights = np.tril(attn_weights,k=0) if method == "tril" else attn_weights - np.triu(attn_weights, k=1)
    masked_attn_weights = masked_attn_weights/np.sum(masked_attn_weights,axis=1,keepdims=True)
    return masked_attn_weights.tolist()
