"""A tiny corpus designed to fool a plain vector search.

Many short chunks repeat the query's words ("decoys"). Only ONE chunk really
explains how attention computes token relationships ("the answer").
"""
DOCS = [
    "The attention mechanism is the core innovation in transformer architectures.",
    "Attention helps transformer models handle long-range dependencies in text sequences.",
    "Self-attention is a key building block of modern language models like BERT and GPT.",
    "Multi-head attention runs several attention computations in parallel and concatenates the outputs.",
    "The attention mechanism computes relationships between every pair of tokens to capture the context of the input.",
    "Token relationships are learned through attention layers during model training.",
    (  # <- the real answer (index 6)
        "Self-attention works by projecting each input embedding into three learned vectors: "
        "a Query (Q), a Key (K) and a Value (V). For every pair of positions, the model takes the "
        "dot product of one position's Query with another position's Key, divides by the square root "
        "of the embedding dimension to stabilise gradients, and applies softmax to get attention "
        "weights. The output for each position is a weighted sum of all Value vectors."
    ),
    "Positional encodings are added so that transformers know the order of tokens in the input.",
    "Layer normalization is applied to stabilize training dynamics in deep transformer networks.",
    "Tokenization breaks input text into subword units before any embedding lookup happens.",
]
ANSWER_INDEX = 6
QUERY = "How does the attention mechanism actually compute the relationship between tokens?"
