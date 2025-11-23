"""
Multilingual Embeddings Module
Uses LaBSE (Language-agnostic BERT Sentence Embedding) for multilingual embeddings
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
import torch


class MultilingualEmbedder:
    """
    Handles multilingual embeddings using LaBSE model
    LaBSE supports 109 languages including Hindi, Marathi, Tamil, and English
    """
    
    def __init__(self, model_name: str = "sentence-transformers/LaBSE"):
        """
        Initialize the multilingual embedder
        
        Args:
            model_name: Name of the sentence transformer model
        """
        print(f"Loading multilingual embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        print("Model loaded successfully!")
    
    def encode(
        self, 
        texts: Union[str, List[str]], 
        batch_size: int = 32,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Encode texts into embeddings
        
        Args:
            texts: Single text or list of texts to encode
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # Normalize for better cosine similarity
        )
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by the model"""
        # LaBSE produces 768-dimensional embeddings
        test_embedding = self.encode("test")
        return test_embedding.shape[1]
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query text
        
        Args:
            query: Query text in any language
            
        Returns:
            Single embedding vector
        """
        embedding = self.encode(query)
        return embedding[0] if len(embedding.shape) == 2 else embedding


if __name__ == "__main__":
    # Test the embedder
    embedder = MultilingualEmbedder()
    
    # Test with different languages
    test_texts = [
        "This restaurant is very good",  # English
        "यह रेस्टोरेंट बहुत अच्छा है",  # Hindi
        "हे रेस्टॉरंट खूप छान आहे",  # Marathi
        "இந்த உணவகம் மிகவும் நல்லது"  # Tamil
    ]
    
    print("\nTesting multilingual embeddings...")
    embeddings = embedder.encode(test_texts)
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Embedding dimension: {embedder.get_embedding_dimension()}")
    
    # Test similarity between same meaning in different languages
    print("\nTesting cross-lingual similarity...")
    sim_matrix = np.dot(embeddings, embeddings.T)
    print(f"Similarity matrix:\n{sim_matrix}")

