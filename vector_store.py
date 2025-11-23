"""
Vector Store Module
Uses FAISS for efficient similarity search over multilingual embeddings
"""

import faiss
import numpy as np
import pandas as pd
import pickle
from typing import List, Tuple, Dict
import os
from embeddings import MultilingualEmbedder


class VectorStore:
    """
    FAISS-based vector store for multilingual review embeddings
    """
    
    def __init__(self, embedding_dim: int = 768, index_type: str = "cosine"):
        """
        Initialize the vector store
        
        Args:
            embedding_dim: Dimension of embeddings (768 for LaBSE)
            index_type: Type of FAISS index ("cosine" or "l2")
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        
        # Create FAISS index
        if index_type == "cosine":
            # For cosine similarity, we use InnerProduct with normalized vectors
            self.index = faiss.IndexFlatIP(embedding_dim)
        else:
            self.index = faiss.IndexFlatL2(embedding_dim)
        
        self.metadata = []  # Store review metadata
        self.is_trained = True  # Flat index doesn't need training
    
    def add_embeddings(
        self, 
        embeddings: np.ndarray, 
        metadata: List[Dict]
    ):
        """
        Add embeddings to the index
        
        Args:
            embeddings: Numpy array of embeddings (n_samples, embedding_dim)
            metadata: List of dictionaries containing metadata for each embedding
        """
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {embeddings.shape[1]}"
            )
        
        # Normalize for cosine similarity if needed
        if self.index_type == "cosine":
            faiss.normalize_L2(embeddings)
        
        self.index.add(embeddings.astype('float32'))
        self.metadata.extend(metadata)
        print(f"Added {len(metadata)} embeddings to vector store. Total: {self.index.ntotal}")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Search for similar embeddings
        
        Args:
            query_embedding: Query embedding vector (1, embedding_dim)
            k: Number of results to return
            
        Returns:
            Tuple of (distances, indices, metadata)
        """
        if self.index.ntotal == 0:
            return np.array([]), np.array([]), []
        
        # Normalize query for cosine similarity
        if self.index_type == "cosine":
            query_embedding = query_embedding.reshape(1, -1).astype('float32')
            faiss.normalize_L2(query_embedding)
        else:
            query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
        
        # Get metadata for retrieved results
        retrieved_metadata = [self.metadata[idx] for idx in indices[0] if idx < len(self.metadata)]
        
        return distances[0], indices[0], retrieved_metadata
    
    def save(self, index_path: str, metadata_path: str):
        """Save the index and metadata to disk"""
        faiss.write_index(self.index, index_path)
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        print(f"Saved index to {index_path} and metadata to {metadata_path}")
    
    def load(self, index_path: str, metadata_path: str):
        """Load the index and metadata from disk"""
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"Loaded index from {index_path} with {self.index.ntotal} vectors")
        else:
            print(f"Index file {index_path} not found. Starting with empty index.")


class ReviewIndexer:
    """
    Indexes reviews using multilingual embeddings
    """
    
    def __init__(self, embedder: MultilingualEmbedder):
        """
        Initialize the review indexer
        
        Args:
            embedder: MultilingualEmbedder instance
        """
        self.embedder = embedder
        self.vector_store = VectorStore(
            embedding_dim=embedder.get_embedding_dimension(),
            index_type="cosine"
        )
    
    def index_reviews(
        self, 
        reviews_df: pd.DataFrame,
        use_translation: bool = True
    ):
        """
        Index reviews with multilingual embeddings
        
        Args:
            reviews_df: DataFrame with reviews (must have 'text' and 'translation' columns)
            use_translation: Whether to use English translations for dual-language index
        """
        print(f"\nIndexing {len(reviews_df)} reviews...")
        
        # Prepare texts for indexing (use both original and translation)
        texts_to_index = []
        metadata_list = []
        
        for idx, row in reviews_df.iterrows():
            # Index original text
            texts_to_index.append(row['text'])
            metadata_list.append({
                'review_id': row.get('review_id', idx),
                'text': row['text'],
                'language': row.get('language', 'unknown'),
                'sentiment': row.get('sentiment', 'neutral'),
                'rating': row.get('rating', 3),
                'translation': row.get('translation', ''),
                'product': row.get('product', 'Unknown'),
                'index_type': 'original'
            })
            
            # Also index translation for better cross-lingual retrieval
            if use_translation and 'translation' in row and pd.notna(row['translation']):
                texts_to_index.append(row['translation'])
                metadata_list.append({
                    'review_id': row.get('review_id', idx),
                    'text': row['text'],
                    'language': row.get('language', 'unknown'),
                    'sentiment': row.get('sentiment', 'neutral'),
                    'rating': row.get('rating', 3),
                    'translation': row.get('translation', ''),
                    'product': row.get('product', 'Unknown'),
                    'index_type': 'translation'
                })
        
        # Generate embeddings
        print("Generating embeddings...")
        embeddings = self.embedder.encode(texts_to_index, show_progress=True)
        
        # Add to vector store
        print("Adding to vector store...")
        self.vector_store.add_embeddings(embeddings, metadata_list)
        
        print(f"Indexed {len(texts_to_index)} text chunks from {len(reviews_df)} reviews")
    
    def retrieve(
        self, 
        query: str, 
        k: int = 10
    ) -> List[Dict]:
        """
        Retrieve similar reviews for a query
        
        Args:
            query: Query text in any language
            k: Number of results to retrieve
            
        Returns:
            List of retrieved review metadata
        """
        # Encode query
        query_embedding = self.embedder.encode_query(query)
        
        # Search
        distances, indices, metadata = self.vector_store.search(query_embedding, k=k)
        
        # Add similarity scores
        for i, meta in enumerate(metadata):
            meta['similarity_score'] = float(distances[i])
        
        return metadata


if __name__ == "__main__":
    # Test the vector store
    from embeddings import MultilingualEmbedder
    from data_generator import generate_mock_reviews
    
    # Generate test reviews
    reviews_df = generate_mock_reviews(num_reviews=20)
    
    # Initialize components
    embedder = MultilingualEmbedder()
    indexer = ReviewIndexer(embedder)
    
    # Index reviews
    indexer.index_reviews(reviews_df)
    
    # Test retrieval
    print("\nTesting retrieval...")
    results = indexer.retrieve("What do customers say about food quality?", k=5)
    
    for i, result in enumerate(results, 1):
        print(f"\nResult {i} (similarity: {result['similarity_score']:.3f}):")
        print(f"Language: {result['language']}")
        print(f"Sentiment: {result['sentiment']}")
        print(f"Text: {result['text'][:100]}...")
        print(f"Translation: {result['translation'][:100]}...")

