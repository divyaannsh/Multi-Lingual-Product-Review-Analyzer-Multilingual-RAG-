"""
RAG System for Multilingual Product Review Analysis
Combines retrieval, sentiment filtering, and summarization
"""

from typing import List, Dict, Optional
from vector_store import ReviewIndexer
from sentiment_filter import SentimentFilter, SentimentClassifier
from embeddings import MultilingualEmbedder
import pandas as pd


class MultilingualRAGSystem:
    """
    Complete RAG system for multilingual product review analysis
    """
    
    def __init__(
        self,
        embedder: MultilingualEmbedder,
        indexer: ReviewIndexer,
        sentiment_filter: SentimentFilter
    ):
        """
        Initialize the RAG system
        
        Args:
            embedder: MultilingualEmbedder instance
            indexer: ReviewIndexer instance with indexed reviews
            sentiment_filter: SentimentFilter instance
        """
        self.embedder = embedder
        self.indexer = indexer
        self.sentiment_filter = sentiment_filter
    
    def query(
        self,
        question: str,
        top_k: int = 10,
        sentiment_filter: Optional[str] = None,
        min_similarity: float = 0.3,
        min_confidence: float = 0.5
    ) -> Dict:
        """
        Query the RAG system
        
        Args:
            question: User question in any language
            top_k: Number of chunks to retrieve
            sentiment_filter: Filter by sentiment ("positive", "negative", or None)
            min_similarity: Minimum similarity score threshold
            min_confidence: Minimum confidence for sentiment filtering
            
        Returns:
            Dictionary with query results including retrieved chunks and summary
        """
        # Step 1: Retrieve relevant chunks
        retrieved_chunks = self.indexer.retrieve(question, k=top_k * 2)  # Retrieve more for filtering
        
        if not retrieved_chunks:
            return {
                "question": question,
                "retrieved_chunks": [],
                "filtered_chunks": [],
                "sentiment_summary": {},
                "summary": "No relevant reviews found.",
                "total_retrieved": 0,
                "total_filtered": 0
            }
        
        # Step 2: Filter by similarity threshold
        filtered_by_similarity = [
            chunk for chunk in retrieved_chunks
            if chunk.get('similarity_score', 0) >= min_similarity
        ][:top_k]
        
        # Step 3: Apply sentiment filtering
        if sentiment_filter:
            filtered_chunks = self.sentiment_filter.filter_by_sentiment(
                filtered_by_similarity,
                sentiment_filter=sentiment_filter,
                min_confidence=min_confidence
            )
        else:
            # Still classify sentiment but don't filter
            filtered_chunks = self.sentiment_filter.filter_by_sentiment(
                filtered_by_similarity,
                sentiment_filter=None,
                min_confidence=min_confidence
            )
        
        # Step 4: Generate sentiment summary
        sentiment_summary = self.sentiment_filter.summarize_sentiment(filtered_chunks)
        
        # Step 5: Generate text summary
        summary = self._generate_summary(question, filtered_chunks, sentiment_summary)
        
        return {
            "question": question,
            "retrieved_chunks": filtered_by_similarity,
            "filtered_chunks": filtered_chunks,
            "sentiment_summary": sentiment_summary,
            "summary": summary,
            "total_retrieved": len(filtered_by_similarity),
            "total_filtered": len(filtered_chunks)
        }
    
    def _generate_summary(
        self,
        question: str,
        chunks: List[Dict],
        sentiment_summary: Dict[str, int]
    ) -> str:
        """
        Generate a text summary from retrieved chunks
        
        Args:
            question: Original question
            chunks: Filtered chunks
            sentiment_summary: Sentiment distribution
            
        Returns:
            Text summary
        """
        if not chunks:
            return "No relevant reviews found that match your query."
        
        # Extract key information
        languages = {}
        ratings = []
        sentiments = {}
        
        for chunk in chunks:
            lang = chunk.get('language', 'unknown')
            languages[lang] = languages.get(lang, 0) + 1
            
            rating = chunk.get('rating')
            if rating:
                ratings.append(rating)
            
            sent = chunk.get('predicted_sentiment') or chunk.get('sentiment', 'neutral')
            sentiments[sent] = sentiments.get(sent, 0) + 1
        
        # Build summary
        summary_parts = []
        
        # Overall sentiment
        total = sum(sentiment_summary.values())
        if total > 0:
            pos_pct = (sentiment_summary.get('positive', 0) / total) * 100
            neg_pct = (sentiment_summary.get('negative', 0) / total) * 100
            neu_pct = (sentiment_summary.get('neutral', 0) / total) * 100
            
            summary_parts.append(
                f"Based on {total} relevant reviews:\n"
                f"- {pos_pct:.1f}% positive, {neg_pct:.1f}% negative, {neu_pct:.1f}% neutral"
            )
        
        # Average rating
        if ratings:
            avg_rating = sum(ratings) / len(ratings)
            summary_parts.append(f"Average rating: {avg_rating:.1f}/5.0")
        
        # Language distribution
        if languages:
            lang_str = ", ".join([f"{lang} ({count})" for lang, count in languages.items()])
            summary_parts.append(f"Reviews in: {lang_str}")
        
        # Key insights from top chunks
        summary_parts.append("\nKey Insights:")
        for i, chunk in enumerate(chunks[:3], 1):
            translation = chunk.get('translation', chunk.get('text', ''))[:150]
            sentiment = chunk.get('predicted_sentiment', chunk.get('sentiment', 'unknown'))
            rating = chunk.get('rating', 'N/A')
            summary_parts.append(
                f"{i}. [{sentiment.upper()}, Rating: {rating}] "
                f"{translation}{'...' if len(translation) >= 150 else ''}"
            )
        
        return "\n".join(summary_parts)
    
    def batch_query(
        self,
        questions: List[str],
        top_k: int = 10,
        sentiment_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        Process multiple queries
        
        Args:
            questions: List of questions
            top_k: Number of chunks per query
            sentiment_filter: Optional sentiment filter
            
        Returns:
            List of query results
        """
        results = []
        for question in questions:
            result = self.query(question, top_k=top_k, sentiment_filter=sentiment_filter)
            results.append(result)
        return results


if __name__ == "__main__":
    # Test the RAG system
    from data_generator import generate_mock_reviews
    from sentiment_filter import train_sentiment_classifier
    
    # Generate and prepare data
    print("Generating mock reviews...")
    reviews_df = generate_mock_reviews(num_reviews=50)
    
    # Initialize components
    print("\nInitializing components...")
    embedder = MultilingualEmbedder()
    
    # Train sentiment classifier
    print("\nTraining sentiment classifier...")
    classifier = train_sentiment_classifier(reviews_df)
    sentiment_filter = SentimentFilter(classifier)
    
    # Index reviews
    print("\nIndexing reviews...")
    indexer = ReviewIndexer(embedder)
    indexer.index_reviews(reviews_df)
    
    # Create RAG system
    rag_system = MultilingualRAGSystem(embedder, indexer, sentiment_filter)
    
    # Test queries
    test_questions = [
        "What do customers say about food quality?",
        "Tell me about negative experiences",
        "How is the service?"
    ]
    
    print("\n" + "="*50)
    print("Testing RAG System")
    print("="*50)
    
    for question in test_questions:
        print(f"\nQuestion: {question}")
        result = rag_system.query(question, top_k=5)
        print(f"\nSummary:\n{result['summary']}")
        print(f"\nRetrieved: {result['total_retrieved']}, Filtered: {result['total_filtered']}")

