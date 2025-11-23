"""
Demo script to test the Multilingual RAG System without UI
Run this to verify everything works before launching the Gradio app
"""

from data_generator import generate_mock_reviews
from embeddings import MultilingualEmbedder
from vector_store import ReviewIndexer
from sentiment_filter import train_sentiment_classifier, SentimentFilter
from rag_system import MultilingualRAGSystem


def main():
    print("="*60)
    print("🌍 Multi-Lingual Product Review Analyzer - Demo")
    print("="*60)
    
    # Step 1: Generate mock reviews
    print("\n[1/5] Generating mock reviews...")
    reviews_df = generate_mock_reviews(num_reviews=50)
    print(f"✓ Generated {len(reviews_df)} reviews")
    print(f"  Languages: {reviews_df['language'].unique()}")
    print(f"  Sentiments: {reviews_df['sentiment'].value_counts().to_dict()}")
    
    # Step 2: Initialize embedder
    print("\n[2/5] Loading multilingual embedding model...")
    embedder = MultilingualEmbedder()
    print(f"✓ Model loaded (embedding dim: {embedder.get_embedding_dimension()})")
    
    # Step 3: Train sentiment classifier
    print("\n[3/5] Training sentiment classifier...")
    classifier = train_sentiment_classifier(reviews_df)
    sentiment_filter = SentimentFilter(classifier)
    print("✓ Classifier trained")
    
    # Step 4: Index reviews
    print("\n[4/5] Indexing reviews...")
    indexer = ReviewIndexer(embedder)
    indexer.index_reviews(reviews_df)
    print("✓ Reviews indexed")
    
    # Step 5: Create and test RAG system
    print("\n[5/5] Creating RAG system...")
    rag_system = MultilingualRAGSystem(embedder, indexer, sentiment_filter)
    print("✓ RAG system ready!")
    
    # Test queries
    print("\n" + "="*60)
    print("📝 Testing Queries")
    print("="*60)
    
    test_queries = [
        ("What do customers say about food quality?", None),
        ("Tell me about negative experiences", "negative"),
        ("What are the positive reviews?", "positive"),
    ]
    
    for i, (query, sentiment_filter) in enumerate(test_queries, 1):
        print(f"\n{'─'*60}")
        print(f"Query {i}: {query}")
        if sentiment_filter:
            print(f"Sentiment Filter: {sentiment_filter}")
        
        result = rag_system.query(
            question=query,
            top_k=5,
            sentiment_filter=sentiment_filter,
            min_similarity=0.3
        )
        
        print(f"\nResults: {result['total_filtered']} reviews found")
        print(f"Sentiment Distribution: {result['sentiment_summary']}")
        print(f"\nSummary:\n{result['summary']}")
        
        if result['filtered_chunks']:
            print(f"\nTop 2 Results:")
            for j, chunk in enumerate(result['filtered_chunks'][:2], 1):
                print(f"\n  {j}. [{chunk.get('language', 'unknown').upper()}] "
                      f"[{chunk.get('predicted_sentiment', 'unknown').upper()}] "
                      f"Rating: {chunk.get('rating', 'N/A')}")
                print(f"     {chunk.get('translation', chunk.get('text', ''))[:150]}...")
    
    print("\n" + "="*60)
    print("✅ Demo completed successfully!")
    print("="*60)
    print("\nYou can now run 'python app.py' to launch the Gradio UI.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

