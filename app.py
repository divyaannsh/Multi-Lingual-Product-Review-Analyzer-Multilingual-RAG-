"""
Main Application - Multilingual Product Review Analyzer
Gradio UI for the Multilingual RAG System
"""

import gradio as gr
import pandas as pd
from typing import Tuple, Optional
import os

from data_generator import generate_mock_reviews, save_reviews_to_csv
from embeddings import MultilingualEmbedder
from vector_store import ReviewIndexer
from sentiment_filter import SentimentFilter, train_sentiment_classifier
from rag_system import MultilingualRAGSystem


class MultilingualReviewApp:
    """
    Gradio application for Multilingual Product Review Analyzer
    """
    
    def __init__(self):
        """Initialize the application"""
        self.embedder = None
        self.indexer = None
        self.sentiment_filter = None
        self.rag_system = None
        self.reviews_df = None
        self.initialized = False
    
    def initialize_system(self, num_reviews: int = 100) -> str:
        """
        Initialize the RAG system with mock data
        
        Args:
            num_reviews: Number of reviews to generate
            
        Returns:
            Status message
        """
        try:
            # Step 1: Generate mock reviews
            status_messages = ["🚀 Initializing Multilingual RAG System...\n"]
            
            status_messages.append(f"📝 Generating {num_reviews} mock reviews...")
            self.reviews_df = generate_mock_reviews(num_reviews=num_reviews)
            save_reviews_to_csv(self.reviews_df, "reviews_data.csv")
            status_messages.append(f"✓ Generated {len(self.reviews_df)} reviews in Hindi, Marathi, and Tamil")
            
            # Step 2: Initialize embedder
            status_messages.append("\n🔤 Loading multilingual embedding model (LaBSE)...")
            self.embedder = MultilingualEmbedder()
            status_messages.append("✓ Embedding model loaded")
            
            # Step 3: Train sentiment classifier
            status_messages.append("\n😊 Training sentiment classifier...")
            classifier = train_sentiment_classifier(self.reviews_df)
            self.sentiment_filter = SentimentFilter(classifier)
            status_messages.append("✓ Sentiment classifier trained")
            
            # Step 4: Index reviews
            status_messages.append("\n📚 Indexing reviews...")
            self.indexer = ReviewIndexer(self.embedder)
            self.indexer.index_reviews(self.reviews_df)
            status_messages.append("✓ Reviews indexed and ready for search")
            
            # Step 5: Create RAG system
            status_messages.append("\n🔗 Creating RAG system...")
            self.rag_system = MultilingualRAGSystem(
                self.embedder,
                self.indexer,
                self.sentiment_filter
            )
            status_messages.append("✓ RAG system ready!")
            
            self.initialized = True
            
            # Summary statistics
            status_messages.append("\n" + "="*50)
            status_messages.append("📊 System Statistics:")
            status_messages.append(f"  • Total Reviews: {len(self.reviews_df)}")
            lang_counts = self.reviews_df.groupby('language').size().to_dict()
            for lang, count in lang_counts.items():
                status_messages.append(f"  • {lang.capitalize()}: {count}")
            sent_counts = self.reviews_df.groupby('sentiment').size().to_dict()
            status_messages.append(f"  • Positive: {sent_counts.get('positive', 0)}")
            status_messages.append(f"  • Negative: {sent_counts.get('negative', 0)}")
            status_messages.append(f"  • Neutral: {sent_counts.get('neutral', 0)}")
            status_messages.append("="*50)
            status_messages.append("\n✅ System initialized successfully! You can now ask questions.")
            
            return "\n".join(status_messages)
        
        except Exception as e:
            error_msg = f"❌ Error initializing system: {str(e)}\n\nTraceback:\n{str(e.__traceback__)}"
            return error_msg
    
    def query_reviews(
        self,
        question: str,
        top_k: int,
        sentiment_filter: Optional[str],
        min_similarity: float
    ) -> Tuple[str, pd.DataFrame]:
        """
        Query the RAG system
        
        Args:
            question: User question
            top_k: Number of results
            sentiment_filter: Sentiment filter option
            min_similarity: Minimum similarity threshold
            
        Returns:
            Tuple of (summary text, results dataframe)
        """
        if not self.initialized or self.rag_system is None:
            return "⚠️ Please initialize the system first by clicking 'Initialize System'", None
        
        if not question.strip():
            return "⚠️ Please enter a question", None
        
        try:
            # Convert sentiment filter
            sentiment = None if sentiment_filter == "All" else sentiment_filter.lower()
            
            # Query the system
            result = self.rag_system.query(
                question=question,
                top_k=top_k,
                sentiment_filter=sentiment,
                min_similarity=min_similarity,
                min_confidence=0.5
            )
            
            # Format summary
            summary = result['summary']
            
            # Create results dataframe
            if result['filtered_chunks']:
                results_data = []
                for chunk in result['filtered_chunks']:
                    results_data.append({
                        'Language': chunk.get('language', 'unknown').capitalize(),
                        'Sentiment': (chunk.get('predicted_sentiment') or chunk.get('sentiment', 'unknown')).capitalize(),
                        'Confidence': f"{chunk.get('sentiment_confidence', 0):.2f}",
                        'Rating': chunk.get('rating', 'N/A'),
                        'Similarity': f"{chunk.get('similarity_score', 0):.3f}",
                        'Review (Translation)': chunk.get('translation', chunk.get('text', ''))[:200]
                    })
                
                results_df = pd.DataFrame(results_data)
            else:
                results_df = pd.DataFrame(columns=['Language', 'Sentiment', 'Confidence', 'Rating', 'Similarity', 'Review (Translation)'])
            
            # Add query info to summary
            full_summary = f"**Query:** {question}\n\n"
            full_summary += f"**Results:** {result['total_filtered']} reviews found\n\n"
            full_summary += summary
            
            return full_summary, results_df
        
        except Exception as e:
            error_msg = f"❌ Error processing query: {str(e)}"
            return error_msg, None
    
    def create_interface(self):
        """Create and return the Gradio interface"""
        
        with gr.Blocks(title="Multi-Lingual Product Review Analyzer") as app:
            gr.Markdown(
                """
                # 🌍 Multi-Lingual Product Review Analyzer (Multilingual RAG)
                
                Analyze customer reviews across **Hindi, Marathi, and Tamil** languages using advanced multilingual embeddings and RAG (Retrieval-Augmented Generation).
                
                **Features:**
                - 🔍 Multilingual search (ask questions in any language)
                - 😊 Sentiment analysis and filtering
                - 📊 Cross-lingual review retrieval
                - 🎯 Intelligent summarization
                
                ---
                """
            )
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🚀 System Setup")
                    num_reviews_input = gr.Slider(
                        minimum=50,
                        maximum=500,
                        value=100,
                        step=50,
                        label="Number of Reviews to Generate"
                    )
                    init_btn = gr.Button("Initialize System", variant="primary", size="lg")
                    init_status = gr.Textbox(
                        label="Initialization Status",
                        lines=15,
                        interactive=False,
                        placeholder="Click 'Initialize System' to start..."
                    )
                
                with gr.Column(scale=1):
                    gr.Markdown("### 💬 Query Interface")
                    question_input = gr.Textbox(
                        label="Ask a Question (Any Language)",
                        placeholder="e.g., What do customers say about food quality?",
                        lines=3
                    )
                    
                    with gr.Row():
                        top_k_input = gr.Slider(
                            minimum=3,
                            maximum=20,
                            value=10,
                            step=1,
                            label="Number of Results (Top-K)"
                        )
                        min_sim_input = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.3,
                            step=0.1,
                            label="Min Similarity Threshold"
                        )
                    
                    sentiment_filter_input = gr.Radio(
                        choices=["All", "Positive", "Negative", "Neutral"],
                        value="All",
                        label="Filter by Sentiment"
                    )
                    
                    query_btn = gr.Button("🔍 Query Reviews", variant="primary", size="lg")
            
            gr.Markdown("---")
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📝 Summary")
                    summary_output = gr.Markdown(label="Summary")
                
                with gr.Column(scale=1):
                    gr.Markdown("### 📊 Detailed Results")
                    results_output = gr.Dataframe(
                        label="Retrieved Reviews",
                        wrap=True,
                        interactive=False
                    )
            
            # Event handlers
            init_btn.click(
                fn=self.initialize_system,
                inputs=[num_reviews_input],
                outputs=[init_status]
            )
            
            query_btn.click(
                fn=self.query_reviews,
                inputs=[question_input, top_k_input, sentiment_filter_input, min_sim_input],
                outputs=[summary_output, results_output]
            )
            
            # Allow Enter key to submit query
            question_input.submit(
                fn=self.query_reviews,
                inputs=[question_input, top_k_input, sentiment_filter_input, min_sim_input],
                outputs=[summary_output, results_output]
            )
        
        return app


def main():
    """Main function to launch the application"""
    app_instance = MultilingualReviewApp()
    app = app_instance.create_interface()
    
    print("="*60)
    print("🌍 Multi-Lingual Product Review Analyzer")
    print("="*60)
    print("\nStarting Gradio interface...")
    print("The app will open in your browser shortly.")
    print("\nNote: First-time initialization will:")
    print("  1. Download the LaBSE embedding model (~1.5 GB)")
    print("  2. Generate mock review data")
    print("  3. Train sentiment classifier")
    print("  4. Index all reviews")
    print("\nThis may take a few minutes on first run.")
    print("="*60)
    
    app.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )


if __name__ == "__main__":
    main()

