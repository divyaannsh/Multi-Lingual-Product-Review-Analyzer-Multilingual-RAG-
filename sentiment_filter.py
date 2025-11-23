"""
Sentiment Filtering Module
Pre-LLM sentiment classifier to filter retrieved chunks based on sentiment
"""

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
import pandas as pd
from typing import List, Dict
import pickle
import os


class SentimentClassifier:
    """
    Simple sentiment classifier using TF-IDF + Logistic Regression
    Works with multilingual text (though trained on translations)
    """
    
    def __init__(self):
        """Initialize the sentiment classifier"""
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('classifier', LogisticRegression(max_iter=1000, random_state=42))
        ])
        self.is_trained = False
    
    def train(self, texts: List[str], labels: List[str]):
        """
        Train the sentiment classifier
        
        Args:
            texts: List of texts (preferably in English/translations)
            labels: List of sentiment labels ("positive", "negative", "neutral")
        """
        print(f"Training sentiment classifier on {len(texts)} samples...")
        self.model.fit(texts, labels)
        self.is_trained = True
        print("Sentiment classifier trained successfully!")
    
    def predict(self, texts: List[str]) -> List[str]:
        """
        Predict sentiment for texts
        
        Args:
            texts: List of texts to classify
            
        Returns:
            List of predicted sentiment labels
        """
        if not self.is_trained:
            raise ValueError("Classifier not trained. Call train() first.")
        
        return self.model.predict(texts).tolist()
    
    def predict_proba(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Predict sentiment probabilities
        
        Args:
            texts: List of texts to classify
            
        Returns:
            List of dictionaries with sentiment probabilities
        """
        if not self.is_trained:
            raise ValueError("Classifier not trained. Call train() first.")
        
        proba = self.model.predict_proba(texts)
        classes = self.model.classes_
        
        results = []
        for probs in proba:
            result = {cls: float(prob) for cls, prob in zip(classes, probs)}
            results.append(result)
        
        return results
    
    def save(self, filepath: str):
        """Save the trained model to disk"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Saved sentiment classifier to {filepath}")
    
    def load(self, filepath: str):
        """Load a trained model from disk"""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                self.model = pickle.load(f)
            self.is_trained = True
            print(f"Loaded sentiment classifier from {filepath}")
        else:
            print(f"Model file {filepath} not found. Model needs to be trained.")


def train_sentiment_classifier(reviews_df: pd.DataFrame) -> SentimentClassifier:
    """
    Train sentiment classifier on review data
    
    Args:
        reviews_df: DataFrame with reviews (must have 'translation' and 'sentiment' columns)
        
    Returns:
        Trained SentimentClassifier
    """
    # Use translations for training (more consistent features)
    texts = reviews_df['translation'].fillna('').tolist()
    labels = reviews_df['sentiment'].tolist()
    
    classifier = SentimentClassifier()
    classifier.train(texts, labels)
    
    return classifier


class SentimentFilter:
    """
    Filters retrieved chunks based on sentiment requirements
    """
    
    def __init__(self, classifier: SentimentClassifier):
        """
        Initialize sentiment filter
        
        Args:
            classifier: Trained SentimentClassifier instance
        """
        self.classifier = classifier
    
    def filter_by_sentiment(
        self,
        retrieved_chunks: List[Dict],
        sentiment_filter: str = None,
        min_confidence: float = 0.5
    ) -> List[Dict]:
        """
        Filter retrieved chunks by sentiment
        
        Args:
            retrieved_chunks: List of retrieved review chunks
            sentiment_filter: "positive", "negative", or None (no filter)
            min_confidence: Minimum confidence threshold for sentiment prediction
            
        Returns:
            Filtered list of chunks with sentiment predictions
        """
        if sentiment_filter is None:
            # Still add sentiment predictions but don't filter
            texts = [chunk.get('translation', chunk.get('text', '')) for chunk in retrieved_chunks]
            if not texts or not texts[0]:
                return retrieved_chunks
            
            sentiments = self.classifier.predict(texts)
            probas = self.classifier.predict_proba(texts)
            
            for chunk, sentiment, proba in zip(retrieved_chunks, sentiments, probas):
                chunk['predicted_sentiment'] = sentiment
                chunk['sentiment_confidence'] = proba.get(sentiment, 0.0)
            
            return retrieved_chunks
        
        # Filter by sentiment
        texts = [chunk.get('translation', chunk.get('text', '')) for chunk in retrieved_chunks]
        if not texts or not texts[0]:
            return []
        
        sentiments = self.classifier.predict(texts)
        probas = self.classifier.predict_proba(texts)
        
        filtered_chunks = []
        for chunk, sentiment, proba in zip(retrieved_chunks, sentiments, probas):
            confidence = proba.get(sentiment, 0.0)
            
            # Add predictions to chunk
            chunk['predicted_sentiment'] = sentiment
            chunk['sentiment_confidence'] = confidence
            
            # Apply filter
            if sentiment == sentiment_filter and confidence >= min_confidence:
                filtered_chunks.append(chunk)
        
        return filtered_chunks
    
    def summarize_sentiment(self, chunks: List[Dict]) -> Dict[str, int]:
        """
        Summarize sentiment distribution in chunks
        
        Args:
            chunks: List of chunks with sentiment information
            
        Returns:
            Dictionary with sentiment counts
        """
        sentiment_counts = {"positive": 0, "negative": 0, "neutral": 0}
        
        for chunk in chunks:
            sentiment = chunk.get('predicted_sentiment') or chunk.get('sentiment', 'neutral')
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        
        return sentiment_counts


if __name__ == "__main__":
    # Test sentiment classifier
    from data_generator import generate_mock_reviews
    
    # Generate test reviews
    reviews_df = generate_mock_reviews(num_reviews=30)
    
    # Train classifier
    classifier = train_sentiment_classifier(reviews_df)
    
    # Test predictions
    test_texts = [
        "This restaurant is very good and the food was delicious",
        "The service was terrible and the food was cold",
        "It was okay, nothing special"
    ]
    
    print("\nTesting sentiment predictions:")
    predictions = classifier.predict(test_texts)
    probas = classifier.predict_proba(test_texts)
    
    for text, pred, prob in zip(test_texts, predictions, probas):
        print(f"\nText: {text}")
        print(f"Predicted: {pred}")
        print(f"Confidence: {prob}")

