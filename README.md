# 🌍 Multi-Lingual Product Review Analyzer (Multilingual RAG)

A sophisticated RAG (Retrieval-Augmented Generation) system designed to analyze customer reviews across multiple Indian regional languages (Hindi, Marathi, Tamil) using advanced multilingual embeddings.

## 🎯 Use Case

This system addresses the need for global companies (like Zomato dealing with regional languages) to understand customer feedback across different languages. Users can ask questions in **any language** (especially English) and retrieve relevant sentiment from product reviews written in **multiple Indian regional languages**.

## ✨ Features

- **🔍 Multilingual Search**: Query in any language, retrieve reviews in Hindi, Marathi, Tamil, or English
- **😊 Sentiment Analysis**: Pre-LLM sentiment filtering using trained classifier
- **📊 Cross-Lingual Retrieval**: Uses LaBSE embeddings for semantic similarity across languages
- **🎯 Intelligent Summarization**: Automatic sentiment distribution and key insights
- **💻 Beautiful UI**: Interactive Gradio interface with real-time results

## 🛠️ Tech Stack

- **Python 3.8+**
- **Gradio**: Modern web UI framework
- **Sentence Transformers**: Multilingual embeddings (LaBSE model)
- **FAISS**: Efficient similarity search
- **scikit-learn**: Sentiment classification
- **pandas**: Data manipulation

## 📋 Installation

1. **Clone or navigate to the project directory:**
```bash
cd /Users/divyanshsrivastava/Documents/ragprojects
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Running the Application

Simply run:
```bash
python app.py
```

The Gradio interface will open in your browser at `http://localhost:7860`.

### First-Time Setup

On first run, the system will:
1. **Download LaBSE model** (~1.5 GB) - This may take a few minutes
2. **Generate mock review data** (100 reviews by default in Hindi, Marathi, Tamil)
3. **Train sentiment classifier** on the review data
4. **Index all reviews** using multilingual embeddings

### Using the Interface

1. **Initialize System**: Click "Initialize System" to set up the RAG system
2. **Ask Questions**: Enter questions in any language (e.g., "What do customers say about food quality?")
3. **Filter Results**: Optionally filter by sentiment (Positive/Negative/Neutral)
4. **View Results**: See summarized insights and detailed review results

## 📁 Project Structure

```
ragprojects/
├── app.py                  # Main Gradio application
├── data_generator.py       # Mock review data generator
├── embeddings.py           # Multilingual embedding module (LaBSE)
├── vector_store.py         # FAISS vector store and indexing
├── sentiment_filter.py     # Sentiment classification and filtering
├── rag_system.py           # Complete RAG system orchestration
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── reviews_data.csv       # Generated review data (created on run)
```

## 🔬 How It Works

### 1. **Multilingual Embeddings**
- Uses **LaBSE** (Language-agnostic BERT Sentence Embedding) model
- Supports 109 languages including Hindi, Marathi, Tamil, English
- Creates semantic embeddings that work across languages

### 2. **Dual-Language Indexing**
- Each review is indexed in both its original language and English translation
- Enables cross-lingual retrieval (query in English → retrieve Hindi/Marathi/Tamil reviews)

### 3. **RAG Pipeline**
```
Query → Embedding → Vector Search → Sentiment Filter → Summarization → Results
```

### 4. **Sentiment Filtering**
- Pre-LLM classifier using TF-IDF + Logistic Regression
- Filters retrieved chunks by sentiment before final summarization
- Improves efficiency and relevance

## 🎨 Example Queries

- "What do customers say about food quality?"
- "Tell me about negative experiences"
- "How is the service quality?"
- "What are customers complaining about?"
- "Show me positive reviews about the restaurant"

## 🔧 Configuration

You can modify various parameters:

- **Number of Reviews**: Adjust slider (50-500) in the UI
- **Top-K Results**: Number of reviews to retrieve (3-20)
- **Min Similarity**: Threshold for relevance (0.0-1.0)
- **Sentiment Filter**: Filter by positive/negative/neutral/all

## 📊 Model Details

### Embedding Model
- **Model**: `sentence-transformers/LaBSE`
- **Dimensions**: 768
- **Languages**: 109 languages
- **Type**: Cosine similarity search

### Sentiment Classifier
- **Algorithm**: TF-IDF Vectorizer + Logistic Regression
- **Features**: Bigrams and unigrams
- **Classes**: Positive, Negative, Neutral

## 🐛 Troubleshooting

### First-time model download is slow
- Normal behavior - LaBSE model is ~1.5 GB
- Download happens only once, cached afterwards

### Out of memory errors
- Reduce number of reviews in initialization
- Close other applications using GPU/RAM

### No results found
- Try lowering the similarity threshold
- Try broader queries
- Check if system is initialized

## 🚧 Future Enhancements

- [ ] Integration with real review APIs (Zomato, Swiggy, etc.)
- [ ] Support for more languages
- [ ] Advanced LLM-based summarization (GPT/LLaMA)
- [ ] Topic modeling and categorization
- [ ] Export results to CSV/PDF
- [ ] Real-time data updates

## 📝 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- **Sentence Transformers** library for multilingual embeddings
- **Gradio** for the beautiful UI framework
- **FAISS** by Facebook AI Research for efficient similarity search

---

**Built with ❤️ for multilingual understanding**

