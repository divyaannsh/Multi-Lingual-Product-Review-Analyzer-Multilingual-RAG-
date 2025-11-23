# 🚀 Quick Start Guide

Get your Multi-Lingual Product Review Analyzer up and running in minutes!

## Option 1: Using the Run Script (Easiest)

```bash
cd /Users/divyanshsrivastava/Documents/ragprojects
./run.sh
```

This script will:
- Create a virtual environment
- Install all dependencies
- Launch the application

## Option 2: Manual Setup

### Step 1: Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 2: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Run the Application
```bash
python app.py
```

## Option 3: Test First (Recommended)

Before launching the full UI, test that everything works:

```bash
python demo.py
```

This will run a quick demo and verify all components are working.

## First Time Setup

When you first run the application:

1. **Model Download**: The LaBSE model (~1.5 GB) will be downloaded automatically. This is a one-time process and may take 5-10 minutes depending on your internet speed.

2. **Data Generation**: Mock reviews in Hindi, Marathi, and Tamil will be generated automatically.

3. **Training**: The sentiment classifier will be trained on the generated data.

4. **Indexing**: All reviews will be indexed for fast retrieval.

**Note**: The first initialization may take 5-10 minutes. Subsequent runs will be much faster as everything is cached.

## Using the Application

1. **Click "Initialize System"** in the Gradio UI
2. **Wait for initialization** (check the status box)
3. **Enter your question** in any language
4. **Optionally filter by sentiment** (Positive/Negative/Neutral/All)
5. **Click "Query Reviews"** or press Enter
6. **View results** - summary and detailed reviews

## Example Questions

- "What do customers say about food quality?"
- "Tell me about negative experiences"
- "How is the service?"
- "What are customers complaining about?"
- "Show me positive reviews"

## Troubleshooting

### "Module not found" errors
- Make sure virtual environment is activated
- Run `pip install -r requirements.txt` again

### Out of memory
- Reduce number of reviews (use slider in UI)
- Close other applications

### Slow first run
- Normal! Model download is ~1.5 GB
- Only happens once, subsequent runs are fast

### Port already in use
- Change port in `app.py`: `app.launch(server_port=7861)`

## Next Steps

- Try different queries in different languages
- Experiment with sentiment filtering
- Adjust similarity thresholds
- Generate more reviews for better results

Enjoy analyzing multilingual reviews! 🎉

