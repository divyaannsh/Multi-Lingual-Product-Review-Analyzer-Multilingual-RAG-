#!/bin/bash

# Multi-Lingual Product Review Analyzer - Quick Start Script

echo "🌍 Multi-Lingual Product Review Analyzer"
echo "========================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Install/upgrade pip
echo "📥 Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Run the application
echo ""
echo "✅ Setup complete! Starting application..."
echo ""
python app.py

