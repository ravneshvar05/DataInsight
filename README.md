# 🤖 AI Data Insight System

Automated data analysis system powered by LLaMA-70B via Grok API.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env and add your GROK_API_KEY
```

### 3. Run Application
```bash
streamlit run app.py
```

Navigate to `http://localhost:8501`

## 🧪 Run Tests
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test file
pytest tests/unit/test_universal_analyzer.py -v
```

## 📊 Usage

1. **Upload CSV**: Use sidebar to upload your dataset
2. **Ask Questions**: Enter queries in natural language
3. **Get Insights**: Receive AI-powered analysis with visualizations

### Example Queries

- `Analyze Price` - Deep dive into Price feature
- `Price vs Sales` - Relationship analysis
- `Brand wise sales` - Group comparison
- `Ad efficiency` - Performance analysis
- `Price=50 Sales=1000` - What-if scenario

## 🏗️ Architecture
```
Data Upload → Feature Detection → Query Processing → 
Universal Analysis → LLM Insights → Visualization → Results
```

## 📁 Project Structure

See `project_structure.txt` for complete file organization.

## 🔧 Configuration

Edit `config/settings.py` or `.env` file:

- `GROK_API_KEY`: Your Grok API key
- `MAX_ROWS`: Maximum rows to process (default: 100000)
- `LOG_LEVEL`: Logging level (default: INFO)

## 📝 License

MIT License - See LICENSE file