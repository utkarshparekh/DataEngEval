# NL→SQL Leaderboard

A config-driven evaluation platform for English → SQL tasks across Presto, BigQuery, and Snowflake. This Hugging Face Space allows users to evaluate natural language to SQL generation models on standardized datasets and view results on a public leaderboard.

## 🚀 Features

- **Multi-dialect support**: Evaluate SQL generation for Presto, BigQuery, and Snowflake
- **Config-driven models**: Add new models by editing `config/models.yaml`
- **Multiple datasets**: NYC Taxi (with more coming)
- **Comprehensive metrics**: Correctness, execution success, result matching, latency, readability
- **Public leaderboard**: Track performance across models and datasets
- **DuckDB execution**: Fast SQL execution and result comparison
- **SQL transpilation**: Automatic dialect conversion using sqlglot
- **Remote inference**: No heavy model downloads - uses Hugging Face Inference API

## 🏗️ Project Structure

```
dataeng-leaderboard/
├── app.py                     # Main Gradio application
├── requirements.txt           # Dependencies for Hugging Face Spaces
├── config/
│   └── models.yaml           # Model configurations
├── src/                      # Source code modules
│   ├── evaluator.py          # Dataset management and evaluation
│   ├── models_registry.py    # Model configuration and interfaces
│   ├── scoring.py            # Metrics computation
│   └── utils/                # Utility functions
├── tasks/                    # Dataset definitions
│   ├── nyc_taxi_small/       # NYC Taxi dataset
│   └── leaderboard.parquet  # Results storage
├── prompts/                  # SQL generation templates
│   ├── template_presto.txt
│   ├── template_bigquery.txt
│   └── template_snowflake.txt
└── static/                   # Static assets
```

## 🚀 Quick Start

### Running on Hugging Face Spaces

1. **Fork this Space**: Click "Fork" on the Hugging Face Space
2. **Configure**: Add your `HF_TOKEN` as a secret in Space settings (optional)
3. **Deploy**: The Space will automatically build and deploy
4. **Use**: Access the Space URL to start evaluating models

### Running Locally

1. Clone this repository:
```bash
git clone <repository-url>
cd dataeng-leaderboard
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables (optional):
```bash
export HF_TOKEN="your_huggingface_token"  # For Hugging Face models
```

**Note**: If no HF_TOKEN is provided, the system will automatically enable **mock mode** for demo purposes. Mock mode generates realistic SQL queries and provides full functionality for testing the evaluation pipeline.

4. Run the application:
```bash
gradio app.py
```

The app will be available at `http://localhost:7860`.

## 📊 Usage

### Evaluating Models

1. **Select Dataset**: Choose from available datasets (NYC Taxi)
2. **Choose Dialect**: Select target SQL dialect (Presto, BigQuery, Snowflake)
3. **Pick Test Case**: Select a specific natural language question to evaluate
4. **Select Models**: Choose one or more models to evaluate
5. **Run Evaluation**: Click "Run Evaluation" to generate SQL and compute metrics
6. **View Results**: See individual results and updated leaderboard

### Understanding Metrics

The platform computes several metrics for each evaluation:

- **Correctness (Exact)**: Binary score (0/1) for exact result match
- **Execution Success**: Binary score (0/1) for successful SQL execution
- **Result Match F1**: F1 score for partial result matching
- **Latency**: Response time in milliseconds
- **Readability**: Score based on SQL structure and formatting
- **Dialect Compliance**: Binary score (0/1) for successful SQL transpilation

**Composite Score** combines all metrics with weights:
- Correctness: 40%
- Execution Success: 25%
- Result Match F1: 15%
- Dialect Compliance: 10%
- Readability: 5%
- Latency: 5%

## ⚙️ Configuration

### Adding New Models

Edit `config/models.yaml` to add new models:

```yaml
models:
  - name: "Your Model Name"
    provider: "huggingface"  # or "openai"
    model_id: "your/model-id"
    params:
      max_new_tokens: 512
      temperature: 0.1
    description: "Description of your model"
```

Supported providers:
- `huggingface`: Uses Hugging Face Inference API

### Adding New Datasets

1. Create a new folder under `tasks/` (e.g., `tasks/my_dataset/`)
2. Add three required files:

**`schema.sql`**: Database schema definition
```sql
CREATE TABLE my_table (
    id INTEGER,
    name VARCHAR(100)
);
```

**`loader.py`**: Database creation script
```python
import duckdb
import os

def create_database(db_path: str = "my_dataset.duckdb"):
    conn = duckdb.connect(db_path)
    # Create tables and insert sample data
    conn.execute("CREATE TABLE my_table (id INTEGER, name VARCHAR(100))")
    conn.executemany("INSERT INTO my_table VALUES (?, ?)", [(1, "Alice"), (2, "Bob")])
    conn.close()
    return db_path
```

**`cases.yaml`**: Test cases with questions and reference SQL
```yaml
cases:
  - id: "simple_query"
    question: "How many records are in the table?"
    reference_sql:
      presto: "SELECT COUNT(*) FROM my_table"
      bigquery: "SELECT COUNT(*) FROM my_table"
      snowflake: "SELECT COUNT(*) FROM my_table"
    difficulty: "easy"
    description: "Simple count query"
```

### Customizing Prompts

Edit prompt templates in the `prompts/` directory:
- `template_presto.txt`: For Presto/Trino SQL
- `template_bigquery.txt`: For BigQuery SQL
- `template_snowflake.txt`: For Snowflake SQL

Templates must include `{schema}` and `{question}` placeholders.

## 🏗️ Architecture

### Core Components

- **`app.py`**: Gradio UI and main application
- **`src/evaluator.py`**: Dataset management, SQL execution, and metrics computation
- **`src/models_registry.py`**: Model configuration loading and API interfaces
- **`src/scoring.py`**: Metrics normalization and composite scoring
- **`config/models.yaml`**: Model configurations
- **`prompts/`**: SQL generation prompt templates
- **`tasks/`**: Dataset definitions and test cases

### Data Flow

1. User selects dataset, dialect, case, and models
2. System loads dataset schema and creates DuckDB database
3. For each model:
   - Loads appropriate prompt template
   - Generates SQL using Hugging Face Inference API
   - Transpiles SQL to target dialect
   - Executes both reference and candidate SQL
   - Computes metrics and composite score
4. Results are added to leaderboard and displayed

### Storage

- **Leaderboard**: Stored in `tasks/leaderboard.parquet` (persists across runs)
- **Databases**: Temporary DuckDB files created per evaluation
- **Models**: Loaded dynamically from YAML configuration

## 🔧 Hugging Face Spaces Optimization

This project is specifically optimized for Hugging Face Spaces deployment:

### Key Features
- **Remote Inference**: Uses Hugging Face Inference API instead of local model loading
- **Lightweight Dependencies**: Minimal requirements.txt without heavy ML libraries
- **No Local Models**: All model inference happens remotely
- **Automatic Deployment**: Git-based deployment with automatic builds

### Environment Variables
- `HF_TOKEN`: Hugging Face API token (optional - enables real model inference)
- `MOCK_MODE`: Set to "true" to force mock mode for demos

### Mock Mode
When no API keys are available, the system automatically enables mock mode, which:
- Generates realistic SQL queries based on question patterns
- Provides full evaluation functionality for testing
- Shows how the system works without requiring external APIs
- Perfect for demos and development

## 🤝 Contributing

### Adding New Features

1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Test thoroughly
5. Submit a pull request

### Testing

Run the test suite:
```bash
pytest src/
```

### Code Style

Format code with Black:
```bash
black .
```

Check code style with flake8:
```bash
flake8 .
```

## 🐛 Troubleshooting

### Common Issues

**"Model not found" error**: Check that the model is properly configured in `config/models.yaml`**

**"Dataset not found" error**: Ensure the dataset folder exists under `tasks/` with all required files

**API errors**: Verify that API keys are set correctly and models are accessible

**SQL execution errors**: Check that the dataset loader creates valid data and the schema is correct

### Performance Tips

- Use smaller datasets for faster evaluation
- Limit the number of models evaluated simultaneously
- Consider using Hugging Face Inference API for better performance

## 📄 License

This project is open source. Please check the license file for details.

## 🙏 Acknowledgments

- Built with [Gradio](https://gradio.app/)
- SQL transpilation powered by [sqlglot](https://github.com/tobymao/sqlglot)
- Database execution using [DuckDB](https://duckdb.org/)
- Model APIs from [Hugging Face](https://huggingface.co/)
- Deployed on [Hugging Face Spaces](https://huggingface.co/spaces)