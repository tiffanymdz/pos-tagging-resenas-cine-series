import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MODEL = os.getenv('OLLAMA_MODEL','qwen3:1.7b')
HOST = os.getenv('OLLAMA_HOST','http://localhost:11434')
TOP_K = 5
MEMORY = 5
