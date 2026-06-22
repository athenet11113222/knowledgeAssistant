import os
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_MODEL_PATH = os.getenv("EMBEDDING_MODEL_PATH", "")
KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge-base")

SEMANTIC_WEIGHT = float(os.getenv("SEMANTIC_WEIGHT", "0.6"))
KEYWORD_WEIGHT = float(os.getenv("KEYWORD_WEIGHT", "0.4"))
TOP_K = int(os.getenv("TOP_K", "5"))

# Query rewriting configuration
QUERY_REWRITE_ENABLED = os.getenv("QUERY_REWRITE_ENABLED", "false").lower() == "true"

# Reranking configuration
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "false").lower() == "true"
RERANK_CANDIDATE_COUNT = int(os.getenv("RERANK_CANDIDATE_COUNT", "15"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))

# Parallel tool execution
PARALLEL_TOOL_EXECUTION = os.getenv("PARALLEL_TOOL_EXECUTION", "true").lower() == "true"
MAX_PARALLEL_TOOLS = int(os.getenv("MAX_PARALLEL_TOOLS", "5"))

# Context window management
MAX_AGENT_ROUNDS = int(os.getenv("MAX_AGENT_ROUNDS", "10"))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "40"))
