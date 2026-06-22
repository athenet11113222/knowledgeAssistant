from langgraph.checkpoint.memory import MemorySaver
from langchain_deepseek import ChatDeepSeek

from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, MODEL_NAME,
    MAX_HISTORY_MESSAGES,
)
from tools.rag_tool import search_knowledge, set_searcher
from tools.conversation_save_tool import save_conversation_to_knowledge
from tools.file_integration_tool import read_local_file, save_to_knowledge_base
from tools.knowledge_forget_tool import find_outdated_knowledge
from retriever.hybrid_search import HybridSearcher
from knowledge_manager import list_documents
from graph import build_agent

SYSTEM_PROMPT = """你是一个个人知识助手。你可以帮助用户管理他们的知识库，包括搜索、保存、导入和清理知识。

你有以下工具可用：
1. search_knowledge - 在知识库中搜索相关文档
2. save_conversation_to_knowledge - 将当前对话整理并保存到知识库
3. read_local_file - 阅读本地PDF/TXT/MD文件内容
4. save_to_knowledge_base - 将内容保存为知识库MD文档
5. find_outdated_knowledge - 查找知识库中可能过时的文档

使用指南：
- 当用户询问信息时，先用 search_knowledge 在知识库中搜索
- 当用户说"保存对话"、"记录"、"整理"时，先整理对话内容再用 save_conversation_to_knowledge 保存
- 当用户提供文件路径要阅读/查看/分析时，用 read_local_file 读取文件内容
- 当用户要求将内容保存到知识库时，用 save_to_knowledge_base，并生成一句简洁的标题概括内容
- 当用户说"遗忘"、"清理过时知识"时，用 find_outdated_knowledge 查找候选文档
- 删除文档后，如果用户要求，可以告诉用户刷新索引

并行工具调用策略：
- 当用户的问题涉及多个独立信息源时，你可以在同一次回复中同时发起多个工具调用，这些调用会自动并行执行
- 以下工具调用之间互不依赖，可以安全地并行发起：
  * search_knowledge 的不同查询之间（如同时搜索"Python"和"Rust"）
  * search_knowledge + read_local_file（搜索知识和阅读文件互不依赖）
  * search_knowledge + find_outdated_knowledge（都是只读查询，互不影响）
  * read_local_file + find_outdated_knowledge（互不依赖）
- 以下情况请按顺序执行（不要并行）：
  * 需要根据 read_local_file 的结果来决定 save_to_knowledge_base 的内容时，先读取再保存
  * 需要根据 find_outdated_knowledge 的结果来决定删除哪些文档时，先查找再让用户确认
- 始终分析工具调用之间是否有依赖关系，如果无依赖，优先并行调用以提升效率

对话风格：简洁、有帮助、中文回复。"""


def create_agent():
    searcher = HybridSearcher(list_documents())
    set_searcher(searcher)

    llm = ChatDeepSeek(
        model=MODEL_NAME,
        api_key=DEEPSEEK_API_KEY,
        api_base=DEEPSEEK_BASE_URL,
        temperature=0.7,
        extra_body={"thinking": {"type": "disabled"}},
    )

    tools = [
        search_knowledge,
        save_conversation_to_knowledge,
        read_local_file,
        save_to_knowledge_base,
        find_outdated_knowledge,
    ]

    memory = MemorySaver()

    agent = build_agent(
        llm=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory,
        max_history=MAX_HISTORY_MESSAGES,
    )

    return agent, searcher


def refresh_searcher(searcher: HybridSearcher):
    searcher.rebuild(list_documents())
    set_searcher(searcher)
