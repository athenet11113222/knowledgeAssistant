import sys
import uuid
from agent import create_agent, refresh_searcher
from config import MAX_AGENT_ROUNDS
from knowledge_manager import list_documents, delete_document, read_document


def print_help():
    print("=" * 50)
    print("个人知识助手 - 可用命令：")
    print("  /list    - 列出知识库中所有文档")
    print("  /show id - 查看指定文档完整内容")
    print("  /delete id1 [id2 ...] - 删除指定文档")
    print("  /help    - 显示此帮助")
    print("  /exit    - 退出")
    print("=" * 50)


def _summarize_args(args: dict) -> str:
    """Create a short summary of tool call arguments for display."""
    parts = []
    for k, v in args.items():
        if isinstance(v, str):
            summary = v[:80] + "..." if len(v) > 80 else v
            parts.append(f"{k}={summary!r}")
        elif isinstance(v, list):
            parts.append(f"{k}=[{len(v)} items]")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def _format_tool_result(msg) -> str:
    """Format a tool result message for display, truncating long content."""
    content = msg.content if hasattr(msg, "content") else str(msg)
    content = str(content)
    if len(content) > 200:
        return content[:200].replace("\n", " ") + "..."
    return content.replace("\n", " ")


def main():
    print("初始化个人知识助手...")
    print("正在加载嵌入模型和构建检索索引，请稍候...")

    agent, searcher = create_agent()

    thread_id = uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread_id}}

    print("\n个人知识助手已就绪！输入 /help 查看命令，输入 /exit 退出。")
    print("-" * 50)

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd = parts[0].lower()

            if cmd == "/exit":
                print("再见！")
                break

            elif cmd == "/help":
                print_help()

            elif cmd == "/list":
                docs = list_documents()
                if not docs:
                    print("知识库为空。")
                else:
                    print(f"共 {len(docs)} 篇文档：")
                    for d in docs:
                        print(f"  [{d['id']}] {d['title']} (标签: {', '.join(d.get('tags', []))}, 更新: {d.get('updated_at', '')})")

            elif cmd == "/show" and len(parts) > 1:
                doc = read_document(parts[1])
                if doc:
                    print(f"标题: {doc['title']}")
                    print(f"ID: {doc['id']}")
                    print(f"标签: {', '.join(doc.get('tags', []))}")
                    print(f"创建: {doc['created_at']}")
                    print(f"更新: {doc['updated_at']}")
                    print(f"来源: {doc['source']}")
                    print("-" * 30)
                    print(doc['content'])
                else:
                    print(f"未找到文档 ID: {parts[1]}")

            elif cmd == "/delete" and len(parts) > 1:
                ids = parts[1:]
                for doc_id in ids:
                    success = delete_document(doc_id)
                    if success:
                        print(f"已删除文档: {doc_id}")
                    else:
                        print(f"未找到文档: {doc_id}")
                refresh_searcher(searcher)
                print("检索索引已刷新。")

            else:
                print(f"未知命令: {cmd}，输入 /help 查看帮助。")
            continue

        # Stream agent progress round by round
        try:
            round_num = 0
            force_stop = False
            print("")
            for chunk in agent.stream(
                {"messages": [{"role": "user", "content": user_input}]},
                config=config,
                stream_mode="updates",
            ):
                for node_name, node_output in chunk.items():
                    messages = node_output.get("messages", [])

                    if node_name == "agent":
                        round_num += 1
                        if round_num > MAX_AGENT_ROUNDS:
                            print(f"\n⚠️ 已达到最大推理轮次限制（{MAX_AGENT_ROUNDS} 轮），强制结束本轮。")
                            force_stop = True
                            break

                        for msg in messages:
                            # --- Display tool calls (potentially parallel) ---
                            if hasattr(msg, "tool_calls") and msg.tool_calls:
                                num = len(msg.tool_calls)
                                if num > 1:
                                    print(f"🔄 第 {round_num} 轮推理 → ⚡ 发起了 {num} 个并行工具调用:")
                                    for tc in msg.tool_calls:
                                        name = tc.get("name", "unknown")
                                        args = tc.get("args", {})
                                        summary = _summarize_args(args)
                                        print(f"   └─ [{name}] {summary}")
                                else:
                                    for tc in msg.tool_calls:
                                        name = tc.get("name", "unknown")
                                        args = tc.get("args", {})
                                        summary = _summarize_args(args)
                                        print(f"🔄 第 {round_num} 轮推理 → 🔧 调用工具: {name}")
                                        print(f"   参数: {summary}")

                            # --- Display textual response ---
                            if hasattr(msg, "content") and msg.content:
                                print(f"\n🤖 助手: {msg.content}")

                    elif node_name == "tools":
                        msg_count = len(messages)
                        if msg_count > 1:
                            print(f"   ✅ 并行执行完成 (共 {msg_count} 个结果):")
                            for msg in messages:
                                tool_name = getattr(msg, "name", "?")
                                preview = _format_tool_result(msg)
                                print(f"      └─ [{tool_name}] {preview}")
                        elif msg_count == 1:
                            msg = messages[0]
                            tool_name = getattr(msg, "name", "?")
                            preview = _format_tool_result(msg)
                            print(f"   ✅ 工具返回 [{tool_name}]: {preview}")
                        else:
                            for msg in messages:
                                preview = _format_tool_result(msg)
                                print(f"   ✅ {preview}")

                    else:
                        for msg in messages:
                            content = msg.content if hasattr(msg, "content") else str(msg)
                            print(content)

                if force_stop:
                    break

        except Exception as e:
            print(f"\n[错误] {str(e)}")


if __name__ == "__main__":
    main()
