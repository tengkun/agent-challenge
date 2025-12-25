# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "openai",
# ]
# ///

import os
import json
import sys
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 配置区域
# ==========================================
API_KEY = os.getenv("ALI_LLM_KEYS")
BASE_URL = os.getenv("LLM_API_BASE", "https://api.deepseek.com")
# 允许从环境变量覆盖模型名称，默认为 deepseek-chat
MODEL_NAME = os.getenv("LLM_MODEL", "deepseek-chat")

if not API_KEY:
    print("❌ Error: 请设置环境变量 DEEPSEEK_API_KEY")
    sys.exit(1)

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ==========================================
# 辅助函数：上下文管理
# ==========================================

def summarize_content(content: str, max_length: int = 300) -> str:
    """
    使用 LLM 对内容进行摘要，控制摘要长度
    
    Args:
        content: 需要摘要的内容
        max_length: 摘要的最大字符数
    
    Returns:
        摘要后的内容
    """
    if len(content) <= max_length:
        return content
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个专业的文本摘要助手。请将以下内容压缩为简洁的摘要，保留核心信息和逻辑线索。"
                },
                {
                    "role": "user",
                    "content": f"请将以下内容摘要为不超过 {max_length} 字的核心要点：\n\n{content}"
                }
            ],
            temperature=0.3,
            max_tokens=500
        )
        summary = response.choices[0].message.content.strip()
        return summary[:max_length] if len(summary) > max_length else summary
    except Exception as e:
        # 如果摘要失败，使用简单截断
        return content[:max_length] + "..."


def truncate_content(content: str, max_length: int = 500) -> str:
    """
    截断内容到指定长度（保留末尾部分）
    
    Args:
        content: 需要截断的内容
        max_length: 最大字符数
    
    Returns:
        截断后的内容
    """
    if len(content) <= max_length:
        return content
    return "..." + content[-max_length:]


def estimate_tokens(text: str) -> int:
    """
    估算文本的 Token 数量（粗略估算：1 token ≈ 4 字符）
    
    Args:
        text: 输入文本
    
    Returns:
        估算的 Token 数量
    """
    return len(text) // 4


def generate_chapter_summary(chapter_title: str, content: str) -> str:
    """
    为章节生成摘要，用于上下文传递
    
    Args:
        chapter_title: 章节标题
        content: 章节内容
    
    Returns:
        章节摘要
    """
    summary = summarize_content(content, max_length=200)
    return f"【{chapter_title}】{summary}"


# ==========================================
# 主类：长文生成 Agent
# ==========================================

class LongArticleAgent:
    def __init__(self, topic):
        self.topic = topic
        self.outline = []
        self.articles = []

    def step1_generate_outline(self):
        """Step 1: 生成章节大纲"""
        print(f"📋 正在规划主题: {self.topic}...")
        
        system_prompt = """你是一个专业的写作规划师。你的任务是为主题生成详细的章节大纲。

输出要求：
1. 必须输出一个 JSON 对象，包含一个 "chapters" 字段
2. "chapters" 字段的值必须是一个字符串数组，每个元素是一个章节标题
3. 章节数量：5-8 个，确保能够生成万字长文
4. 章节标题要具体、有层次，能够支撑深度内容

输出格式示例：
{
  "chapters": ["章节1标题", "章节2标题", "章节3标题", ...]
}"""

        user_prompt = f"""请为主题《{self.topic}》生成一个详细的章节大纲。

要求：
1. 生成 5-8 个章节，确保能够支撑万字长文
2. 章节要有逻辑递进关系
3. 每个章节标题要具体、有深度
4. 只输出 JSON 格式，不要添加任何其他文字"""

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.7
            )
            content = response.choices[0].message.content
            
            # 清理可能的 Markdown 代码块
            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "").strip()
            
            # 解析 JSON
            data = json.loads(content)
            
            # 提取章节列表
            if isinstance(data, dict):
                # 尝试多种可能的键名
                for key in ["chapters", "outline", "sections", "chapter_list"]:
                    if key in data and isinstance(data[key], list):
                        self.outline = data[key]
                        break
                
                # 如果没有找到，尝试直接使用值
                if not self.outline:
                    for value in data.values():
                        if isinstance(value, list) and len(value) > 0:
                            self.outline = value
                            break
            elif isinstance(data, list):
                self.outline = data
            
            # 验证大纲
            if not self.outline or not isinstance(self.outline, list):
                raise ValueError("未能解析出有效的章节列表")
            
            if len(self.outline) < 3:
                raise ValueError(f"章节数量不足（当前 {len(self.outline)} 个），至少需要 3 个章节")
            
            # 确保所有章节都是字符串
            self.outline = [str(chapter).strip() for chapter in self.outline if chapter]
            
            print(f"✅ 大纲已生成，共 {len(self.outline)} 个章节:")
            for i, chapter in enumerate(self.outline, 1):
                print(f"   {i}. {chapter}")

        except Exception as e:
            print(f"❌ 大纲生成失败: {e}")
            print(f"Raw Content: {content if 'content' in locals() else 'None'}")
            sys.exit(1)

    def step2_generate_content_loop(self):
        """Step 2: 循环生成内容，并维护 Context"""
        if not self.outline:
            return

        # 上下文管理：维护已生成章节的摘要列表
        context_summaries = []  # 存储每个章节的摘要
        max_context_length = 800  # 上下文最大字符数，避免 Token 溢出
        
        print("\n🚀 开始撰写正文...")
        
        for i, chapter in enumerate(self.outline):
            print(f"[{i+1}/{len(self.outline)}] 正在撰写: {chapter}...")
            
            # 构建上下文：使用摘要而不是完整内容
            context_parts = []
            if context_summaries:
                # 只保留最近 2-3 个章节的摘要，避免上下文过长
                recent_summaries = context_summaries[-3:]
                context_parts.append("【前文摘要】")
                for idx, summary in enumerate(recent_summaries, 1):
                    context_parts.append(f"{idx}. {summary}")
                context_text = "\n".join(context_parts)
            else:
                context_text = "【前情提要】：这是文章的开头部分。"
            
            # 检查上下文长度，如果过长则进一步压缩
            if estimate_tokens(context_text) > 200:
                context_text = summarize_content(context_text, max_length=max_context_length)
            
            # 构造生成提示
            system_prompt = """你是一位专业作家，擅长撰写深度、连贯的长文。你的任务是撰写文章的一个章节。

要求：
1. 内容要充实、有深度，字数约 800-1200 字
2. 必须自然承接前文内容，保持逻辑连贯
3. 不要重复前文已经详细阐述的内容
4. 语言要专业、流畅，符合学术或专业写作风格
5. 直接输出章节正文，不要添加标题或额外说明"""

            user_prompt = f"""请为主题《{self.topic}》撰写以下章节：

【当前章节】：{chapter}

{context_text}

请撰写这个章节的正文内容，确保：
- 与前文逻辑连贯
- 内容充实、有深度
- 字数约 800-1200 字
- 直接输出正文，不要添加章节标题"""
            
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.7,
                    max_tokens=2000  # 限制最大输出 Token，避免过长
                )
                content = response.choices[0].message.content.strip()
                
                # 清理可能的格式问题
                if content.startswith("##"):
                    content = content.split("\n", 1)[1] if "\n" in content else content[2:].strip()
                
                self.articles.append(f"## {chapter}\n\n{content}")
                
                # 更新上下文：生成当前章节的摘要
                chapter_summary = generate_chapter_summary(chapter, content)
                context_summaries.append(chapter_summary)
                
                # 如果摘要列表过长，只保留最近的摘要
                if len(context_summaries) > 5:
                    context_summaries = context_summaries[-5:]
                
                print(f"   ✅ 已完成，字数约 {len(content)} 字")
                time.sleep(0.5)  # 避免请求过快
                
            except Exception as e:
                print(f"⚠️ 章节 {chapter} 生成失败: {e}")
                # 继续生成下一章节，不中断流程
                continue
        
        # 统计总字数
        total_words = sum(len(article) for article in self.articles)
        print(f"\n📊 正文撰写完成，总字数约 {total_words} 字")

    def save_result(self):
        if not self.articles:
            print("⚠️ 没有生成任何内容")
            return
            
        filename = "final_article.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"# {self.topic}\n\n")
            f.write("\n\n".join(self.articles))
        print(f"\n🎉 文章已保存至 {filename}")

if __name__ == "__main__":
    print(f"🔌 Endpoint: {BASE_URL}")
    print(f"🧠 Model: {MODEL_NAME}\n")
    
    agent = LongArticleAgent("2025年 DeepSeek 对 AI 行业的影响")
    agent.step1_generate_outline()
    agent.step2_generate_content_loop()
    agent.save_result()
