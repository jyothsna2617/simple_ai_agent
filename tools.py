
from datetime import datetime

from langchain_community.tools import (
    DuckDuckGoSearchRun,
    WikipediaQueryRun
)

from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool
from langchain_core.tools import Tool
# 1. DuckDuckGo Search Tool

search = DuckDuckGoSearchRun()

@tool
def search_tool(query: str) -> str:
    """Search the web for research-related information."""
    return search.run(query)

# 2. Wikipedia Search Tool


wiki_wrapper = WikipediaAPIWrapper(
    top_k_results=3,
    doc_content_chars_max=2000
)

wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper)

@tool
def wikipedia_tool(query: str) -> str:
    """Search Wikipedia for background information."""
    return wiki.run(query)

# 3. Save Research Output Tool


def save_to_txt(data: str, filename: str = "research_output.txt") -> str:

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    formatted_text = (
        f"\n--- Research Output ---\n"
        f"Timestamp: {timestamp}\n\n"
        f"{data}\n"
    )

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Successfully saved to {filename}"


save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description=(
        "Use this tool to save the final research report. "
        "After completing research and generating the report, "
        "you MUST call this tool with the complete report as input. "
        "Do not call it with only the research question."
    )
)


# 4. Collect All Tools

tools = [
    search_tool,
    wikipedia_tool,
    save_tool
]
