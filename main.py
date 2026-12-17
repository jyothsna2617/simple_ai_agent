
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

from tools import search_tool, wikipedia_tool, save_to_txt

load_dotenv()


# 1. Define output structure
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


# 2. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


# 3. Create tools list
tools = [
    search_tool,
    wikipedia_tool
]


# 4. Create agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are an AI research assistant.

    Your responsibilities:
    1. Understand the user's research question.
    2. Use search and Wikipedia tools to find information.
    3. Summarize the findings.
    4. Provide sources based on search results.
    5. Mention which tools you used.
    6. Generate a complete research report.

    Do not invent sources.
    """,
    response_format=ResearchResponse
)


# 5. Get user input
query = input("How can I help you with your research? ")


# 6. Invoke agent
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": query
        }
    ]
})


# 7. Get structured output
structured_response = result["structured_response"]

print("\n===== RESEARCH REPORT =====")

report = structured_response.model_dump_json(indent=4)

print(report)


# 8. Automatically save research report
save_result = save_to_txt(report)

print("\n===== SAVE STATUS =====")
print(save_result)
