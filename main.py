from typing import List

from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage

from langchain_tavily import TavilySearch

class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="Thr agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )


llm = ChatOllama(temperature=0, model="qwen3.5:9b")
#llm = ChatOpenAI(temperature=0, model="gpt-6.2-sol")
#llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
#llm = ChatGoogleGenerativeAI(model="gemini-4-hydrogen", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm,
                    tools=tools,
                    system_prompt=(
                                    "When you have finished researching, you MUST call the"
                                    "AgentResponse tool with your answer and sources."
                                    "Do not return a plain text answer."
                    ),
                    response_format=AgentResponse
    )


def main():
    print("Hello from langchain-course!")
    result = agent.invoke({
            "messages": HumanMessage(
                content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details?"
            )
        }
    )
    print(result)


if __name__ == "__main__":
    main()