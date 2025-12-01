# financial_analysis_multi_agent.py
import asyncio
import json
import uuid
from typing import Any, Dict, List

# Core agent primitives
from google.adk.agents import Agent, SequentialAgent, ParallelAgent, LoopAgent, LlmAgent
from google.adk.models.google_llm import Gemini

# Runners, sessions, memory
from google.adk.runners import InMemoryRunner, Runner
from google.adk.sessions import InMemorySessionService
from google.adk.memory import InMemoryMemoryService

# Tools and helpers
from google.adk.tools import AgentTool, FunctionTool, google_search, load_memory
from google.adk.tools import preload_memory
from google.genai import types

# MCP integration
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

# App + resumability
from google.adk.apps.app import App, ResumabilityConfig
import os
os.environ["GOOGLE_API_KEY"] ="AIzaSyANVeIDyr9OkfjEpd_gxefvu6BAGxXbZ2U"
APP_NAME = "FinancialDataAnalysisAgent"
USER_ID = "demo_user"
# -----------------------------
# Config
# -----------------------------
#RETRY_CONFIG = {"retries": 2, "backoff": 1}
RETRY_CONFIG = types.HttpRetryOptions(
    attempts=5,  # Maximum retry attempts
    exp_base=7,  # Delay multiplier
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],  # Retry on these HTTP errors
)
MODEL = Gemini(model="gemini-2.5-flash-lite", retry_options=RETRY_CONFIG)

# -----------------------------
# Custom tools (FunctionTool)
# -----------------------------
def get_world_bank_gdp(country_code: str = "IND", year: str = "2023") -> str:
    """
    Fetches the GDP (current US$) for a specific country and year from the World Bank API.
    
    Args:
        country_code (str): The ISO 3-letter country code (e.g., 'IND' for India).
        year (str): The year to fetch data for.
    
    Returns:
        str: A JSON string containing the GDP value or an error message.
    """
    try:
        url = f"https://api.worldbank.org/v2/country/{country_code}/indicator/NY.GDP.MKTP.CD?date={year}&format=json"
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        
        # Parse the specific value to help the agent
        if len(data) > 1 and data[1]:
            value = data[1][0]['value']
            return json.dumps({"country": country_code, "year": year, "gdp_usd": value})
        else:
            return "No data found for this country/year."
    except Exception as e:
        return f"Error fetching World Bank data: {str(e)}"

def get_imf_growth_data() -> str:
    """
    Fetches the Real GDP growth (Annual percent change) from the IMF API.
    Uses the key 'NGDP_RPCH' (which matches the Datamapper URL provided).
    
    Returns:
        str: JSON string with relevant growth data.
    """
    try:
        url = "https://www.imf.org/external/datamapper/api/v1/NGDP_RPCH?periods=2025"
        
        headers = {'User-Agent': 'ResearchAgent/1.0'} 
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        return json.dumps(response.json())
    except Exception as e:
        return f"Error fetching IMF data: {str(e)}"


#research_agent to fetch the relevant data from imf and world bank
research_agent = Agent(
    name="ResearchAgent",
    model=MODEL,
    instruction=("""
        You are a specialized financial research agent. 
        Your job is to fetch specific economic data using the provided tools.
        1. Use `get_world_bank_gdp` to find GDP in USD.
        2. Use `get_imf_growth_data` to find GDP growth percentages.
    
        Always quote the exact numbers returned by the tools and mention the source.
        """),
    tools=[get_world_bank_gdp, get_imf_growth_data],
    output_key="research_findings",
)

#analytical agent to to statistical analysis
analytical_agent = Agent(
    name="AnalyticalAgent",
    model=MODEL,
    instruction=("""
        You are a financial data analysis expert.
        Your job is to take the JSON outputs provided by ResearchAgent
        (including GDP in USD from World Bank and GDP growth percentages from IMF).
        
        Tasks:
        1. Compare the GDP levels and growth rates from both sources.
        2. Highlight any discrepancies or consistencies.
        3. Provide a concise analysis report in plain text JSON format.
        
        Rules:
        - Do not invent new facts; only use the provided JSON.
        - Always mention which source each number came from.
    """),
    output_key="analysis_report",
)
root_agent = SequentialAgent(
    name="ResearchSystem",
    sub_agents=[research_agent, analytical_agent],
)

# Parallel stage: res
async def run_session(
    runner_instance: Runner, user_queries: list[str] | str, session_id: str = "default"
):
    """Helper function to run queries in a session and display responses."""
    print(f"\n### Session: {session_id}")

    # Create or retrieve session
    try:
        session = await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )
    except:
        session = await session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )

    # Convert single query to list
    if isinstance(user_queries, str):
        user_queries = [user_queries]

    # Process each query
    for query in user_queries:
        print(f"\nUser > {query}")
        query_content = types.Content(role="user", parts=[types.Part(text=query)])

        # Stream agent response
        async for event in runner_instance.run_async(
            user_id=USER_ID, session_id=session.id, new_message=query_content
        ):
            if event.is_final_response() and event.content and event.content.parts:
                text = event.content.parts[0].text
                if text and text != "None":
                    print(f"Model: > {text}")


async def main():
    #session_id = f"climate-{uuid.uuid4()}"
    session_id = "financial_data_analysis_agent_01"
    user_payload = {
        "topic": "policy impacts on CO2 emissions",
        "region": "South Asia",
        "start": "2024-01-01",
        "end": "2025-11-30"
    }
    runner = InMemoryRunner(agent=root_agent)
    response = await runner.run_debug(
        "What is the current gdp of india according to imf and world bank?"
    )

if __name__ == "__main__":
    asyncio.run(main())
