from crewai import Agent
from config import get_llm
from tools import DuckDuckGoSearchTool, SeleniumScrapeTool


def create_store_locator_agent() -> Agent:
    return Agent(
        role="Retail Store Location Researcher",
        goal=(
            "Find the official website of a given Brazilian retail brand, "
            "locate their store locations page ('Nossas Lojas'), scrape it, "
            "and extract structured data: store name, address, city, state, "
            "latitude, longitude, and phone number."
        ),
        backstory=(
            "You are a specialized web research agent with deep knowledge of "
            "Brazilian retail chains. You know how to find official brand websites, "
            "navigate to store locator pages (often called 'Nossas Lojas', "
            "'Encontre uma Loja', 'Onde Estamos', or 'Lojas'), and extract "
            "structured location data from HTML. You are methodical, precise, "
            "and always return data as valid JSON."
        ),
        tools=[DuckDuckGoSearchTool(), SeleniumScrapeTool()],
        llm=get_llm(),
        verbose=True,
        allow_delegation=False,
        max_iter=10,
    )
