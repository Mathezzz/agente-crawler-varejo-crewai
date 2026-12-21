import json
from typing import Type
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from ddgs import DDGS


class DuckDuckGoSearchInput(BaseModel):
    query: str = Field(description="The search query to send to DuckDuckGo")
    max_results: int = Field(default=5, description="Maximum number of results to return")


class DuckDuckGoSearchTool(BaseTool):
    name: str = "duckduckgo_search"
    description: str = (
        "Search the web using DuckDuckGo. Returns a JSON list of results with "
        "title, url, and snippet. Use this to find official brand websites or "
        "specific store locator pages."
    )
    args_schema: Type[BaseModel] = DuckDuckGoSearchInput

    def _run(self, query: str, max_results: int = 5) -> str:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            if not results:
                return "No results found."
            formatted = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                }
                for r in results
            ]
            output = json.dumps(formatted, ensure_ascii=False, indent=2)
            print(f"\n[DDG] Query: {query!r} — {len(formatted)} result(s)")
            print(output)
            return output
        except Exception as e:
            return f"Search error: {e}"


class SeleniumScrapeInput(BaseModel):
    url: str = Field(description="The full URL to scrape with Selenium")
    wait_time: int = Field(default=5, description="Seconds to wait for JS to render")


class SeleniumScrapeTool(BaseTool):
    name: str = "selenium_scraper"
    description: str = (
        "Scrape a URL using a headless Chrome browser via Selenium. "
        "Renders JavaScript — use this for dynamic/SPA store locator pages. "
        "Returns the full page text content."
    )
    args_schema: Type[BaseModel] = SeleniumScrapeInput

    def _run(self, url: str, wait_time: int = 5) -> str:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager
        import time

        options = Options()
        options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1920,1080")
        options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")

        driver = None
        try:
            driver = webdriver.Chrome(
                service=Service(ChromeDriverManager().install()),
                options=options,
            )
            driver.get(url)
            time.sleep(wait_time)

            content = driver.find_element("tag name", "body").text
            if not content.strip():
                content = driver.page_source

            max_chars = 15000
            if len(content) > max_chars:
                content = content[:max_chars] + "\n...[truncated]"

            return content

        except Exception as e:
            return f"Selenium error for {url}: {e}"
        finally:
            if driver:
                driver.quit()
