import os
from urllib.parse import urlsplit

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.tools import ToolException
from rich import print
from tavily import TavilyClient

load_dotenv()


def _tavily_client() -> TavilyClient:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise ToolException("Set TAVILY_API_KEY in the project .env file or in your environment.")

    return TavilyClient(api_key=api_key)


def is_web_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.hostname)
    except ValueError:
        return False


@tool
def web_search(query: str) -> dict:
    """Search the web with Tavily and return up to five results."""
    return _tavily_client().search(query=query, max_results=5)


@tool
def scrape_url(url: str) -> dict:
    """Extract text from a public source URL using Tavily."""
    if not is_web_url(url):
        return {"url": url, "error": "Expected a public HTTP or HTTPS URL."}

    response = _tavily_client().extract(urls=url)
    results = response.get("results", [])
    if not results or not results[0].get("raw_content"):
        return {"url": url, "error": "Tavily could not extract text from this page."}

    return {"url": url, "content": results[0]["raw_content"][:6000]}


if __name__ == "__main__":
    try:
        print(web_search.invoke("what are the recent news of war ? "))
    except ToolException as error:
        raise SystemExit(str(error)) from None
