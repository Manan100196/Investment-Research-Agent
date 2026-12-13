import os
from langchain.tools import tool
from langchain_community.tools import TavilySearchResults
from langchain_community.tools.polygon.financials import PolygonFinancials
from langchain_community.utilities.polygon import PolygonAPIWrapper
from langchain_community.tools.bing_search import BingSearchResults 
from data_models.models import RagToolSchema
from langchain_pinecone import PineconeVectorStore
from utils.model_loader import ModelLoader
from utils.config_loader import load_config
from dotenv import load_dotenv
from pinecone import Pinecone
from custom_logging.logger import logger
import requests

load_dotenv()

api_wrapper = PolygonAPIWrapper()
model_loader=ModelLoader()
config = load_config()

BASE_URL = "https://api.polygon.io"
API_KEY = os.getenv("POLYGON_API_KEY")

@tool(args_schema=RagToolSchema)
def retriever_tool(question):
    """This document provides insights into long-term economic growth, GDP, inflation, interest rates, productivity, 
    and their impact on financial markets and investment returns. Use it to retrieve macroeconomic concepts and 
    understand how economic conditions influence equity valuations, fixed-income returns, and long-term investment 
    decisions."""

    logger.info(f"Retriever invoked | Query: {question}")

    try:
        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        pc = Pinecone(api_key=pinecone_api_key)

        vector_store = PineconeVectorStore(
            index=pc.Index(config["vector_db"]["index_name"]),
            embedding=model_loader.load_embeddings()
        )

        retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": config["retriever"]["top_k"],
                "score_threshold": config["retriever"]["score_threshold"]
            }
        )

        result = retriever.invoke(question)

        logger.info(f"Retriever completed | Results: {len(result)}")
        return result

    except Exception:
        logger.exception("Retriever execution failed")
        raise

tavilytool = TavilySearchResults(
    max_results=config["tools"]["tavily"]["max_results"],
    search_depth="advanced",
    include_answer=True,
    include_raw_content=True,
    )

# financials_tool = PolygonFinancials(api_wrapper=api_wrapper, description=(
#         "Fetch fundamental financial data from Polygon. "
#         "Input must be ONLY the stock ticker symbol, "
#         "for example META, AAPL, or GOOGL. "
#         "Never pass a natural language query."
#     ))

def tavily_search(query: str):
    """Search the web using Tavily for recent information."""
    logger.info(f"Tavily invoked | Query: {query}")
    try:
        result = tavilytool.invoke(query)
        logger.info("Tavily execution successful")
        return result
    except Exception:
        logger.exception("Tavily execution failed")
        raise

# def polygon_financials(query: str):
#     """Retrieve financial data using Polygon API. Input must be a ticker symbol only."""

#     ticker = query.strip().upper()

#     logger.info(f"Polygon invoked | Ticker: {ticker}")

#     try:
#         result = financials_tool.invoke(ticker)
#         logger.info("Polygon execution successful")
#         return result
#     except Exception:
#         logger.exception("Polygon execution failed")
#         raise

@tool
def get_financial_ratios(ticker: str):
    """Get financial ratios for a stock."""

    url = f"{BASE_URL}/stocks/financials/v1/ratios"
    logger.info(f"Financial ratios completed")
    response = requests.get(
        url,
        params={"ticker": ticker, "apiKey": API_KEY},
        timeout=30
    )
    

@tool
def get_stock_news(ticker: str, limit: int = 10) -> dict:
    """
    Retrieve recent financial news articles for a stock ticker.
    Returns article title, summary, publisher, publication date,
    URL and available sentiment insights.
    """
    logger.info(f"Stock news review completed")
    if not API_KEY:
        raise ValueError("POLYGON_API_KEY is missing from .env")

    url = f"{BASE_URL}/v2/reference/news"

    params = {
        "ticker": ticker.upper(),
        "limit": min(limit, 50),
        "sort": "published_utc",
        "order": "desc",
        "apiKey": API_KEY
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    articles = []

    for item in data.get("results", []):
        articles.append({
            "title": item.get("title"),
            "description": item.get("description"),
            "publisher": item.get("publisher", {}).get("name"),
            "published_date": item.get("published_utc"),
            "article_url": item.get("article_url"),
            "insights": item.get("insights", [])
        })

    return {
        "ticker": ticker.upper(),
        "total_articles": len(articles),
        "articles": articles
    }
    
