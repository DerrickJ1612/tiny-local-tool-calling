"""
Tool Registry and Implementations

This module contains all tool definitions and implementations.
Tools can be mock implementations or real integrations with external APIs.

Add new tools here by:
1. Creating a function implementation
2. Adding it to the TOOLS dictionary with description and parameters
"""

import datetime
import random


# ============================================================================
# Tool Implementations
# ============================================================================

def calculate(expression: str) -> dict:
    """
    Evaluate mathematical expression.

    WARNING: Uses eval() - in production, use ast.literal_eval or a safe math parser

    Args:
        expression: Mathematical expression to evaluate (e.g., "2 + 2", "15 * 7")

    Returns:
        Dictionary with success status and result
    """
    try:
        result = eval(expression)
        return {"success": True, "result": result, "expression": expression}
    except Exception as e:
        return {"success": False, "error": str(e)}


def get_weather(location: str) -> dict:
    """
    Get weather information (MOCK - replace with real API).

    In production, integrate with:
    - OpenWeatherMap: https://openweathermap.org/api
    - WeatherAPI: https://www.weatherapi.com/
    - NOAA API: https://www.weather.gov/documentation/services-web-api

    Args:
        location: City or location name

    Returns:
        Dictionary with weather information
    """
    conditions = ["sunny", "cloudy", "partly cloudy", "rainy", "stormy"]
    return {
        "location": location,
        "temperature": random.randint(60, 85),
        "condition": random.choice(conditions),
        "humidity": random.randint(30, 80),
        "wind_speed": random.randint(5, 20)
    }


def get_current_time(timezone: str = "UTC") -> dict:
    """
    Get current time (REAL implementation).

    Args:
        timezone: Timezone name (currently only shows local time, not timezone-aware)

    Returns:
        Dictionary with current time information
    """
    now = datetime.datetime.now()
    return {
        "timezone": timezone,
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": int(now.timestamp()),
        "day_of_week": now.strftime("%A")
    }


def search_web(query: str) -> dict:
    """
    Search web (MOCK - replace with real API).

    In production, integrate with:
    - DuckDuckGo API: https://duckduckgo.com/api
    - SerpAPI: https://serpapi.com/
    - Google Custom Search: https://developers.google.com/custom-search
    - Brave Search API: https://brave.com/search/api/

    Args:
        query: Search query string

    Returns:
        Dictionary with search results
    """
    return {
        "query": query,
        "num_results": 3,
        "results": [
            {
                "title": f"Understanding {query} - Complete Guide",
                "url": f"https://example.com/guide/{query.replace(' ', '-')}",
                "snippet": f"A comprehensive overview of {query} and its applications..."
            },
            {
                "title": f"{query} - Wikipedia",
                "url": f"https://wikipedia.org/wiki/{query.replace(' ', '_')}",
                "snippet": f"Wikipedia article about {query}..."
            },
            {
                "title": f"Latest News on {query}",
                "url": f"https://news.example.com/{query.replace(' ', '-')}",
                "snippet": f"Recent developments and news about {query}..."
            }
        ]
    }


def send_email(to: str, subject: str, body: str) -> dict:
    """
    Send email (MOCK - replace with real SMTP or email service).

    In production, integrate with:
    - Python smtplib (built-in)
    - SendGrid: https://sendgrid.com/
    - AWS SES: https://aws.amazon.com/ses/
    - Mailgun: https://www.mailgun.com/

    Args:
        to: Recipient email address
        subject: Email subject line
        body: Email body content

    Returns:
        Dictionary with send status
    """
    return {
        "success": True,
        "message_id": f"msg_{datetime.datetime.now().timestamp()}",
        "to": to,
        "subject": subject,
        "status": "sent",
        "timestamp": datetime.datetime.now().isoformat()
    }


def get_stock_price(ticker: str) -> dict:
    """
    Get stock price (MOCK - replace with real API).

    In production, integrate with:
    - Alpha Vantage: https://www.alphavantage.co/
    - Yahoo Finance API: https://pypi.org/project/yfinance/
    - IEX Cloud: https://iexcloud.io/

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL", "GOOGL")

    Returns:
        Dictionary with stock information
    """
    base_price = random.uniform(50, 500)
    change = random.uniform(-10, 10)

    return {
        "ticker": ticker.upper(),
        "price": round(base_price, 2),
        "change": round(change, 2),
        "change_percent": round((change / base_price) * 100, 2),
        "currency": "USD"
    }


def translate_text(text: str, target_language: str, source_language: str = "auto") -> dict:
    """
    Translate text (MOCK - replace with real API).

    In production, integrate with:
    - Google Cloud Translation: https://cloud.google.com/translate
    - DeepL API: https://www.deepl.com/pro-api
    - Azure Translator: https://azure.microsoft.com/en-us/services/cognitive-services/translator/

    Args:
        text: Text to translate
        target_language: Target language code (e.g., "es", "fr", "de")
        source_language: Source language code (default: "auto" for auto-detection)

    Returns:
        Dictionary with translation result
    """
    return {
        "original": text,
        "translated": f"[{target_language.upper()}] {text}",
        "source_language": source_language,
        "target_language": target_language
    }


# ============================================================================
# Tool Registry
# ============================================================================

TOOLS = {
    "calculate": {
        "description": "Perform mathematical calculations, solve arithmetic expressions, and evaluate equations",
        "function": calculate,
        "parameters": ["expression"]
    },
    "get_weather": {
        "description": "Get current weather information, temperature, and conditions for a specific city or location",
        "function": get_weather,
        "parameters": ["location"]
    },
    "get_current_time": {
        "description": "Get the current time, date, and day of the week for a specific timezone",
        "function": get_current_time,
        "parameters": ["timezone"]
    },
    "search_web": {
        "description": "Search the internet for information, articles, and resources on any topic",
        "function": search_web,
        "parameters": ["query"]
    },
    "send_email": {
        "description": "Send an email message to a recipient with a subject and message body",
        "function": send_email,
        "parameters": ["to", "subject", "body"]
    },
    "get_stock_price": {
        "description": "Get the current stock price and trading information for a company by ticker symbol",
        "function": get_stock_price,
        "parameters": ["ticker"]
    },
    "translate_text": {
        "description": "Translate text from one language to another language",
        "function": translate_text,
        "parameters": ["text", "target_language", "source_language"]
    }
}


# ============================================================================
# Helper Functions
# ============================================================================

def get_tool_function(tool_name: str):
    """
    Get the function implementation for a tool.

    Args:
        tool_name: Name of the tool

    Returns:
        Callable function or None if not found
    """
    tool = TOOLS.get(tool_name)
    return tool["function"] if tool else None


def get_tool_descriptions() -> dict:
    """
    Get all tool descriptions for embedding matching.

    Returns:
        Dictionary mapping tool names to descriptions
    """
    return {name: tool["description"] for name, tool in TOOLS.items()}


def get_tool_parameters(tool_name: str) -> list:
    """
    Get the required parameters for a tool.

    Args:
        tool_name: Name of the tool

    Returns:
        List of parameter names
    """
    tool = TOOLS.get(tool_name)
    return tool["parameters"] if tool else []


def list_available_tools() -> list:
    """
    Get a list of all available tool names.

    Returns:
        List of tool names
    """
    return list(TOOLS.keys())
