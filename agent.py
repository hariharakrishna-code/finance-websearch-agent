import os
import json
import streamlit as st
from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.yfinance import YFinanceTools
from flask import Flask, request, jsonify

# Initialize Streamlit sidebar for API key input
st.sidebar.title("API Configuration")
api_key = st.sidebar.text_input("Enter your OpenRouter API key: ")

# Web search agent setup
web_search_agent = Agent(
    name="web search agent",
    role="search the web for the information",
    model=OpenRouter(id="gpt-4o-mini", api_key=api_key),
    tools=[DuckDuckGoTools()],
    instructions=["always include sources"],
    show_tool_calls=True,
    markdown=True
)

# Finance agent setup
finance_agent = Agent(
    name="Finance AI agent",
    model=OpenRouter(id="gpt-4o-mini", api_key=api_key),
    tools=[YFinanceTools(stock_price=True, analyst_recommendations=True, stock_fundamentals=True, company_news=True)],
    instructions=["use tables to display data"],
    show_tool_calls=True,
    markdown=True
)

multi_agent = Agent(
    team=[finance_agent, web_search_agent],
    name="multi agent",
    model=OpenRouter(id="gpt-4o-mini", api_key=api_key),
    tools=[YFinanceTools(stock_price=True, analyst_recommendations=True, stock_fundamentals=True, company_news=True)],
    instructions=["always include sources", "use tables to display data"],
    show_tool_calls=True,
    markdown=True
)

# Flask app to handle the frontend requests
app = Flask(__name__)

@app.route('/')
def index():
    return open('index.html').read()  # Serve the HTML file when accessing the root URL

@app.route('/process_question', methods=['POST'])
def process_question():
    data = json.loads(request.data)
    question = data.get("question")
    
    if question:
        # Run the multi-agent to process the question
        response = multi_agent.run(question)
        return jsonify({"response": response.content})
    return jsonify({"response": "Invalid question"})

if __name__ == '__main__':
    # Start Flask server
    app.run(debug=True, port=5000)
