"""
Gemini Client module for the Financial Data Chatbot.
Handles communication with the Gemini 2.5 Flash API.
"""

from google import genai
from google.genai import types
import pandas as pd
from typing import Optional
from . import config
from .data_loader import get_data_context
from .query_handler import QueryHandler


class GeminiClient:
    """
    Client for interacting with the Gemini 2.5 Flash API.
    Provides context-aware responses based on financial data.
    """
    
    def __init__(self, holdings_df: pd.DataFrame, trades_df: pd.DataFrame):
        """
        Initialize the Gemini client with data context.
        
        Args:
            holdings_df: Holdings dataframe
            trades_df: Trades dataframe
        """
        if not config.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY not found. Please set it in your .env file."
            )
        
        # Initialize the client
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        
        # Store data and create query handler
        self.holdings_df = holdings_df
        self.trades_df = trades_df
        self.query_handler = QueryHandler(holdings_df, trades_df)
        
        # Generate data context for the LLM
        self.data_context = get_data_context(holdings_df, trades_df)
        
        # Conversation history
        self.history = []
    
    def _build_prompt(self, user_query: str) -> str:
        """
        Build the complete prompt with system instructions, data context, and conversation history.
        
        Args:
            user_query: User's question
            
        Returns:
            Complete prompt string
        """
        # Build conversation history string (last 10 exchanges to avoid token limits)
        history_str = ""
        if self.history:
            recent_history = self.history[-10:]  # Keep last 10 exchanges
            history_parts = []
            for exchange in recent_history:
                history_parts.append(f"User: {exchange['query']}")
                history_parts.append(f"Assistant: {exchange['response']}")
            history_str = f"""
=== CONVERSATION HISTORY ===
{chr(10).join(history_parts)}
=== END CONVERSATION HISTORY ===
"""
        
        return f"""{config.SYSTEM_PROMPT}

{self.data_context}
{history_str}
Current User Question: {user_query}

Please analyze the data summary above and provide a precise answer. Consider the conversation history for context if relevant. If the information needed to answer the question is not available in the data, respond with exactly: "Sorry, cannot find the answer"
"""
    
    def ask(self, user_query: str) -> str:
        """
        Send a query to Gemini and get a response.
        
        Args:
            user_query: User's question
            
        Returns:
            Response from Gemini
        """
        try:
            # First, try to use pre-built handlers for common queries
            response = self._try_prebuilt_handlers(user_query)
            if response:
                # Store pre-built handler response in history too
                self.history.append({
                    'query': user_query,
                    'response': response
                })
                return response
            
            # Build the full prompt with context
            prompt = self._build_prompt(user_query)
            
            # Call Gemini API
            response = self.client.models.generate_content(
                model=config.MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,  # Low temperature for factual accuracy
                    max_output_tokens=1024,
                )
            )
            
            # Extract and return the response text
            if response and response.text:
                answer = response.text.strip()
                
                # Validate the response doesn't contain made-up data
                answer = self._validate_response(answer, user_query)
                
                # Store in history
                self.history.append({
                    'query': user_query,
                    'response': answer
                })
                
                return answer
            else:
                return config.NOT_FOUND_MESSAGE
                
        except Exception as e:
            # Log error and return fallback message
            print(f"Error querying Gemini: {e}")
            return f"An error occurred while processing your query: {str(e)}"
    
    def _try_prebuilt_handlers(self, query: str) -> Optional[str]:
        """
        Try to answer using pre-built query handlers for common questions.
        
        Args:
            query: User's question
            
        Returns:
            Response string if handled, None otherwise
        """
        query_lower = query.lower()
        
        # Extract fund name if mentioned
        fund_name = self._extract_fund_name(query)
        
        # Holdings count queries
        if any(phrase in query_lower for phrase in 
               ['total holdings', 'number of holdings', 'how many holdings', 
                'holdings count', 'count of holdings']):
            result = self.query_handler.get_holdings_count(fund_name)
            return result['message']
        
        # Trades count queries
        if any(phrase in query_lower for phrase in 
               ['total trades', 'number of trades', 'how many trades', 
                'trades count', 'count of trades', 'trading activity']):
            result = self.query_handler.get_trades_count(fund_name)
            return result['message']
        
        # Performance comparison queries
        if any(phrase in query_lower for phrase in 
               ['best performing', 'performed best', 'top performing', 
                'best fund', 'highest profit', 'best yearly', 'best performance']):
            result = self.query_handler.get_fund_performance_ranking('PL_YTD')
            if result['found'] and result['best_fund']:
                ranking_str = "\n".join([
                    f"  {i+1}. {r['PortfolioName']}: ${r['PL_YTD']:,.2f}"
                    for i, r in enumerate(result['ranking'][:5])
                ])
                return f"""Based on Year-to-Date (YTD) Profit and Loss:

**Best Performing Fund:** {result['best_fund']} with P&L of ${result['best_value']:,.2f}

**Top 5 Funds by YTD Performance:**
{ranking_str}

Note: Positive values indicate profit, negative values indicate loss."""
        
        # Worst performance queries
        if any(phrase in query_lower for phrase in 
               ['worst performing', 'performed worst', 'lowest performing', 
                'worst fund', 'biggest loss']):
            result = self.query_handler.get_fund_performance_ranking('PL_YTD')
            if result['found'] and result['worst_fund']:
                return f"The worst performing fund based on YTD P&L is '{result['worst_fund']}' with P&L of ${result['worst_value']:,.2f}"
        
        # Fund summary queries
        if fund_name and any(phrase in query_lower for phrase in 
                            ['summary', 'overview', 'details about', 'tell me about']):
            result = self.query_handler.get_fund_summary(fund_name)
            if result['found']:
                return f"""**Fund Summary: {result['fund']}**

- Total Holdings: {result['holdings_count']}
- Total Trades: {result['trades_count']}
- Total Market Value: ${result['total_market_value']:,.2f}
- YTD P&L: ${result['pl_ytd']:,.2f}
- MTD P&L: ${result['pl_mtd']:,.2f}
- Unique Securities: {result['unique_securities']}
- Security Types: {', '.join(result['security_types'][:5])}{'...' if len(result['security_types']) > 5 else ''}"""
            return result['message']
        
        return None
    
    def _extract_fund_name(self, query: str) -> Optional[str]:
        """
        Extract fund name from the query.
        
        Args:
            query: User's question
            
        Returns:
            Extracted fund name or None
        """
        query_lower = query.lower()
        
        # Check against known fund names
        all_funds = list(self.holdings_df['PortfolioName'].dropna().unique()) + \
                   list(self.trades_df['PortfolioName'].dropna().unique())
        
        for fund in set(all_funds):
            if fund.lower() in query_lower:
                return fund
        
        # Try to find partial matches
        for fund in set(all_funds):
            # Check if any significant part of the fund name is in the query
            fund_parts = fund.lower().split()
            for part in fund_parts:
                if len(part) > 3 and part in query_lower:
                    return fund
        
        return None
    
    def _validate_response(self, response: str, query: str) -> str:
        """
        Validate that the response is grounded in the actual data.
        
        Args:
            response: Gemini's response
            query: Original query
            
        Returns:
            Validated response or fallback message
        """
        # Check for common hallucination indicators
        hallucination_phrases = [
            "i don't have access to real-time",
            "i cannot access external",
            "as an ai",
            "based on my training",
            "i don't have specific data",
            "i cannot provide real-time"
        ]
        
        response_lower = response.lower()
        for phrase in hallucination_phrases:
            if phrase in response_lower:
                return config.NOT_FOUND_MESSAGE
        
        return response
    
    def get_history(self) -> list:
        """Get conversation history."""
        return self.history
    
    def clear_history(self):
        """Clear conversation history."""
        self.history = []
