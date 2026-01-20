"""
Agentic Orchestrator for the Financial Data Chatbot.
Implements ReAct-style reasoning with function calling for robust conversations.
"""

import re
import json
import time
from google import genai
from google.genai import types
import pandas as pd
from typing import Optional, Dict, Any, List, Tuple
from . import config
from .tools import DataTools, ToolResult
from .session_manager import SessionManager
from .data_loader import get_data_context


class FinancialAgent:
    """
    ReAct-style agent that thinks, acts, observes, and responds.
    Uses function calling for reliable data queries.
    """
    
    def __init__(self, holdings_df: pd.DataFrame, trades_df: pd.DataFrame):
        """Initialize the agent with data and tools."""
        if not config.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY not found. Please set it in your .env file.")
        
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.holdings_df = holdings_df
        self.trades_df = trades_df
        self.tools = DataTools(holdings_df, trades_df)
        self.session_manager = SessionManager()
        self.data_context = get_data_context(holdings_df, trades_df)
    
    def _get_agent_prompt(self) -> str:
        """Get the system prompt for the reasoning agent."""
        return f"""You are a helpful and friendly financial data assistant. You have access to holdings and trades data for various investment funds.

## Your Personality
- Be conversational, warm, and professional
- Use natural language, not robotic responses
- Remember context from the conversation
- If the user mentions something personal (like their name), acknowledge it

## Available Data
You have access to data about investment funds including:
- Holdings: securities held by each fund, quantities, prices, market values, P&L metrics
- Trades: trading activity including buys, sells, quantities, counterparties

## Available Tools
You can call these tools to get accurate data:

{self.tools.get_tools_description()}

## How to Respond

1. **Understand the Intent**: Figure out what the user is really asking for
2. **Check Context**: Look at conversation history for context (e.g., if they say "its trades", figure out which fund they mean)
3. **Call Tools**: If you need data, use the appropriate tool
4. **Respond Naturally**: Give a helpful, conversational response

## Tool Calling Format
When you need to call a tool, use this exact format:
<tool_call>
{{"tool": "tool_name", "parameters": {{"param1": "value1"}}}}
</tool_call>

You can call multiple tools if needed. After each tool call, I will provide the result.

## Important Rules
1. ONLY use data from tool results - never make up numbers
2. If a fund doesn't exist, say so clearly
3. If you can't answer from the data, respond: "I don't have that information in my data."
4. For out-of-scope questions (weather, news, etc.), politely explain you can only help with financial data
5. Always resolve pronouns (it, its, that, this) using conversation context

## Data Summary
{self.data_context}
"""

    def _get_response_prompt(self) -> str:
        """Get the prompt for generating final responses."""
        return """You are a friendly financial assistant. Based on the tool results and conversation context, provide a natural, helpful response.

## Guidelines
- Be conversational and warm, like chatting with a knowledgeable colleague
- Present numbers clearly with proper formatting (use commas, currency symbols)
- If comparing funds, highlight the key differences
- If the user asked about something personal (their name, preferences), acknowledge it naturally
- Keep responses concise but complete

## Do NOT
- Make up data not in the tool results
- Be robotic or overly formal
- Ignore the conversation context
"""

    def _generate_content_with_retry(self, model: str, contents: str, config: types.GenerateContentConfig, retries: int = 3):
        """Generate content with retry logic for 503 errors."""
        base_delay = 2
        last_error = None
        
        for attempt in range(retries):
            try:
                return self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config
                )
            except Exception as e:
                last_error = e
                error_str = str(e)
                # Check for 503 or "overloaded"
                if "503" in error_str or "overloaded" in error_str.lower():
                    if attempt < retries - 1:
                        sleep_time = base_delay * (2 ** attempt)
                        print(f"Model overloaded (Attempt {attempt+1}/{retries}). Retrying in {sleep_time}s...")
                        time.sleep(sleep_time)
                        continue
                # If not transient or retries exhausted, re-raise
                raise e
        return None

    def _extract_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Extract tool calls from the agent's response."""
        tool_calls = []
        pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
        matches = re.findall(pattern, text, re.DOTALL)
        
        for match in matches:
            try:
                tool_call = json.loads(match)
                if 'tool' in tool_call:
                    tool_calls.append(tool_call)
            except json.JSONDecodeError:
                continue
        
        return tool_calls
    
    def _extract_entities(self, text: str, session_id: str) -> None:
        """Extract and update session context with mentioned entities."""
        text_lower = text.lower()
        
        # Extract fund names
        for fund in self.tools.all_funds:
            if fund.lower() in text_lower:
                self.session_manager.update_context(session_id, mentioned_funds=fund)
        
        # Extract user name patterns
        name_patterns = [
            r"my name is (\w+)",
            r"i'm (\w+)",
            r"i am (\w+)",
            r"call me (\w+)"
        ]
        for pattern in name_patterns:
            match = re.search(pattern, text_lower)
            if match:
                self.session_manager.update_context(session_id, user_name=match.group(1).title())
                break
    
    def _resolve_context(self, user_query: str, session_id: str) -> str:
        """Resolve pronouns and context references in the query."""
        context = self.session_manager.get_context(session_id)
        query_lower = user_query.lower()
        
        # Check for pronouns that need resolution
        pronouns = ['it', 'its', 'that', 'this', 'the fund', 'that fund', 'this fund']
        needs_resolution = any(p in query_lower for p in pronouns)
        
        if needs_resolution and context.last_mentioned_fund:
            # Add context hint to the query
            return f"{user_query} [Context: The user is likely referring to {context.last_mentioned_fund}]"
        
        return user_query
    
    def ask(self, user_query: str, session_id: Optional[str] = None) -> Tuple[str, str]:
        """
        Process a user query and return a response.
        
        Args:
            user_query: The user's message
            session_id: Session ID for context (creates new if None)
            
        Returns:
            Tuple of (response, session_id)
        """
        # Get or create session
        session_id = self.session_manager.get_or_create_session(session_id)
        
        # Extract entities from user query
        self._extract_entities(user_query, session_id)
        
        # Add user message to history
        self.session_manager.add_message(session_id, 'user', user_query)
        
        # Resolve context references
        resolved_query = self._resolve_context(user_query, session_id)
        
        # Get conversation context
        conversation_context = self.session_manager.get_conversation_context_string(session_id)
        
        # Check for out-of-scope queries first
        if self._is_out_of_scope(user_query):
            response = self._handle_out_of_scope(user_query, session_id)
            self.session_manager.add_message(session_id, 'assistant', response)
            return response, session_id
        
        # Handle simple conversational queries that don't need tools
        simple_response = self._handle_simple_query(user_query, session_id)
        if simple_response:
            self.session_manager.add_message(session_id, 'assistant', simple_response)
            return simple_response, session_id
        
        # Build the reasoning prompt
        reasoning_prompt = f"""{self._get_agent_prompt()}

{conversation_context}

Current User Message: {resolved_query}

Think step by step:
1. What is the user asking for?
2. What context from the conversation is relevant?
3. What tool(s) do I need to call?
4. Call the necessary tool(s) and respond.

If you need to call a tool, use the <tool_call> format. If you can answer directly from context, just respond naturally."""

        try:
            # First LLM call: Reasoning and tool selection
            reasoning_response = self._generate_content_with_retry(
                model=config.MODEL_NAME,
                contents=reasoning_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=2048,
                )
            )
            
            if not reasoning_response or not reasoning_response.text:
                response = "I'm having trouble processing that. Could you rephrase your question?"
                self.session_manager.add_message(session_id, 'assistant', response)
                return response, session_id
            
            reasoning_text = reasoning_response.text
            
            # Extract and execute tool calls
            tool_calls = self._extract_tool_calls(reasoning_text)
            tool_results = []
            
            for tool_call in tool_calls:
                tool_name = tool_call.get('tool')
                parameters = tool_call.get('parameters', {})
                result = self.tools.execute_tool(tool_name, parameters)
                tool_results.append({
                    'tool': tool_name,
                    'parameters': parameters,
                    'result': result
                })
                
                # Update context with mentioned funds from tool results
                if result.success and result.data:
                    if 'fund' in result.data:
                        self.session_manager.update_context(session_id, mentioned_funds=result.data['fund'])
            
            # Generate final response
            if tool_results:
                # Second LLM call: Generate response from tool results
                response = self._generate_response(user_query, tool_results, conversation_context, session_id)
            else:
                # No tools needed, clean up the reasoning response
                response = self._clean_response(reasoning_text)
            
            # Add response to history
            self.session_manager.add_message(session_id, 'assistant', response)
            
            return response, session_id
            
        except Exception as e:
            print(f"Error in agent: {e}")
            response = f"I encountered an issue while processing your request. Please try again."
            self.session_manager.add_message(session_id, 'assistant', response)
            return response, session_id
    
    def _generate_response(self, user_query: str, tool_results: List[Dict], 
                          conversation_context: str, session_id: str) -> str:
        """Generate a natural response from tool results."""
        # Format tool results
        results_text = []
        for tr in tool_results:
            result = tr['result']
            if result.success:
                results_text.append(f"Tool: {tr['tool']}\nResult: {result.message}\nData: {json.dumps(result.data, default=str)}")
            else:
                results_text.append(f"Tool: {tr['tool']}\nError: {result.error}")
        
        results_str = "\n\n".join(results_text)
        context = self.session_manager.get_context(session_id)
        
        response_prompt = f"""{self._get_response_prompt()}

## Conversation Context
{conversation_context}

## User's Question
{user_query}

## Tool Results
{results_str}

## Additional Context
- User's name: {context.user_name or 'Unknown'}
- Last discussed fund: {context.last_mentioned_fund or 'None'}

Now provide a natural, helpful response based on the tool results. Be conversational and format numbers nicely."""

        try:
            response = self._generate_content_with_retry(
                model=config.MODEL_NAME,
                contents=response_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.5,
                    max_output_tokens=1024,
                )
            )
            
            if response and response.text:
                return self._clean_response(response.text)
            
        except Exception as e:
            print(f"Error generating response: {e}")
        
        # Fallback: use tool message directly
        if tool_results and tool_results[0]['result'].success:
            return tool_results[0]['result'].message
        
        return "I found the information but had trouble formatting the response. Please try again."
    
    def _clean_response(self, text: str) -> str:
        """Clean up the response by removing tool call artifacts."""
        # Remove tool call blocks
        text = re.sub(r'<tool_call>.*?</tool_call>', '', text, flags=re.DOTALL)
        # Remove thinking artifacts
        text = re.sub(r'(Think step by step:|Step \d+:|1\.|2\.|3\.)\s*', '', text)
        # Clean up extra whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()
    
    def _is_out_of_scope(self, query: str) -> bool:
        """Check if query is out of scope for financial data."""
        out_of_scope_patterns = [
            r'\bweather\b', r'\bnews\b', r'\bsports\b', r'\bmovie\b',
            r'\brecipe\b', r'\bmusic\b', r'\bgame\b', r'\bjoke\b',
            r'\bpoem\b', r'\bstory\b', r'\bwrite me\b', r'\bcreate a\b'
        ]
        query_lower = query.lower()
        return any(re.search(p, query_lower) for p in out_of_scope_patterns)
    
    def _handle_out_of_scope(self, query: str, session_id: str) -> str:
        """Handle out-of-scope queries gracefully."""
        context = self.session_manager.get_context(session_id)
        name = context.user_name
        
        if name:
            return f"Hey {name}! I appreciate the question, but I'm specialized in financial data analysis. I can help you with questions about fund holdings, trades, performance, and comparisons. What would you like to know about your investment data?"
        else:
            return "I'm your financial data assistant, so I can only help with questions about fund holdings, trades, and performance. Is there something about your investment data I can help you explore?"
    
    def _handle_simple_query(self, query: str, session_id: str) -> Optional[str]:
        """Handle simple conversational queries that don't need tools."""
        query_lower = query.lower().strip()
        context = self.session_manager.get_context(session_id)
        
        # Handle identity questions
        identity_patterns = [
            'what is my name', 'who am i', 'my name', 'do you know my name',
            'remember my name', 'tell me my name', 'what\'s my name'
        ]
        
        if any(p in query_lower for p in identity_patterns):
            if context.user_name:
                return f"Of course I remember! You're {context.user_name}. How can I help you with your financial data today?"
            else:
                return "I don't think you've told me your name yet. Feel free to introduce yourself!"
        
        # Handle greetings with context
        greetings = ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening']
        if any(query_lower.startswith(g) for g in greetings):
            name = context.user_name
            if name:
                return f"Hi {name}! Great to chat with you. How can I help you with your financial data today?"
            else:
                return "Hello! I'm your financial data assistant. I can help you with information about fund holdings, trades, and performance. What would you like to know?"
        
        # Handle thanks
        thanks_patterns = ['thank', 'thanks', 'appreciate']
        if any(p in query_lower for p in thanks_patterns):
            name = context.user_name
            if name:
                return f"You're welcome, {name}! Let me know if you have any other questions about your financial data."
            else:
                return "You're welcome! Feel free to ask if you have more questions about your financial data."
        
        return None  # Not a simple query, proceed with normal processing
    
    def clear_session(self, session_id: str) -> None:
        """Clear a session's history."""
        self.session_manager.clear_session(session_id)
    
    def get_session_context(self, session_id: str) -> Dict[str, Any]:
        """Get the current session context for debugging."""
        context = self.session_manager.get_context(session_id)
        return {
            'last_mentioned_fund': context.last_mentioned_fund,
            'mentioned_funds': context.mentioned_funds,
            'user_name': context.user_name,
            'current_topic': context.current_topic
        }
