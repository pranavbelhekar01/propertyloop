"""
Session Manager for the Financial Data Chatbot.
Manages conversation memory, context, and entity tracking per session.
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import uuid


@dataclass
class Message:
    """Represents a single message in the conversation."""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionContext:
    """Tracks extracted entities and context from the conversation."""
    last_mentioned_fund: Optional[str] = None
    mentioned_funds: List[str] = field(default_factory=list)
    last_metric: Optional[str] = None
    user_name: Optional[str] = None
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    current_topic: Optional[str] = None


class SessionManager:
    """
    Manages conversation sessions with memory and context tracking.
    Each session maintains its own history and extracted entities.
    """
    
    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}
    
    def create_session(self) -> str:
        """Create a new session and return its ID."""
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = {
            'messages': [],
            'context': SessionContext(),
            'created_at': datetime.now(),
            'last_activity': datetime.now()
        }
        return session_id
    
    def get_or_create_session(self, session_id: Optional[str] = None) -> str:
        """Get existing session or create a new one."""
        if session_id and session_id in self.sessions:
            self.sessions[session_id]['last_activity'] = datetime.now()
            return session_id
        return self.create_session()
    
    def add_message(self, session_id: str, role: str, content: str, 
                   metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add a message to the session history."""
        if session_id not in self.sessions:
            session_id = self.get_or_create_session(session_id)
        
        message = Message(
            role=role,
            content=content,
            metadata=metadata or {}
        )
        self.sessions[session_id]['messages'].append(message)
        self.sessions[session_id]['last_activity'] = datetime.now()
    
    def get_messages(self, session_id: str, limit: Optional[int] = None) -> List[Message]:
        """Get messages from a session, optionally limited to recent ones."""
        if session_id not in self.sessions:
            return []
        messages = self.sessions[session_id]['messages']
        if limit:
            return messages[-limit:]
        return messages
    
    def get_context(self, session_id: str) -> SessionContext:
        """Get the context for a session."""
        if session_id not in self.sessions:
            return SessionContext()
        return self.sessions[session_id]['context']
    
    def update_context(self, session_id: str, **kwargs) -> None:
        """Update context fields for a session."""
        if session_id not in self.sessions:
            return
        
        context = self.sessions[session_id]['context']
        for key, value in kwargs.items():
            if hasattr(context, key):
                if key == 'mentioned_funds' and value:
                    # Append to list, don't replace
                    if value not in context.mentioned_funds:
                        context.mentioned_funds.append(value)
                    context.last_mentioned_fund = value
                else:
                    setattr(context, key, value)
    
    def get_conversation_context_string(self, session_id: str, max_messages: int = 15) -> str:
        """
        Build a context string for the LLM including conversation history
        and extracted entities.
        """
        if session_id not in self.sessions:
            return ""
        
        messages = self.get_messages(session_id, limit=max_messages)
        context = self.get_context(session_id)
        
        # Build conversation history
        history_parts = []
        for msg in messages:
            role_label = "User" if msg.role == "user" else "Assistant"
            history_parts.append(f"{role_label}: {msg.content}")
        
        history_str = "\n".join(history_parts) if history_parts else "No previous messages."
        
        # Build context summary
        context_parts = []
        if context.last_mentioned_fund:
            context_parts.append(f"- Last mentioned fund: {context.last_mentioned_fund}")
        if context.mentioned_funds:
            context_parts.append(f"- All mentioned funds: {', '.join(context.mentioned_funds[-5:])}")
        if context.user_name:
            context_parts.append(f"- User's name: {context.user_name}")
        if context.current_topic:
            context_parts.append(f"- Current topic: {context.current_topic}")
        
        context_str = "\n".join(context_parts) if context_parts else "No specific context tracked."
        
        return f"""=== CONVERSATION HISTORY ===
{history_str}

=== SESSION CONTEXT ===
{context_str}
=== END CONTEXT ==="""
    
    def clear_session(self, session_id: str) -> None:
        """Clear a session's history while keeping the session alive."""
        if session_id in self.sessions:
            self.sessions[session_id]['messages'] = []
            self.sessions[session_id]['context'] = SessionContext()
    
    def delete_session(self, session_id: str) -> None:
        """Delete a session entirely."""
        if session_id in self.sessions:
            del self.sessions[session_id]
