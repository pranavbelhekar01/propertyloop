"""
Flask Web Application for the Financial Data Chatbot.
Uses the agentic architecture with session management and function calling.
"""

import sys
sys.path.insert(0, '.')

from flask import Flask, request, jsonify, render_template_string, session
from flask_cors import CORS
import secrets

from chatbot.data_loader import load_all_data, get_data_summary
from chatbot.agent import FinancialAgent

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
CORS(app)

# Global variables for data and agent
holdings_df = None
trades_df = None
agent = None
summary = None

def initialize():
    """Initialize data and agent."""
    global holdings_df, trades_df, agent, summary
    print("Loading data...")
    holdings_df, trades_df = load_all_data()
    summary = get_data_summary(holdings_df, trades_df)
    print(f"Loaded {summary['holdings_count']} holdings, {summary['trades_count']} trades")
    print("Initializing Financial Agent with function calling...")
    agent = FinancialAgent(holdings_df, trades_df)
    print("Ready!")

# HTML template for the chat interface
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Financial Data Chatbot</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0a0a0f;
            --bg-secondary: #12121a;
            --bg-tertiary: #1a1a25;
            --accent-primary: #6366f1;
            --accent-secondary: #8b5cf6;
            --accent-gradient: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --border-color: rgba(99, 102, 241, 0.2);
            --success: #10b981;
            --shadow-glow: 0 0 40px rgba(99, 102, 241, 0.15);
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow: hidden;
        }

        .bg-pattern {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: 
                radial-gradient(circle at 20% 20%, rgba(99, 102, 241, 0.08) 0%, transparent 50%),
                radial-gradient(circle at 80% 80%, rgba(139, 92, 246, 0.08) 0%, transparent 50%),
                radial-gradient(circle at 50% 50%, rgba(168, 85, 247, 0.05) 0%, transparent 50%);
            pointer-events: none;
            z-index: 0;
        }

        .container {
            display: flex;
            flex-direction: column;
            height: 100vh;
            max-width: 900px;
            margin: 0 auto;
            position: relative;
            z-index: 1;
        }

        .header {
            padding: 24px 24px 16px;
            text-align: center;
            border-bottom: 1px solid var(--border-color);
            background: rgba(10, 10, 15, 0.8);
            backdrop-filter: blur(20px);
        }

        .header h1 {
            font-size: 1.75rem;
            font-weight: 700;
            background: var(--accent-gradient);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
        }

        .header h1::before {
            content: '💰';
            -webkit-text-fill-color: initial;
        }

        .header p {
            color: var(--text-secondary);
            font-size: 0.875rem;
        }

        .header-badge {
            display: inline-block;
            background: rgba(16, 185, 129, 0.1);
            color: var(--success);
            font-size: 0.65rem;
            padding: 4px 8px;
            border-radius: 4px;
            margin-left: 8px;
            font-weight: 600;
            text-transform: uppercase;
        }

        .stats {
            display: flex;
            justify-content: center;
            gap: 24px;
            margin-top: 12px;
            font-size: 0.75rem;
            color: var(--text-muted);
        }

        .stat {
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .stat-value {
            color: var(--accent-primary);
            font-weight: 600;
        }

        .chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            scroll-behavior: smooth;
        }

        .chat-container::-webkit-scrollbar {
            width: 6px;
        }

        .chat-container::-webkit-scrollbar-track {
            background: transparent;
        }

        .chat-container::-webkit-scrollbar-thumb {
            background: var(--border-color);
            border-radius: 3px;
        }

        .message {
            display: flex;
            gap: 12px;
            margin-bottom: 20px;
            animation: fadeIn 0.3s ease-out;
        }

        @keyframes fadeIn {
            from {
                opacity: 0;
                transform: translateY(10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .message.user {
            flex-direction: row-reverse;
        }

        .avatar {
            width: 36px;
            height: 36px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1rem;
            flex-shrink: 0;
        }

        .message.user .avatar {
            background: var(--accent-gradient);
        }

        .message.assistant .avatar {
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
        }

        .message-content {
            max-width: 75%;
            padding: 14px 18px;
            border-radius: 16px;
            line-height: 1.6;
            font-size: 0.9375rem;
        }

        .message.user .message-content {
            background: var(--accent-gradient);
            border-bottom-right-radius: 4px;
        }

        .message.assistant .message-content {
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-bottom-left-radius: 4px;
            color: var(--text-primary);
        }

        .message-content strong {
            color: var(--accent-primary);
        }

        .message-content code {
            background: rgba(99, 102, 241, 0.2);
            padding: 2px 6px;
            border-radius: 4px;
            font-family: 'Fira Code', monospace;
            font-size: 0.85em;
        }

        .typing-indicator {
            display: flex;
            gap: 4px;
            padding: 8px 0;
        }

        .typing-indicator span {
            width: 8px;
            height: 8px;
            background: var(--accent-primary);
            border-radius: 50%;
            animation: bounce 1.4s infinite;
        }

        .typing-indicator span:nth-child(2) {
            animation-delay: 0.2s;
        }

        .typing-indicator span:nth-child(3) {
            animation-delay: 0.4s;
        }

        @keyframes bounce {
            0%, 60%, 100% {
                transform: translateY(0);
            }
            30% {
                transform: translateY(-8px);
            }
        }

        .input-area {
            padding: 20px 24px 28px;
            background: rgba(10, 10, 15, 0.9);
            backdrop-filter: blur(20px);
            border-top: 1px solid var(--border-color);
        }

        .input-wrapper {
            display: flex;
            gap: 12px;
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 8px;
            transition: all 0.3s ease;
            box-shadow: var(--shadow-glow);
        }

        .input-wrapper:focus-within {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1), var(--shadow-glow);
        }

        #userInput {
            flex: 1;
            background: transparent;
            border: none;
            outline: none;
            color: var(--text-primary);
            font-size: 0.9375rem;
            padding: 8px 12px;
            font-family: inherit;
        }

        #userInput::placeholder {
            color: var(--text-muted);
        }

        #sendBtn {
            background: var(--accent-gradient);
            border: none;
            border-radius: 12px;
            padding: 12px 20px;
            color: white;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 8px;
            transition: all 0.3s ease;
            font-size: 0.875rem;
        }

        #sendBtn:hover {
            transform: scale(1.02);
            box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4);
        }

        #sendBtn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }

        .welcome-message {
            text-align: center;
            padding: 40px 20px;
        }

        .welcome-message h2 {
            font-size: 1.5rem;
            margin-bottom: 16px;
            background: var(--accent-gradient);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .welcome-message p {
            color: var(--text-secondary);
            margin-bottom: 24px;
        }

        .suggestions {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            justify-content: center;
        }

        .suggestion {
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            padding: 10px 16px;
            border-radius: 12px;
            font-size: 0.8125rem;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .suggestion:hover {
            background: var(--bg-tertiary);
            border-color: var(--accent-primary);
            color: var(--text-primary);
            transform: translateY(-2px);
        }

        .context-indicator {
            text-align: center;
            font-size: 0.7rem;
            color: var(--text-muted);
            margin-bottom: 16px;
            padding: 8px;
            background: rgba(99, 102, 241, 0.05);
            border-radius: 8px;
        }

        @media (max-width: 640px) {
            .header h1 {
                font-size: 1.5rem;
            }
            
            .stats {
                flex-direction: column;
                gap: 8px;
            }
            
            .message-content {
                max-width: 85%;
            }
            
            .suggestions {
                flex-direction: column;
            }
        }
    </style>
</head>
<body>
    <div class="bg-pattern"></div>
    
    <div class="container">
        <header class="header">
            <h1>Financial Data Chatbot <span class="header-badge">Agentic</span></h1>
            <p>AI-powered insights with memory and function calling</p>
            <div class="stats">
                <div class="stat">
                    📊 <span class="stat-value">{{ holdings_count }}</span> Holdings
                </div>
                <div class="stat">
                    📈 <span class="stat-value">{{ trades_count }}</span> Trades
                </div>
                <div class="stat">
                    🏦 <span class="stat-value">{{ funds_count }}</span> Funds
                </div>
            </div>
        </header>
        
        <div class="chat-container" id="chatContainer">
            <div class="welcome-message">
                <h2>👋 Hi there!</h2>
                <p>I'm your financial data assistant. I remember our conversation and can answer complex questions. Try these:</p>
                <div class="suggestions">
                    <button class="suggestion" onclick="askSuggestion(this)">My name is Alex. How many holdings does Garfield have?</button>
                    <button class="suggestion" onclick="askSuggestion(this)">Compare Garfield fund to Heather fund</button>
                    <button class="suggestion" onclick="askSuggestion(this)">Which fund performed best this year?</button>
                    <button class="suggestion" onclick="askSuggestion(this)">Tell me about the top performer</button>
                </div>
            </div>
        </div>
        
        <div class="input-area">
            <div class="input-wrapper">
                <input type="text" id="userInput" placeholder="Ask anything about your financial data..." autocomplete="off">
                <button id="sendBtn" onclick="sendMessage()">
                    Send
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M22 2L11 13M22 2L15 22L11 13M22 2L2 9L11 13" />
                    </svg>
                </button>
            </div>
        </div>
    </div>

    <script>
        const chatContainer = document.getElementById('chatContainer');
        const userInput = document.getElementById('userInput');
        const sendBtn = document.getElementById('sendBtn');
        let isFirstMessage = true;
        let sessionId = null;

        function formatResponse(text) {
            // Convert markdown-like formatting to HTML
            return text
                .replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>')
                .replace(/\\n/g, '<br>')
                .replace(/`(.+?)`/g, '<code>$1</code>');
        }

        function addMessage(content, isUser) {
            if (isFirstMessage) {
                chatContainer.innerHTML = '';
                isFirstMessage = false;
            }

            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${isUser ? 'user' : 'assistant'}`;
            
            const avatar = document.createElement('div');
            avatar.className = 'avatar';
            avatar.textContent = isUser ? '👤' : '🤖';
            
            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            contentDiv.innerHTML = isUser ? content : formatResponse(content);
            
            messageDiv.appendChild(avatar);
            messageDiv.appendChild(contentDiv);
            chatContainer.appendChild(messageDiv);
            
            chatContainer.scrollTop = chatContainer.scrollHeight;
            
            return messageDiv;
        }

        function addTypingIndicator() {
            const messageDiv = document.createElement('div');
            messageDiv.className = 'message assistant';
            messageDiv.id = 'typingIndicator';
            
            const avatar = document.createElement('div');
            avatar.className = 'avatar';
            avatar.textContent = '🤖';
            
            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            contentDiv.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';
            
            messageDiv.appendChild(avatar);
            messageDiv.appendChild(contentDiv);
            chatContainer.appendChild(messageDiv);
            
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }

        function removeTypingIndicator() {
            const indicator = document.getElementById('typingIndicator');
            if (indicator) indicator.remove();
        }

        async function sendMessage() {
            const message = userInput.value.trim();
            if (!message) return;

            userInput.value = '';
            sendBtn.disabled = true;
            
            addMessage(message, true);
            addTypingIndicator();

            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ 
                        message,
                        session_id: sessionId 
                    })
                });
                
                const data = await response.json();
                removeTypingIndicator();
                
                if (data.error) {
                    addMessage('Sorry, an error occurred. Please try again.', false);
                } else {
                    sessionId = data.session_id;
                    addMessage(data.response, false);
                }
            } catch (error) {
                removeTypingIndicator();
                addMessage('Sorry, an error occurred. Please try again.', false);
            }

            sendBtn.disabled = false;
            userInput.focus();
        }

        function askSuggestion(button) {
            userInput.value = button.textContent;
            sendMessage();
        }

        userInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        userInput.focus();
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    """Render the chat interface."""
    return render_template_string(
        HTML_TEMPLATE, 
        holdings_count=summary['holdings_count'],
        trades_count=summary['trades_count'],
        funds_count=len(summary['all_funds'])
    )

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages with session tracking."""
    try:
        data = request.get_json()
        message = data.get('message', '').strip()
        session_id = data.get('session_id')
        
        if not message:
            return jsonify({'error': 'No message provided'}), 400
        
        # Use the agent to process the message
        response, session_id = agent.ask(message, session_id)
        
        return jsonify({
            'response': response,
            'session_id': session_id
        })
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear', methods=['POST'])
def clear_session():
    """Clear the current session."""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        if session_id:
            agent.clear_session(session_id)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/context', methods=['POST'])
def get_context():
    """Get current session context (for debugging)."""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        if session_id:
            context = agent.get_session_context(session_id)
            return jsonify(context)
        return jsonify({})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/summary', methods=['GET'])
def get_summary():
    """Get data summary."""
    return jsonify(summary)

if __name__ == '__main__':
    initialize()
    print("\n" + "=" * 50)
    print("  Financial Data Chatbot - Agentic Version")
    print("  Features: Session Memory, Function Calling, ReAct")
    print("  Open: http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
