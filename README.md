# Financial Data Chatbot (Agentic AI)

> **Note to Reviewers**: This project serves as a submission for the Agentic Coding Technical Assessment. The focus is on demonstrating architectural decisions, agentic patterns (ReAct), and optimization strategies for financial data interaction.

## Project Overview

This is an intelligent, agentic chatbot designed to answer natural language questions about financial holdings and trades. Unlike simple RAG (Retrieval-Augmented Generation) systems that might hallucinate numbers, this system uses a **ReAct (Reason + Act)** pattern to deterministically query structured data via defined tools, ensuring 100% accuracy for financial metrics.

### Key Capabilities
- **Holdings Analysis**: "How many holdings does the Garfield fund have?"
- **Trade History**: "Show me the last 5 trades for Heather."
- **Comparative Analysis**: "Compare the P&L of Garfield and Heather."
- **Context Awareness**: "What about **its** performance?" (automating pronoun resolution).
- **Session Memory**: Remembers user name and context across the conversation.

---

## Technical Architecture

### Tech Stack
- **Backend**: Python 3.x, Flask (Lightweight API)
- **AI/Agent**: Google Gemini Flash 2.0 (via `google-genai` SDK)
- **Data Engine**: Pandas (In-memory acceleration)
- **Frontend**: Vanilla HTML/JS (Zero-build latency, instant interaction)

### Agentic Design Pattern: ReAct
The core of the system is the `FinancialAgent` class (`chatbot/agent.py`), which implements a **Reasoning Loop**:

1. **User Input**: "How many holdings does Garfield have?"
2. **Context Enrichment**: The system resolves pronouns ("it", "that fund") using session history.
3. **Thought (Reasoning)**: The LLM analyzes the query and decides *which* tool to call.
   > *Thought: The user is asking for holding count. I should use the `get_holdings` tool for 'Garfield'.*
4. **Action (Tool Execution)**: Python function `get_holdings(fund="Garfield")` is executed.
5. **Observation**: The tool returns structured JSON data (e.g., `{"count": 221, "pnl": -168551...}`).
6. **Response**: The LLM synthesizes the JSON into a natural language answer.

---

## Optimization Strategies

### 1. Data Engine: Pandas vs. Vector DB
**Decision**: Chosen **Pandas (In-Memory)** over a Vector Database (like Chroma/Pinecone).

**Why?**
- **Precision**: Financial queries ("What is the exact P&L?") require *exact* aggregation, not semantic similarity. Vector DBs are probabilistic and can fail at math.
- **Speed**: For datasets under millions of rows, in-memory Pandas filtering/aggregation is orders of magnitude faster (microseconds) than network-bound vector search.
- **Complex Aggregation**: Questions like "Compare the average price of X vs Y" are native to DataFrames but complex/impossible for semantic search.

### 2. Contextual Query Handling
To reduce LLM latency and cost, the system employs a hybrid query pipeline:
- **Simple Queries**: "Hi", "Thanks", "What is my name?" are intercepted by a heuristic handler (`_handle_simple_query`). This **bypasses the LLM entirely**, providing instant (<10ms) responses.
- **Complex Queries**: Only data-centric questions trigger the full ReAct loop.

### 3. Client-Side Rendering
- **Zero-Build**: The frontend is raw HTML/CSS/JS. No Webpack/Vite overhead.
- **Regex Optimization**: Markdown parsing is handled client-side via optimized Regex, reducing server load and ensuring secure HTML rendering.

### 4. API Reliability (Robustness)
- **Exponential Backoff**: Implemented smart retry logic for Gemini API calls to gracefully handle `503 Service Unavailable` or "Model Overloaded" errors, ensuring user experience isn't interrupted by transient API issues.

---

## Workflows

### System Workflow
<img width="867" height="895" alt="image" src="https://github.com/user-attachments/assets/2c0028c5-67a4-4964-9739-2bddc6ea40b3" />

### Data Loading Workflow
1. **Startup**: `data_loader.py` reads CSVs (`holdings.csv`, `trades.csv`) once.
2. **Preprocessing**: Dates are parsed, numeric columns cleaned and cast to appropriate types.
3. **Indexing**: Unique fund lists are cached to speed up entity extraction.

---

## Installation & Usage

1. **Prerequisites**
   - Python 3.8+
   - Google Gemini API Key

2. **Setup**
   ```bash
   # Clone repository (if applicable)
   git clone <repo-url>
   cd propertyloop

   # Create virtual environment
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # source .venv/bin/activate  # Mac/Linux

   # Install dependencies
   pip install -r requirements.txt
   ```

3. **Configure**
   Create a `.env` file:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

4. **Run**
   ```bash
   python app.py
   ```
   Open `http://localhost:5000` in your browser.

---

## File Structure
- `app.py`: Flask entry point & API routes.
- `chatbot/agent.py`: Brain of the system (ReAct logic).
- `chatbot/tools.py`: Deterministic data retrieval functions.
- `chatbot/session_manager.py`: Conversation state handling.
