"""
Main entry point for the Financial Data Chatbot.
Provides an interactive CLI interface with rich formatting.
"""

import sys
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.text import Text
from rich.prompt import Prompt

from . import config
from .data_loader import load_all_data, get_data_summary
from .gemini_client import GeminiClient


def print_welcome(console: Console, summary: dict):
    """Print welcome message and available commands."""
    welcome_text = """# 💰 Financial Data Chatbot

Welcome! I'm your AI assistant trained on holdings and trades data.
I can answer questions about fund performance, holdings, trades, and more.

## Sample Questions You Can Ask:
- "What is the total number of holdings for Garfield fund?"
- "How many trades does MNC Investment Fund have?"
- "Which fund performed best based on yearly Profit and Loss?"
- "Give me a summary of the Heather fund"
- "What security types does Platpot hold?"

## Commands:
- Type your question and press Enter
- Type 'quit', 'exit', or 'q' to exit
- Type 'clear' to clear conversation history
- Type 'help' to see this message again
"""
    console.print(Panel(Markdown(welcome_text), border_style="cyan"))
    
    # Print data summary
    console.print(f"\n[dim]📊 Data loaded: {summary['holdings_count']} holdings, {summary['trades_count']} trades[/dim]")
    console.print(f"[dim]📁 {len(summary['all_funds'])} unique funds available[/dim]\n")


def main():
    """Main function to run the chatbot."""
    console = Console()
    
    # Print startup banner
    console.print("\n[bold cyan]Initializing Financial Data Chatbot...[/bold cyan]\n")
    
    # Check for API key
    if not config.GEMINI_API_KEY:
        console.print("[bold red]Error:[/bold red] GEMINI_API_KEY not found!")
        console.print("Please set it in your .env file:")
        console.print("  GEMINI_API_KEY=your_api_key_here")
        sys.exit(1)
    
    try:
        # Load data
        console.print("[dim]Loading data files...[/dim]")
        holdings_df, trades_df = load_all_data()
        summary = get_data_summary(holdings_df, trades_df)
        console.print("[green]✓[/green] Data loaded successfully!")
        
        # Initialize Gemini client
        console.print("[dim]Connecting to Gemini 2.5 Flash...[/dim]")
        client = GeminiClient(holdings_df, trades_df)
        console.print("[green]✓[/green] Connected to Gemini API!\n")
        
    except FileNotFoundError as e:
        console.print(f"[bold red]Error:[/bold red] Data file not found: {e}")
        console.print("Please ensure holdings.csv and trades.csv are in the project directory.")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Error during initialization:[/bold red] {e}")
        sys.exit(1)
    
    # Print welcome message
    print_welcome(console, summary)
    
    # Main chat loop
    while True:
        try:
            # Get user input
            user_input = Prompt.ask("[bold green]You[/bold green]").strip()
            
            # Handle empty input
            if not user_input:
                continue
            
            # Handle exit commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                console.print("\n[cyan]Thank you for using the Financial Data Chatbot. Goodbye! 👋[/cyan]\n")
                break
            
            # Handle clear command
            if user_input.lower() == 'clear':
                client.clear_history()
                console.print("[dim]Conversation history cleared.[/dim]\n")
                continue
            
            # Handle help command
            if user_input.lower() == 'help':
                print_welcome(console, summary)
                continue
            
            # Get response from Gemini
            console.print("[dim]Analyzing...[/dim]")
            response = client.ask(user_input)
            
            # Display response
            console.print()
            console.print(Panel(
                Markdown(response),
                title="[bold blue]Assistant[/bold blue]",
                border_style="blue"
            ))
            console.print()
            
        except KeyboardInterrupt:
            console.print("\n\n[cyan]Interrupted. Goodbye! 👋[/cyan]\n")
            break
        except Exception as e:
            console.print(f"\n[bold red]Error:[/bold red] {e}\n")
            continue


if __name__ == "__main__":
    main()
