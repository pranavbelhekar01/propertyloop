"""
Test script for the Financial Data Chatbot.
Runs a series of test queries to verify functionality.
"""

import sys
sys.path.insert(0, '.')

from chatbot.data_loader import load_all_data, get_data_summary
from chatbot.gemini_client import GeminiClient
from chatbot.query_handler import QueryHandler


def run_tests():
    """Run test queries to verify chatbot functionality."""
    print("=" * 60)
    print("FINANCIAL DATA CHATBOT - TEST SUITE")
    print("=" * 60)
    
    # Load data
    print("\n[1] Loading data...")
    holdings_df, trades_df = load_all_data()
    summary = get_data_summary(holdings_df, trades_df)
    print(f"   ✓ Loaded {summary['holdings_count']} holdings, {summary['trades_count']} trades")
    print(f"   ✓ Found {len(summary['all_funds'])} unique funds")
    
    # Initialize client
    print("\n[2] Initializing Gemini client...")
    client = GeminiClient(holdings_df, trades_df)
    print("   ✓ Connected to Gemini 2.5 Flash API")
    
    # Test queries
    test_queries = [
        ("Holdings count for Garfield", "What is the total number of holdings for Garfield fund?"),
        ("Trades count for MNC", "What is the total number of trades for MNC Investment Fund?"),
        ("Best performing fund", "Which fund performed best based on yearly Profit and Loss?"),
        ("Out of scope query", "What is the weather today?"),
        ("Non-existent fund", "What are the holdings in XYZ Fake Fund?"),
    ]
    
    print("\n[3] Running test queries...")
    print("-" * 60)
    
    for i, (test_name, query) in enumerate(test_queries, 1):
        print(f"\nTest {i}: {test_name}")
        print(f"Query: \"{query}\"")
        print("-" * 40)
        response = client.ask(query)
        print(f"Response:\n{response}")
        print("-" * 60)
    
    print("\n" + "=" * 60)
    print("TEST SUITE COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
