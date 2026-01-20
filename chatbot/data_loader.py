"""
Data Loader module for the Financial Data Chatbot.
Handles loading, preprocessing, and summarizing CSV data.
"""

import pandas as pd
from typing import Tuple, Dict, Any
from . import config


def load_holdings() -> pd.DataFrame:
    """
    Load and preprocess holdings data from CSV.
    
    Returns:
        pd.DataFrame: Preprocessed holdings data
    """
    df = pd.read_csv(config.HOLDINGS_FILE)
    
    # Clean NULL string values
    df = df.replace('NULL', pd.NA)
    
    # Convert numeric columns
    numeric_cols = ['StartQty', 'Qty', 'StartPrice', 'Price', 'StartFXRate', 'FXRate',
                    'MV_Local', 'MV_Base', 'PL_DTD', 'PL_QTD', 'PL_MTD', 'PL_YTD']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df


def load_trades() -> pd.DataFrame:
    """
    Load and preprocess trades data from CSV.
    
    Returns:
        pd.DataFrame: Preprocessed trades data
    """
    df = pd.read_csv(config.TRADES_FILE)
    
    # Clean NULL string values
    df = df.replace('NULL', pd.NA)
    
    # Convert numeric columns
    numeric_cols = ['Quantity', 'Price', 'Principal', 'Interest', 'TotalCash',
                    'AllocationQTY', 'AllocationPrincipal', 'AllocationInterest',
                    'AllocationFees', 'AllocationCash']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df


def load_all_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load both holdings and trades data.
    
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Holdings and trades dataframes
    """
    return load_holdings(), load_trades()


def get_data_summary(holdings_df: pd.DataFrame, trades_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate summary statistics for the datasets.
    
    Args:
        holdings_df: Holdings dataframe
        trades_df: Trades dataframe
        
    Returns:
        Dict containing summary statistics
    """
    # Get unique fund names from both datasets
    holdings_funds = holdings_df['PortfolioName'].dropna().unique().tolist() if 'PortfolioName' in holdings_df.columns else []
    trades_funds = trades_df['PortfolioName'].dropna().unique().tolist() if 'PortfolioName' in trades_df.columns else []
    
    # Get security types
    holdings_security_types = holdings_df['SecurityTypeName'].dropna().unique().tolist() if 'SecurityTypeName' in holdings_df.columns else []
    trades_security_types = trades_df['SecurityType'].dropna().unique().tolist() if 'SecurityType' in trades_df.columns else []
    
    # Get trade types
    trade_types = trades_df['TradeTypeName'].dropna().unique().tolist() if 'TradeTypeName' in trades_df.columns else []
    
    return {
        'holdings_count': len(holdings_df),
        'trades_count': len(trades_df),
        'holdings_funds': holdings_funds,
        'trades_funds': trades_funds,
        'all_funds': list(set(holdings_funds + trades_funds)),
        'holdings_security_types': holdings_security_types,
        'trades_security_types': trades_security_types,
        'trade_types': trade_types
    }


def get_data_context(holdings_df: pd.DataFrame, trades_df: pd.DataFrame) -> str:
    """
    Generate a context string with data summaries for the LLM.
    
    Args:
        holdings_df: Holdings dataframe
        trades_df: Trades dataframe
        
    Returns:
        str: Context string for the LLM
    """
    summary = get_data_summary(holdings_df, trades_df)
    
    # Calculate fund-level YTD P&L for holdings
    fund_pl_ytd = holdings_df.groupby('PortfolioName')['PL_YTD'].sum().reset_index()
    fund_pl_ytd = fund_pl_ytd.sort_values('PL_YTD', ascending=False)
    
    # Count holdings per fund
    holdings_per_fund = holdings_df.groupby('PortfolioName').size().reset_index(name='HoldingsCount')
    
    # Count trades per fund
    trades_per_fund = trades_df.groupby('PortfolioName').size().reset_index(name='TradesCount')
    
    context = f"""
=== DATA SUMMARY ===

HOLDINGS DATA ({summary['holdings_count']} total records):
- Available Funds: {', '.join(sorted(summary['holdings_funds'][:20]))}{'...' if len(summary['holdings_funds']) > 20 else ''}
- Security Types: {', '.join(sorted(summary['holdings_security_types']))}

Holdings per Fund:
{holdings_per_fund.to_string(index=False)}

Fund YTD Performance (Top 10):
{fund_pl_ytd.head(10).to_string(index=False)}

TRADES DATA ({summary['trades_count']} total records):
- Available Funds: {', '.join(sorted(summary['trades_funds'][:20]))}{'...' if len(summary['trades_funds']) > 20 else ''}
- Security Types: {', '.join(sorted(summary['trades_security_types']))}
- Trade Types: {', '.join(sorted(summary['trade_types']))}

Trades per Fund:
{trades_per_fund.to_string(index=False)}

=== END DATA SUMMARY ===
"""
    return context
