"""
Query Handler module for the Financial Data Chatbot.
Processes user queries and performs data analysis.
"""

import pandas as pd
from typing import Optional, Dict, Any, Tuple
from . import config


class QueryHandler:
    """
    Handles user queries by analyzing the loaded data.
    Provides pre-built analysis functions and dynamic query support.
    """
    
    def __init__(self, holdings_df: pd.DataFrame, trades_df: pd.DataFrame):
        """
        Initialize the query handler with data.
        
        Args:
            holdings_df: Holdings dataframe
            trades_df: Trades dataframe
        """
        self.holdings_df = holdings_df
        self.trades_df = trades_df
        
        # Cache fund names for quick lookup (case-insensitive)
        self.holdings_funds = set(
            self.holdings_df['PortfolioName'].dropna().str.lower().unique()
        )
        self.trades_funds = set(
            self.trades_df['PortfolioName'].dropna().str.lower().unique()
        )
        self.all_funds = self.holdings_funds | self.trades_funds
    
    def find_matching_fund(self, query_fund: str) -> Optional[str]:
        """
        Find a fund name that matches the query (case-insensitive, partial match).
        
        Args:
            query_fund: Fund name from user query
            
        Returns:
            Actual fund name from data or None if not found
        """
        query_lower = query_fund.lower().strip()
        
        # Try exact match first
        for fund in self.holdings_df['PortfolioName'].dropna().unique():
            if fund.lower() == query_lower:
                return fund
        
        for fund in self.trades_df['PortfolioName'].dropna().unique():
            if fund.lower() == query_lower:
                return fund
        
        # Try partial match
        for fund in self.holdings_df['PortfolioName'].dropna().unique():
            if query_lower in fund.lower() or fund.lower() in query_lower:
                return fund
                
        for fund in self.trades_df['PortfolioName'].dropna().unique():
            if query_lower in fund.lower() or fund.lower() in query_lower:
                return fund
        
        return None
    
    def get_holdings_count(self, fund_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get the count of holdings, optionally filtered by fund.
        
        Args:
            fund_name: Optional fund name to filter by
            
        Returns:
            Dict with count and details
        """
        if fund_name:
            matched_fund = self.find_matching_fund(fund_name)
            if not matched_fund:
                return {'found': False, 'message': config.NOT_FOUND_MESSAGE}
            
            filtered = self.holdings_df[self.holdings_df['PortfolioName'] == matched_fund]
            return {
                'found': True,
                'count': len(filtered),
                'fund': matched_fund,
                'message': f"The fund '{matched_fund}' has {len(filtered)} holdings."
            }
        else:
            return {
                'found': True,
                'count': len(self.holdings_df),
                'message': f"Total holdings across all funds: {len(self.holdings_df)}"
            }
    
    def get_trades_count(self, fund_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get the count of trades, optionally filtered by fund.
        
        Args:
            fund_name: Optional fund name to filter by
            
        Returns:
            Dict with count and details
        """
        if fund_name:
            matched_fund = self.find_matching_fund(fund_name)
            if not matched_fund:
                return {'found': False, 'message': config.NOT_FOUND_MESSAGE}
            
            filtered = self.trades_df[self.trades_df['PortfolioName'] == matched_fund]
            return {
                'found': True,
                'count': len(filtered),
                'fund': matched_fund,
                'message': f"The fund '{matched_fund}' has {len(filtered)} trades."
            }
        else:
            return {
                'found': True,
                'count': len(self.trades_df),
                'message': f"Total trades across all funds: {len(self.trades_df)}"
            }
    
    def get_fund_performance_ranking(self, metric: str = 'PL_YTD', top_n: int = 10) -> Dict[str, Any]:
        """
        Get fund performance ranking based on P&L metric.
        
        Args:
            metric: P&L metric to use (PL_YTD, PL_MTD, PL_QTD, PL_DTD)
            top_n: Number of top funds to return
            
        Returns:
            Dict with ranking data
        """
        if metric not in ['PL_YTD', 'PL_MTD', 'PL_QTD', 'PL_DTD']:
            metric = 'PL_YTD'
        
        # Aggregate P&L by fund
        fund_pl = self.holdings_df.groupby('PortfolioName')[metric].sum().reset_index()
        fund_pl = fund_pl.sort_values(metric, ascending=False)
        
        # Get best and worst performers
        best_fund = fund_pl.iloc[0] if len(fund_pl) > 0 else None
        worst_fund = fund_pl.iloc[-1] if len(fund_pl) > 0 else None
        
        return {
            'found': True,
            'metric': metric,
            'ranking': fund_pl.head(top_n).to_dict('records'),
            'best_fund': best_fund['PortfolioName'] if best_fund is not None else None,
            'best_value': best_fund[metric] if best_fund is not None else None,
            'worst_fund': worst_fund['PortfolioName'] if worst_fund is not None else None,
            'worst_value': worst_fund[metric] if worst_fund is not None else None
        }
    
    def get_security_types_for_fund(self, fund_name: str) -> Dict[str, Any]:
        """
        Get security types held by a specific fund.
        
        Args:
            fund_name: Fund name to analyze
            
        Returns:
            Dict with security type breakdown
        """
        matched_fund = self.find_matching_fund(fund_name)
        if not matched_fund:
            return {'found': False, 'message': config.NOT_FOUND_MESSAGE}
        
        filtered = self.holdings_df[self.holdings_df['PortfolioName'] == matched_fund]
        security_types = filtered.groupby('SecurityTypeName').size().reset_index(name='Count')
        security_types = security_types.sort_values('Count', ascending=False)
        
        return {
            'found': True,
            'fund': matched_fund,
            'security_types': security_types.to_dict('records')
        }
    
    def get_fund_summary(self, fund_name: str) -> Dict[str, Any]:
        """
        Get a comprehensive summary for a specific fund.
        
        Args:
            fund_name: Fund name to summarize
            
        Returns:
            Dict with fund summary
        """
        matched_fund = self.find_matching_fund(fund_name)
        if not matched_fund:
            return {'found': False, 'message': config.NOT_FOUND_MESSAGE}
        
        holdings = self.holdings_df[self.holdings_df['PortfolioName'] == matched_fund]
        trades = self.trades_df[self.trades_df['PortfolioName'] == matched_fund]
        
        return {
            'found': True,
            'fund': matched_fund,
            'holdings_count': len(holdings),
            'trades_count': len(trades),
            'total_market_value': holdings['MV_Base'].sum() if 'MV_Base' in holdings.columns else 0,
            'pl_ytd': holdings['PL_YTD'].sum() if 'PL_YTD' in holdings.columns else 0,
            'pl_mtd': holdings['PL_MTD'].sum() if 'PL_MTD' in holdings.columns else 0,
            'unique_securities': holdings['SecName'].nunique() if 'SecName' in holdings.columns else 0,
            'security_types': holdings['SecurityTypeName'].unique().tolist() if 'SecurityTypeName' in holdings.columns else []
        }
