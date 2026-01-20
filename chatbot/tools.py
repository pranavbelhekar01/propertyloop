"""
Tools module for the Financial Data Chatbot.
Defines callable tools for the agentic system with function calling.
"""

import pandas as pd
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import json


@dataclass
class ToolResult:
    """Result from a tool execution."""
    success: bool
    data: Any
    message: str
    error: Optional[str] = None


class DataTools:
    """
    Collection of callable tools for querying financial data.
    Each tool returns structured data that the agent can use.
    """
    
    # Tool definitions for the LLM
    TOOL_DEFINITIONS = [
        {
            "name": "get_holdings_count",
            "description": "Get the number of holdings for a specific fund or all funds. Use this when the user asks about holdings count, number of securities held, or portfolio size.",
            "parameters": {
                "fund_name": {
                    "type": "string",
                    "description": "Name of the fund to query (e.g., 'Garfield', 'Heather'). Leave empty for total across all funds.",
                    "required": False
                }
            }
        },
        {
            "name": "get_trades_count",
            "description": "Get the number of trades for a specific fund or all funds. Use this when the user asks about trades, trading activity, or transaction counts.",
            "parameters": {
                "fund_name": {
                    "type": "string",
                    "description": "Name of the fund to query. Leave empty for total across all funds.",
                    "required": False
                }
            }
        },
        {
            "name": "get_fund_summary",
            "description": "Get a comprehensive summary of a fund including holdings, trades, market value, and P&L. Use this when the user asks for an overview, summary, or details about a specific fund.",
            "parameters": {
                "fund_name": {
                    "type": "string",
                    "description": "Name of the fund to summarize.",
                    "required": True
                }
            }
        },
        {
            "name": "get_fund_performance",
            "description": "Get fund performance rankings by P&L metric. Use this when the user asks about best/worst performing funds, performance comparison, or P&L rankings.",
            "parameters": {
                "metric": {
                    "type": "string",
                    "description": "Performance metric: 'YTD' (year-to-date), 'MTD' (month-to-date), 'QTD' (quarter-to-date), or 'DTD' (day-to-date). Defaults to YTD.",
                    "required": False
                },
                "top_n": {
                    "type": "integer",
                    "description": "Number of top funds to return. Defaults to 5.",
                    "required": False
                }
            }
        },
        {
            "name": "compare_funds",
            "description": "Compare two funds across various metrics. Use this when the user wants to compare two specific funds.",
            "parameters": {
                "fund1": {
                    "type": "string",
                    "description": "First fund name to compare.",
                    "required": True
                },
                "fund2": {
                    "type": "string",
                    "description": "Second fund name to compare.",
                    "required": True
                }
            }
        },
        {
            "name": "get_security_types",
            "description": "Get the types of securities held by a fund. Use this when the user asks about security types, asset classes, or what kinds of investments a fund holds.",
            "parameters": {
                "fund_name": {
                    "type": "string",
                    "description": "Name of the fund to query.",
                    "required": True
                }
            }
        },
        {
            "name": "list_all_funds",
            "description": "List all available funds in the data. Use this when the user asks what funds are available or wants to see all fund names.",
            "parameters": {}
        }
    ]
    
    def __init__(self, holdings_df: pd.DataFrame, trades_df: pd.DataFrame):
        """Initialize with data frames."""
        self.holdings_df = holdings_df
        self.trades_df = trades_df
        
        # Cache fund names for matching
        self.holdings_funds = set(holdings_df['PortfolioName'].dropna().unique())
        self.trades_funds = set(trades_df['PortfolioName'].dropna().unique())
        self.all_funds = self.holdings_funds | self.trades_funds
    
    def _find_fund(self, fund_name: str) -> Optional[str]:
        """Find a matching fund name (case-insensitive, partial match)."""
        if not fund_name:
            return None
        
        fund_lower = fund_name.lower().strip()
        
        # Exact match first
        for fund in self.all_funds:
            if fund.lower() == fund_lower:
                return fund
        
        # Partial match
        for fund in self.all_funds:
            if fund_lower in fund.lower() or fund.lower() in fund_lower:
                return fund
        
        return None
    
    def execute_tool(self, tool_name: str, parameters: Dict[str, Any]) -> ToolResult:
        """Execute a tool by name with given parameters."""
        tool_map = {
            'get_holdings_count': self.get_holdings_count,
            'get_trades_count': self.get_trades_count,
            'get_fund_summary': self.get_fund_summary,
            'get_fund_performance': self.get_fund_performance,
            'compare_funds': self.compare_funds,
            'get_security_types': self.get_security_types,
            'list_all_funds': self.list_all_funds
        }
        
        if tool_name not in tool_map:
            return ToolResult(
                success=False,
                data=None,
                message=f"Unknown tool: {tool_name}",
                error=f"Tool '{tool_name}' not found"
            )
        
        try:
            return tool_map[tool_name](**parameters)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                message=f"Error executing {tool_name}",
                error=str(e)
            )
    
    def get_holdings_count(self, fund_name: Optional[str] = None) -> ToolResult:
        """Get holdings count for a fund or all funds."""
        if fund_name:
            matched = self._find_fund(fund_name)
            if not matched:
                return ToolResult(
                    success=False,
                    data=None,
                    message=f"Fund '{fund_name}' not found in the data.",
                    error="Fund not found"
                )
            
            count = len(self.holdings_df[self.holdings_df['PortfolioName'] == matched])
            return ToolResult(
                success=True,
                data={'fund': matched, 'holdings_count': count},
                message=f"The fund '{matched}' has {count} holdings."
            )
        else:
            count = len(self.holdings_df)
            return ToolResult(
                success=True,
                data={'total_holdings': count},
                message=f"There are {count} total holdings across all funds."
            )
    
    def get_trades_count(self, fund_name: Optional[str] = None) -> ToolResult:
        """Get trades count for a fund or all funds."""
        if fund_name:
            matched = self._find_fund(fund_name)
            if not matched:
                return ToolResult(
                    success=False,
                    data=None,
                    message=f"Fund '{fund_name}' not found in the data.",
                    error="Fund not found"
                )
            
            count = len(self.trades_df[self.trades_df['PortfolioName'] == matched])
            return ToolResult(
                success=True,
                data={'fund': matched, 'trades_count': count},
                message=f"The fund '{matched}' has {count} trades."
            )
        else:
            count = len(self.trades_df)
            return ToolResult(
                success=True,
                data={'total_trades': count},
                message=f"There are {count} total trades across all funds."
            )
    
    def get_fund_summary(self, fund_name: str) -> ToolResult:
        """Get comprehensive summary for a fund."""
        matched = self._find_fund(fund_name)
        if not matched:
            return ToolResult(
                success=False,
                data=None,
                message=f"Fund '{fund_name}' not found in the data.",
                error="Fund not found"
            )
        
        holdings = self.holdings_df[self.holdings_df['PortfolioName'] == matched]
        trades = self.trades_df[self.trades_df['PortfolioName'] == matched]
        
        summary = {
            'fund': matched,
            'holdings_count': len(holdings),
            'trades_count': len(trades),
            'total_market_value': float(holdings['MV_Base'].sum()) if 'MV_Base' in holdings.columns else 0,
            'pl_ytd': float(holdings['PL_YTD'].sum()) if 'PL_YTD' in holdings.columns else 0,
            'pl_mtd': float(holdings['PL_MTD'].sum()) if 'PL_MTD' in holdings.columns else 0,
            'pl_qtd': float(holdings['PL_QTD'].sum()) if 'PL_QTD' in holdings.columns else 0,
            'unique_securities': int(holdings['SecName'].nunique()) if 'SecName' in holdings.columns else 0,
            'security_types': holdings['SecurityTypeName'].unique().tolist() if 'SecurityTypeName' in holdings.columns else []
        }
        
        return ToolResult(
            success=True,
            data=summary,
            message=f"Summary for {matched}: {summary['holdings_count']} holdings, {summary['trades_count']} trades, Market Value: ${summary['total_market_value']:,.2f}, YTD P&L: ${summary['pl_ytd']:,.2f}"
        )
    
    def get_fund_performance(self, metric: str = 'YTD', top_n: int = 5) -> ToolResult:
        """Get fund performance rankings."""
        metric_col = f'PL_{metric.upper()}'
        if metric_col not in self.holdings_df.columns:
            metric_col = 'PL_YTD'
        
        fund_pl = self.holdings_df.groupby('PortfolioName')[metric_col].sum().reset_index()
        fund_pl = fund_pl.sort_values(metric_col, ascending=False)
        
        rankings = fund_pl.head(top_n).to_dict('records')
        best = fund_pl.iloc[0] if len(fund_pl) > 0 else None
        worst = fund_pl.iloc[-1] if len(fund_pl) > 0 else None
        
        return ToolResult(
            success=True,
            data={
                'metric': metric_col,
                'rankings': rankings,
                'best_fund': best['PortfolioName'] if best is not None else None,
                'best_value': float(best[metric_col]) if best is not None else None,
                'worst_fund': worst['PortfolioName'] if worst is not None else None,
                'worst_value': float(worst[metric_col]) if worst is not None else None
            },
            message=f"Best performing fund: {best['PortfolioName']} with {metric_col}: ${best[metric_col]:,.2f}" if best is not None else "No performance data available."
        )
    
    def compare_funds(self, fund1: str, fund2: str) -> ToolResult:
        """Compare two funds."""
        matched1 = self._find_fund(fund1)
        matched2 = self._find_fund(fund2)
        
        if not matched1:
            return ToolResult(success=False, data=None, message=f"Fund '{fund1}' not found.", error="Fund not found")
        if not matched2:
            return ToolResult(success=False, data=None, message=f"Fund '{fund2}' not found.", error="Fund not found")
        
        # Get summaries for both
        h1 = self.holdings_df[self.holdings_df['PortfolioName'] == matched1]
        h2 = self.holdings_df[self.holdings_df['PortfolioName'] == matched2]
        t1 = self.trades_df[self.trades_df['PortfolioName'] == matched1]
        t2 = self.trades_df[self.trades_df['PortfolioName'] == matched2]
        
        comparison = {
            'fund1': {
                'name': matched1,
                'holdings': len(h1),
                'trades': len(t1),
                'market_value': float(h1['MV_Base'].sum()) if 'MV_Base' in h1.columns else 0,
                'pl_ytd': float(h1['PL_YTD'].sum()) if 'PL_YTD' in h1.columns else 0
            },
            'fund2': {
                'name': matched2,
                'holdings': len(h2),
                'trades': len(t2),
                'market_value': float(h2['MV_Base'].sum()) if 'MV_Base' in h2.columns else 0,
                'pl_ytd': float(h2['PL_YTD'].sum()) if 'PL_YTD' in h2.columns else 0
            }
        }
        
        # Determine which is better
        better_by_pl = matched1 if comparison['fund1']['pl_ytd'] > comparison['fund2']['pl_ytd'] else matched2
        
        return ToolResult(
            success=True,
            data=comparison,
            message=f"Comparison: {matched1} has {comparison['fund1']['holdings']} holdings and YTD P&L of ${comparison['fund1']['pl_ytd']:,.2f}. {matched2} has {comparison['fund2']['holdings']} holdings and YTD P&L of ${comparison['fund2']['pl_ytd']:,.2f}. {better_by_pl} performs better by YTD P&L."
        )
    
    def get_security_types(self, fund_name: str) -> ToolResult:
        """Get security types for a fund."""
        matched = self._find_fund(fund_name)
        if not matched:
            return ToolResult(success=False, data=None, message=f"Fund '{fund_name}' not found.", error="Fund not found")
        
        holdings = self.holdings_df[self.holdings_df['PortfolioName'] == matched]
        if 'SecurityTypeName' not in holdings.columns:
            return ToolResult(success=False, data=None, message="Security type data not available.", error="Column not found")
        
        type_counts = holdings.groupby('SecurityTypeName').size().reset_index(name='Count')
        type_counts = type_counts.sort_values('Count', ascending=False)
        
        # Build message without f-string backslash issues
        type_list = type_counts.to_dict('records')
        type_parts = [f"{r['SecurityTypeName']} ({r['Count']})" for r in type_list]
        type_message = f"{matched} holds: {', '.join(type_parts)}"
        
        return ToolResult(
            success=True,
            data={'fund': matched, 'security_types': type_list},
            message=type_message
        )
    
    def list_all_funds(self) -> ToolResult:
        """List all available funds."""
        funds = sorted(list(self.all_funds))
        return ToolResult(
            success=True,
            data={'funds': funds, 'count': len(funds)},
            message=f"Available funds ({len(funds)}): {', '.join(funds)}"
        )
    
    def get_tools_description(self) -> str:
        """Get a formatted description of all available tools for the LLM."""
        lines = ["Available tools:"]
        for tool in self.TOOL_DEFINITIONS:
            params = tool.get('parameters', {})
            param_str = ', '.join([f"{k}: {v.get('type', 'any')}" for k, v in params.items()]) if params else "none"
            lines.append(f"\n- {tool['name']}({param_str})")
            lines.append(f"  Description: {tool['description']}")
        return '\n'.join(lines)
