import os
from typing import Dict, Any, List, Optional
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus
from alpaca.data.historical import StockHistoricalDataClient, OptionHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest, OptionChainRequest

from ports.broker_port import BrokerPort

class AlpacaAdapter(BrokerPort):
    def __init__(self, api_key: str = None, secret_key: str = None, base_url: str = None):
        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY")
        self.base_url = base_url or os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets/v2")
        
        # Initialize clients
        self.trading_client = TradingClient(self.api_key, self.secret_key, paper=True)
        self.stock_data_client = StockHistoricalDataClient(self.api_key, self.secret_key)
        self.option_data_client = OptionHistoricalDataClient(self.api_key, self.secret_key)

    def get_account_balance(self) -> float:
        account = self.trading_client.get_account()
        return float(account.cash)

    def get_positions(self) -> List[Dict[str, Any]]:
        positions = self.trading_client.get_all_positions()
        return [
            {
                "symbol": p.symbol,
                "qty": float(p.qty),
                "market_value": float(p.market_value),
                "unrealized_pl": float(p.unrealized_pl),
                "current_price": float(p.current_price),
                "avg_entry_price": float(p.avg_entry_price)
            }
            for p in positions
        ]

    def execute_order(self, ticker: str, side: str, qty: float, order_type: str = "market", stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> Dict[str, Any]:
        side_enum = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        
        # Prepare bracket order if stop_loss or take_profit is provided
        # (Simplified for now, Alpaca support for bracket orders is extensive)
        order_data = MarketOrderRequest(
            symbol=ticker.upper(),
            qty=qty,
            side=side_enum,
            time_in_force=TimeInForce.DAY
        )
        
        order = self.trading_client.submit_order(order_data)
        return {
            "id": str(order.id),
            "status": str(order.status),
            "ticker": ticker,
            "qty": qty,
            "side": side
        }

    def get_options_chain(self, ticker: str, expiration_date: str) -> List[Dict[str, Any]]:
        # This requires specific Alpaca market data permissions/subscriptions
        # For now, a simplified version or placeholder
        print(f"Fetching options chain for {ticker} expiring {expiration_date}...")
        # Note: Actual implementation depends on Alpaca's current options data support in alpaca-py
        return []
