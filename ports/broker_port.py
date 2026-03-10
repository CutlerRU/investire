from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional

class BrokerPort(ABC):
    @abstractmethod
    def get_account_balance(self) -> float:
        """Returns the current liquid cash balance in the account."""
        pass

    @abstractmethod
    def get_positions(self) -> List[Dict[str, Any]]:
        """Returns a list of all currently open positions."""
        pass

    @abstractmethod
    def execute_order(self, ticker: str, side: str, qty: float, order_type: str = "market", stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> Dict[str, Any]:
        """Executes a trade order (buy/sell)."""
        pass

    @abstractmethod
    def get_options_chain(self, ticker: str, expiration_date: str) -> List[Dict[str, Any]]:
        """Fetches the available options for a given ticker and expiration date."""
        pass
