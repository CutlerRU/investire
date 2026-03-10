from abc import ABC, abstractmethod
from typing import Dict, Any, List

class MarketDataPort(ABC):
    @abstractmethod
    def get_current_price(self, ticker: str, target_date: str = None) -> float:
        """Returns the price of the ticker at the target_date (defaulting to live)."""
        pass
        
    @abstractmethod
    def get_technical_indicators(self, ticker: str, target_date: str = None) -> Dict[str, Any]:
        """
        Returns indicators as they would have appeared on the target_date.
        target_date format: 'YYYY-MM-DD'
        """
        pass
        
    @abstractmethod
    def get_recent_news(self, ticker: str, target_date: str = None) -> list[Dict[str, str]]:
        """
        Returns recent news articles up to the target_date.
        """
        pass

    @abstractmethod
    def get_earnings_calendar(self, start_date: str, end_date: str) -> List[Dict[str, Any]]:
        """
        Returns a list of companies reporting earnings between start_date and end_date.
        """
        pass

    @abstractmethod
    def get_sec_filings(self, ticker: str, target_date: str = None) -> List[Dict[str, Any]]:
        """
        Returns a list of official SEC filings (8-K, 10-K, 10-Q) for the ticker.
        """
        pass
