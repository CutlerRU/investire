import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure the root directory is in the python path
sys.path.append(str(Path(__file__).parent.parent))

from adapters.broker.alpaca_adapter import AlpacaAdapter

def test_alpaca_connection():
    load_dotenv()
    print("Connecting to Alpaca Paper Trading...")
    
    try:
        broker = AlpacaAdapter()
        balance = broker.get_account_balance()
        print(f"✅ Connection Successful!")
        print(f"Current Paper Balance: ${balance:,.2f}")
        
        positions = broker.get_positions()
        print(f"Open Positions: {len(positions)}")
        for p in positions:
            print(f" - {p['symbol']}: {p['qty']} shares (PL: ${p['unrealized_pl']})")
            
    except Exception as e:
        print(f"❌ Connection Failed: {e}")

if __name__ == "__main__":
    test_alpaca_connection()
