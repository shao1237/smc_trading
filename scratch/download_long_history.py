import sys
import os
from pathlib import Path
import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from smc_trader.config import SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY, SHIOAJI_SIMULATION
from smc_trader.data_provider import ShioajiDataProvider

def main():
    if not SHIOAJI_API_KEY or not SHIOAJI_SECRET_KEY:
        print("API keys not found in config. Make sure .env is set up properly.")
        sys.exit(1)

    provider = ShioajiDataProvider(api_key=SHIOAJI_API_KEY, secret_key=SHIOAJI_SECRET_KEY, simulation=SHIOAJI_SIMULATION)
    
    # 拉長歷史回測週期至 1.5 年
    start_date = '2025-01-01'
    end_date = '2026-07-02'
    
    print(f"Downloading historical data from {start_date} to {end_date} (1.5 years)...")
    print("This might take a while depending on the API limits and network.")
    
    # get_1m_data will save it to cache automatically
    try:
        df = provider.get_1m_data(start_date=start_date, end_date=end_date)
        print(f"Data download successful! Total records: {len(df)}")
    except Exception as e:
        print(f"Failed to download data: {e}")

if __name__ == "__main__":
    main()
