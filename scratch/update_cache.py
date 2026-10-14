import sys
import os
sys.path.insert(0, os.path.abspath('..'))
from smc_trader.config import SHIOAJI_API_KEY, SHIOAJI_SECRET_KEY, SHIOAJI_SIMULATION
from smc_trader.data_provider import ShioajiDataProvider
import datetime

def main():
    if not SHIOAJI_API_KEY or not SHIOAJI_SECRET_KEY:
        print("API keys not found in config. Make sure .env is set up properly.")
        sys.exit(1)

    provider = ShioajiDataProvider(api_key=SHIOAJI_API_KEY, secret_key=SHIOAJI_SECRET_KEY, simulation=SHIOAJI_SIMULATION)
    
    start_date = '2026-07-24'
    end_date = datetime.datetime.now().strftime('%Y-%m-%d')
    print(f"Downloading data from {start_date} to {end_date}...")
    
    # get_1m_data will save it to cache automatically
    df = provider.get_1m_data(start_date=start_date, end_date=end_date)
    print(f"Done. Total records: {len(df)}")
    
    # Clean up the old file if needed
    old_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data_cache', 'shioaji_TXFR1_2026-07-24_2026-07-25.csv')
    if os.path.exists(old_file):
        os.remove(old_file)
        print(f"Removed old cache file: {old_file}")

if __name__ == "__main__":
    main()
