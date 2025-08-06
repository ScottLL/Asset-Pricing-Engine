import csv
import random
import math
from typing import List, Dict

def generate_comprehensive_test_trades() -> List[Dict]:
    """Generate 100 realistic test trades across multiple slots and asset types."""
    
    # Asset categories with different characteristics
    stablecoins = ["USDC", "USDT", "DAI", "BUSD"]
    major_cryptos = ["BTC", "ETH", "SOL", "BNB", "ADA", "DOT"]
    mid_cap = ["AVAX", "LINK", "UNI", "AAVE", "SUSHI", "COMP"]
    meme_coins = ["DOGE", "SHIB", "PEPE", "FLOKI", "BABYDOGE"]
    new_tokens = ["NEWCOIN", "MOONCOIN", "ROCKET", "GEMCOIN", "ALPHATOKEN", 
                  "BETACOIN", "GAMMACOIN", "DELTACOIN", "EPICOIN", "ZETACOIN"]
    
    # Base prices (rough real-world approximations)
    base_prices = {
        "USDC": 1.0, "USDT": 0.999, "DAI": 1.001, "BUSD": 0.998,
        "BTC": 45000, "ETH": 2800, "SOL": 180, "BNB": 320, "ADA": 0.35, "DOT": 6.5,
        "AVAX": 25, "LINK": 15, "UNI": 8, "AAVE": 95, "SUSHI": 1.2, "COMP": 55,
        "DOGE": 0.08, "SHIB": 0.000015, "PEPE": 0.0000008, "FLOKI": 0.00003, "BABYDOGE": 0.0000000025
    }
    
    trades = []
    slot = 1
    
    # Generate trades across 10 slots
    for slot_num in range(1, 11):
        slot_trades = []
        
        if slot_num <= 3:
            # Early slots: Establish major pairs and introduce assets gradually
            pairs_to_generate = [
                # Stablecoin pairs (tight spreads)
                ("USDC", "USDT", 0.001, [5000, 50000]),
                ("USDC", "DAI", 0.002, [3000, 30000]),
                
                # Major crypto pairs (moderate spreads)  
                ("USDC", "BTC", 0.005, [1000, 10000]),
                ("USDC", "ETH", 0.003, [2000, 20000]),
                ("USDC", "SOL", 0.01, [5000, 25000]),
                ("BTC", "ETH", 0.008, [100, 1000]),
                
                # Mid-cap introductions
                ("SOL", "AVAX", 0.015, [500, 5000]),
                ("ETH", "LINK", 0.02, [1000, 8000]),
                
                # Meme coin introductions
                ("SOL", "DOGE", 0.03, [10000, 100000]),
                ("DOGE", "SHIB", 0.05, [100000, 1000000]),
            ]
        else:
            # Later slots: More complex interactions, new tokens, arbitrage
            pairs_to_generate = [
                # Continued major trading
                ("USDC", "BTC", 0.005, [2000, 15000]),
                ("USDC", "SOL", 0.01, [3000, 20000]),
                ("BTC", "ETH", 0.008, [200, 2000]),
                
                # Mid-cap expansion
                ("USDC", "UNI", 0.02, [1000, 10000]),
                ("ETH", "AAVE", 0.025, [100, 1000]),
                ("SOL", "COMP", 0.03, [200, 2000]),
                
                # New token introductions (increasingly exotic paths)
                ("DOGE", "NEWCOIN", 0.1, [5000, 50000]),
                ("NEWCOIN", "MOONCOIN", 0.15, [1000, 10000]),
                ("AVAX", "ROCKET", 0.2, [500, 5000]),
                ("ROCKET", "GEMCOIN", 0.25, [100, 1000]),
            ]
        
        # Add some random new token emergence in later slots
        if slot_num >= 5:
            available_new = [t for t in new_tokens if not any(t in [trade.get("asset_in"), trade.get("asset_out")] for trade in trades)]
            if available_new and random.random() < 0.7:
                new_token = random.choice(available_new)
                base_asset = random.choice(["SOL", "DOGE", "AVAX", "LINK"])
                pairs_to_generate.append((base_asset, new_token, 0.3, [100, 2000]))
        
        # Generate trades for this slot
        for asset_in, asset_out, spread, volume_range in pairs_to_generate:
            # Skip if we don't have base prices
            if asset_in not in base_prices and asset_out not in base_prices:
                continue
                
            # Determine fair price ratio
            if asset_in in base_prices and asset_out in base_prices:
                fair_ratio = base_prices[asset_out] / base_prices[asset_in]
            elif asset_out in base_prices:
                fair_ratio = base_prices[asset_out] / 1.0  # Assume asset_in = 1 for new tokens
            elif asset_in in base_prices:
                fair_ratio = 1.0 / base_prices[asset_in]  # Assume asset_out = 1 for new tokens
            else:
                fair_ratio = 1.0
            
            # Add some price evolution over time
            time_drift = 1 + (slot_num - 5) * 0.02 * random.uniform(-1, 1)
            fair_ratio *= time_drift
            
            # Generate 1-3 trades for this pair in this slot
            num_trades = random.randint(1, 3)
            for _ in range(num_trades):
                # Add spread and some randomness
                noise = random.uniform(-spread, spread)
                actual_ratio = fair_ratio * (1 + noise)
                
                # Random volume in USD terms to keep amounts reasonable
                volume_usd = random.uniform(volume_range[0], volume_range[1])
                
                # Convert to actual trade amounts based on base prices
                if asset_in in base_prices:
                    amount_in = volume_usd / base_prices[asset_in]
                else:
                    amount_in = volume_usd  # For new tokens, assume $1 each
                
                amount_out = amount_in * actual_ratio
                
                # Sometimes flip the direction
                if random.random() < 0.4:
                    asset_in, asset_out = asset_out, asset_in
                    amount_in, amount_out = amount_out, amount_in
                
                slot_trades.append({
                    "asset_in": asset_in,
                    "amount_in": round(amount_in, 6),
                    "asset_out": asset_out, 
                    "amount_out": round(amount_out, 6),
                    "slot": slot_num
                })
        
        trades.extend(slot_trades)
        
        # Update base prices slightly for next slot (simulate market movement)
        for asset in base_prices:
            if asset not in stablecoins:  # Don't move stablecoins much
                change = random.uniform(-0.05, 0.05)  # ±5% max change per slot
                base_prices[asset] *= (1 + change)
    
    # Shuffle trades to make them more realistic (not perfectly grouped by slot)
    random.shuffle(trades)
    
    return trades

def save_trades_to_csv(trades: List[Dict], filename: str = "test_trades.csv"):
    """Save trades to CSV file."""
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = ["asset_in", "amount_in", "asset_out", "amount_out", "slot"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trades)
    
    print(f"Generated {len(trades)} trades saved to {filename}")
    
    # Print summary statistics
    slots = set(trade["slot"] for trade in trades)
    assets = set()
    for trade in trades:
        assets.add(trade["asset_in"])
        assets.add(trade["asset_out"])
    
    print(f"Summary: {len(slots)} slots, {len(assets)} unique assets")
    print(f"Assets: {sorted(assets)}")

if __name__ == "__main__":
    # Set random seed for reproducible results
    random.seed(42)
    
    # Generate and save test data
    test_trades = generate_comprehensive_test_trades()
    save_trades_to_csv(test_trades, "comprehensive_test_trades.csv")