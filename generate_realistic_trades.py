#!/usr/bin/env python3

import csv
import random
import math
from typing import List, Dict

def generate_realistic_trades() -> List[Dict]:
    """Generate realistic test trades with proper volume scaling."""
    
    # Asset categories with realistic prices
    assets = {
        "USDC": 1.0,
        "USDT": 1.0, 
        "BTC": 45000,
        "ETH": 2800,
        "SOL": 180,
        "AVAX": 25,
        "LINK": 15,
        "UNI": 8,
        "DOGE": 0.08,
        "SHIB": 0.000015,
    }
    
    trades = []
    
    # Generate trades for 10 slots
    for slot in range(1, 11):
        slot_trades = []
        
        # Major pairs with different volume characteristics
        pairs = [
            ("USDC", "BTC", 10000, 50000),    # High value, low volume
            ("USDC", "ETH", 5000, 25000),     # High value, medium volume  
            ("USDC", "SOL", 2000, 15000),     # Medium value, high volume
            ("BTC", "ETH", 50000, 200000),    # Cross-major pair
            ("SOL", "AVAX", 1000, 10000),     # Mid-cap pair
            ("USDC", "DOGE", 500, 5000),      # Meme coin
            ("DOGE", "SHIB", 100, 1000),      # Meme-to-meme
        ]
        
        for asset_a, asset_b, min_usd, max_usd in pairs:
            # Generate 1-3 trades for this pair
            num_trades = random.randint(1, 3)
            
            for _ in range(num_trades):
                # Random USD volume for this trade
                volume_usd = random.uniform(min_usd, max_usd)
                
                # Determine trade direction randomly
                if random.random() < 0.5:
                    asset_in, asset_out = asset_a, asset_b
                else:
                    asset_in, asset_out = asset_b, asset_a
                
                # Calculate trade amounts
                price_in = assets[asset_in]
                price_out = assets[asset_out]
                
                # Amount in is volume divided by price
                amount_in = volume_usd / price_in
                
                # Add some price noise (±2%)
                noise = random.uniform(-0.02, 0.02)
                
                # Exchange rate: how many units of asset_out per unit of asset_in
                # If trading USDC -> BTC: 1 USDC gets you (1/45000) BTC
                exchange_rate = (price_in / price_out) * (1 + noise)
                
                amount_out = amount_in * exchange_rate
                
                slot_trades.append({
                    "asset_in": asset_in,
                    "amount_in": round(amount_in, 6),
                    "asset_out": asset_out,
                    "amount_out": round(amount_out, 6),
                    "slot": slot
                })
        
        trades.extend(slot_trades)
        
        # Evolve prices slightly for next slot (±1% per slot)
        for asset in assets:
            if asset not in ["USDC", "USDT"]:  # Keep stablecoins stable
                change = random.uniform(-0.01, 0.01)
                assets[asset] *= (1 + change)
    
    return trades

def save_realistic_trades(filename: str = "realistic_test_trades.csv"):
    """Generate and save realistic trade data."""
    # Use a different seed to avoid the problematic data
    random.seed(123)  # Different from the original seed
    
    trades = generate_realistic_trades()
    
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = ["asset_in", "amount_in", "asset_out", "amount_out", "slot"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trades)
    
    print(f"Generated {len(trades)} realistic trades saved to {filename}")
    
    # Print some sample trades to verify they look reasonable
    print("\nSample trades:")
    for i, trade in enumerate(trades[:5]):
        print(f"  {trade['amount_in']:.6f} {trade['asset_in']} -> {trade['amount_out']:.6f} {trade['asset_out']} (slot {trade['slot']})")
    
    # Check BTC trades specifically
    btc_trades = [t for t in trades if 'BTC' in [t['asset_in'], t['asset_out']]]
    print(f"\nBTC trades (first 3):")
    for trade in btc_trades[:3]:
        if trade['asset_in'] == 'BTC' and trade['asset_out'] == 'USDC':
            implied_price = trade['amount_out'] / trade['amount_in']
        elif trade['asset_out'] == 'BTC' and trade['asset_in'] == 'USDC':
            implied_price = trade['amount_in'] / trade['amount_out']
        else:
            implied_price = None
            
        print(f"  {trade['amount_in']:.6f} {trade['asset_in']} -> {trade['amount_out']:.6f} {trade['asset_out']}")
        if implied_price:
            print(f"    -> Implied BTC price: ${implied_price:.2f}")

if __name__ == "__main__":
    save_realistic_trades()