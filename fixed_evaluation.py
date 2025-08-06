#!/usr/bin/env python3
"""
Fixed evaluation with realistic price movements and proper calibration.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from typing import Dict, List, Any
import warnings
from collections import defaultdict
import math
warnings.filterwarnings('ignore')

def create_realistic_trade_data_fixed(n_slots: int = 20) -> List[List[Dict]]:
    """
    Create FIXED realistic synthetic trade data that doesn't cause unrealistic price jumps.
    """
    np.random.seed(42)  # For reproducibility
    
    # Define asset universe
    stablecoins = ['USDC', 'USDT', 'DAI']
    major_coins = ['BTC', 'ETH', 'SOL']
    meme_coins = ['DOGE', 'SHIB']
    
    # Fixed reference prices (no random drift during generation)
    base_prices = {
        'USDC': 1.0, 'USDT': 0.9998, 'DAI': 1.0002,
        'BTC': 40000, 'ETH': 2500, 'SOL': 180,
        'DOGE': 0.08, 'SHIB': 0.000015
    }
    
    trade_slots = []
    
    for slot in range(n_slots):
        slot_trades = []
        
        # Generate realistic market scenario for this slot
        if slot < 5:
            # Initial stable period
            price_variance = 0.001  # 0.1% variance
        elif slot < 10:
            # Slight volatility
            price_variance = 0.005  # 0.5% variance
        elif slot < 15:
            # Higher volatility period
            price_variance = 0.01   # 1% variance
        else:
            # Return to stability
            price_variance = 0.002  # 0.2% variance
        
        # Generate 8-12 trades per slot (more realistic)
        n_trades = np.random.randint(8, 13)
        
        for _ in range(n_trades):
            # Pick trading pair with realistic probabilities
            trade_type = np.random.choice(['stable_major', 'major_major', 'stable_stable', 'major_meme'], 
                                        p=[0.5, 0.25, 0.15, 0.1])
            
            if trade_type == 'stable_major':
                asset_in = np.random.choice(stablecoins)
                asset_out = np.random.choice(major_coins)
                volume_usd = np.random.uniform(5000, 100000)  # Higher volumes for major pairs
                
            elif trade_type == 'major_major':
                assets = np.random.choice(major_coins, 2, replace=False)
                asset_in, asset_out = assets[0], assets[1]
                volume_usd = np.random.uniform(2000, 50000)
                
            elif trade_type == 'stable_stable':
                assets = np.random.choice(stablecoins, 2, replace=False)
                asset_in, asset_out = assets[0], assets[1]
                volume_usd = np.random.uniform(10000, 200000)  # High volume for stablecoin arbitrage
                
            else:  # major_meme
                asset_in = np.random.choice(major_coins + stablecoins)
                asset_out = np.random.choice(meme_coins)
                volume_usd = np.random.uniform(500, 10000)
            
            # Calculate amounts based on base prices with realistic spreads
            base_price_ratio = base_prices[asset_out] / base_prices[asset_in]
            amount_in = volume_usd / base_prices[asset_in]
            
            # Add realistic market noise based on asset type
            if asset_out in stablecoins and asset_in in stablecoins:
                # Very tight spreads for stablecoin pairs
                noise_factor = 1 + np.random.normal(0, 0.0002)  # 0.02% noise
            elif asset_out in stablecoins or asset_in in stablecoins:
                # Tight spreads for stable-major pairs
                noise_factor = 1 + np.random.normal(0, price_variance * 0.5)
            else:
                # Normal spreads for major-major or major-meme
                noise_factor = 1 + np.random.normal(0, price_variance)
            
            amount_out = amount_in * base_price_ratio * noise_factor
            
            slot_trades.append({
                'asset_in': asset_in,
                'amount_in': amount_in,
                'asset_out': asset_out,
                'amount_out': amount_out
            })
        
        trade_slots.append(slot_trades)
    
    return trade_slots

def create_ground_truth_fixed(trade_slots: List[List[Dict]]) -> Dict[str, List[float]]:
    """
    Create ground truth prices using a conservative VWAP approach.
    """
    ground_truth = defaultdict(list)
    
    # Start with base prices
    current_prices = {
        'USDC': 1.0, 'USDT': 0.9998, 'DAI': 1.0002,
        'BTC': 40000, 'ETH': 2500, 'SOL': 180,
        'DOGE': 0.08, 'SHIB': 0.000015
    }
    
    for slot_idx, slot_trades in enumerate(trade_slots):
        # Calculate VWAP for each asset in this slot
        slot_vwap = defaultdict(lambda: {'total_value': 0.0, 'total_volume': 0.0})
        
        for trade in slot_trades:
            asset_in = trade['asset_in']
            asset_out = trade['asset_out']
            amount_in = trade['amount_in']
            amount_out = trade['amount_out']
            
            # Only use direct USDC trades for ground truth (most reliable)
            if asset_in == 'USDC':
                price_out = amount_in / amount_out
                slot_vwap[asset_out]['total_value'] += price_out * amount_out
                slot_vwap[asset_out]['total_volume'] += amount_out
            elif asset_out == 'USDC':
                price_in = amount_out / amount_in
                slot_vwap[asset_in]['total_value'] += price_in * amount_in
                slot_vwap[asset_in]['total_volume'] += amount_in
        
        # Very conservative price updates (only 5% weight to new data)
        for asset, vwap_data in slot_vwap.items():
            if vwap_data['total_volume'] > 1000:  # Minimum volume threshold
                new_price = vwap_data['total_value'] / vwap_data['total_volume']
                old_price = current_prices.get(asset, new_price)
                
                # Conservative smoothing - only 5% weight to new price
                current_prices[asset] = 0.95 * old_price + 0.05 * new_price
        
        # Record current prices for all assets
        for asset in current_prices:
            ground_truth[asset].append(current_prices[asset])
    
    return dict(ground_truth)

# Import our fixed implementations
class FixedEWMAPriceSolver:
    """
    Fixed EWMA solver with conservative alpha values and proper stablecoin handling.
    """
    
    def __init__(self, base_asset: str = "USDC"):
        self.base_asset = base_asset
        self.current_slot = 0
        
        # More conservative alpha values
        self.anchor_configs = {
            "USDC": {"alpha": 0.05, "max_change": 0.001},   # Very conservative for base
            "USDT": {"alpha": 0.03, "max_change": 0.002},   # Conservative for stablecoins  
            "DAI": {"alpha": 0.03, "max_change": 0.002},
            "BTC": {"alpha": 0.15, "max_change": 0.05},     # Moderate for major coins
            "ETH": {"alpha": 0.15, "max_change": 0.05},
            "SOL": {"alpha": 0.20, "max_change": 0.08},
        }
        
        # Price state
        self.prices = {base_asset: 1.0}
        self.confidences = {base_asset: 1.0}
        
    def _is_stablecoin(self, asset: str) -> bool:
        """Simple stablecoin detection."""
        stable_names = ['USDC', 'USDT', 'DAI', 'BUSD', 'FRAX']
        return any(name in asset.upper() for name in stable_names)
    
    def _get_alpha(self, asset: str) -> float:
        """Get conservative alpha for asset."""
        if asset in self.anchor_configs:
            return self.anchor_configs[asset]["alpha"]
        elif self._is_stablecoin(asset):
            return 0.02  # Very conservative for unknown stablecoins
        else:
            return 0.25  # Moderate for other assets
    
    def _calculate_vwap(self, asset: str, trades: List[Dict]) -> tuple:
        """Calculate VWAP for asset vs base currency."""
        total_value = 0.0
        total_volume = 0.0
        
        for trade in trades:
            asset_in = trade["asset_in"]
            asset_out = trade["asset_out"]
            amount_in = trade["amount_in"]
            amount_out = trade["amount_out"]
            
            if amount_in <= 0 or amount_out <= 0:
                continue
            
            if asset_in == asset and asset_out == self.base_asset:
                price = amount_out / amount_in
                volume = amount_in
                total_value += price * volume
                total_volume += volume
                
            elif asset_in == self.base_asset and asset_out == asset:
                price = amount_in / amount_out
                volume = amount_out
                total_value += price * volume
                total_volume += volume
        
        if total_volume > 0:
            return total_value / total_volume, total_volume
        return None, 0
    
    def update_prices(self, trades: List[Dict]) -> Dict[str, tuple]:
        """Update prices with conservative approach."""
        self.current_slot += 1
        
        # Get all assets in this slot
        assets_in_slot = set()
        for trade in trades:
            assets_in_slot.add(trade["asset_in"])
            assets_in_slot.add(trade["asset_out"])
        
        # Update each asset
        for asset in assets_in_slot:
            if asset == self.base_asset:
                continue
            
            vwap_price, volume = self._calculate_vwap(asset, trades)
            
            if vwap_price is None:
                continue
            
            # Get current price
            old_price = self.prices.get(asset, vwap_price)
            alpha = self._get_alpha(asset)
            
            # Apply max change limit for stability
            max_change = self.anchor_configs.get(asset, {}).get("max_change", 0.1)
            change_ratio = abs(vwap_price - old_price) / old_price
            
            if change_ratio > max_change:
                # Limit the change
                direction = 1 if vwap_price > old_price else -1
                vwap_price = old_price * (1 + direction * max_change)
            
            # EWMA update
            new_price = alpha * vwap_price + (1 - alpha) * old_price
            
            self.prices[asset] = new_price
            
            # Update confidence
            old_conf = self.confidences.get(asset, 0.1)
            volume_factor = min(math.log(1 + volume / 1000), 2.0)
            new_conf = min(0.95, old_conf + 0.02 * volume_factor)
            self.confidences[asset] = new_conf
        
        # Return results
        result = {}
        for asset, price in self.prices.items():
            confidence = self.confidences.get(asset, 0.1)
            error = 0.01 / math.sqrt(confidence + 0.01)  # Conservative error estimate
            result[asset] = (price, error)
        
        return result

class FixedLaplacianPriceSolver:
    """
    Fixed Laplacian solver with stronger regularization and conservative updates.
    """
    
    def __init__(self, base_asset: str = "USDC"):
        self.base_asset = base_asset
        self.log_prices = {base_asset: 0.0}
        self.known_assets = {base_asset}
        self.price_variances = {base_asset: 0.0}
        
        # Much stronger regularization
        self.lambda_decay = 0.5  # Strong regularization
        self.stablecoin_regularization = 20.0  # Very strong for stablecoins
        
    def _is_stablecoin(self, asset: str) -> bool:
        """Simple stablecoin detection."""
        stable_names = ['USDC', 'USDT', 'DAI', 'BUSD', 'FRAX']
        return any(name in asset.upper() for name in stable_names)
    
    def _compute_edge_weight(self, volume: float) -> float:
        """Conservative edge weighting."""
        # Cap the volume impact to prevent outliers
        capped_volume = min(volume, 100000)
        return math.log(1 + capped_volume / 1000)
    
    def update_prices(self, trades: List[Dict]) -> Dict[str, tuple]:
        """Update prices with strong regularization."""
        # Collect assets and edges
        slot_assets = set()
        edges = []
        
        for trade in trades:
            asset_in = trade['asset_in']
            asset_out = trade['asset_out']
            amount_in = trade['amount_in']
            amount_out = trade['amount_out']
            
            if amount_in <= 0 or amount_out <= 0:
                continue
            
            slot_assets.add(asset_in)
            slot_assets.add(asset_out)
            
            # Log price observation
            log_price_obs = math.log(amount_in / amount_out)
            
            # Conservative volume calculation
            volume = min(math.sqrt(amount_in * amount_out), 50000)
            weight = self._compute_edge_weight(volume)
            
            edges.append((asset_in, asset_out, log_price_obs, weight))
        
        if not slot_assets:
            # Return current prices
            result = {}
            for asset in self.known_assets:
                price = math.exp(self.log_prices[asset])
                std = math.sqrt(self.price_variances.get(asset, 0.01))
                result[asset] = (price, std)
            return result
        
        # Add new assets
        for asset in slot_assets:
            if asset not in self.known_assets:
                self.known_assets.add(asset)
                self.log_prices[asset] = 0.0
                self.price_variances[asset] = 0.1
        
        # Build matrix
        asset_list = sorted(slot_assets)
        n_assets = len(asset_list)
        asset_to_idx = {asset: i for i, asset in enumerate(asset_list)}
        
        # Build Laplacian with strong regularization
        L = np.zeros((n_assets, n_assets))
        b = np.zeros(n_assets)
        
        for asset_in, asset_out, log_obs, weight in edges:
            if asset_in not in asset_to_idx or asset_out not in asset_to_idx:
                continue
                
            i, j = asset_to_idx[asset_in], asset_to_idx[asset_out]
            
            L[i, i] += weight
            L[j, j] += weight
            L[i, j] -= weight
            L[j, i] -= weight
            
            b[j] += weight * log_obs
            b[i] -= weight * log_obs
        
        # Strong regularization
        p_prev = np.array([self.log_prices.get(asset, 0.0) for asset in asset_list])
        reg_weights = np.ones(n_assets) * self.lambda_decay
        
        # Extra regularization for stablecoins
        for i, asset in enumerate(asset_list):
            if self._is_stablecoin(asset):
                reg_weights[i] *= self.stablecoin_regularization
        
        # Add regularization
        for i in range(n_assets):
            L[i, i] += reg_weights[i]
            b[i] += reg_weights[i] * p_prev[i]
        
        # Strong anchor constraint
        if self.base_asset in asset_to_idx:
            base_idx = asset_to_idx[self.base_asset]
            L[base_idx, :] = 0
            L[base_idx, base_idx] = 1000  # Very strong constraint
            b[base_idx] = 0
        
        # Solve system
        try:
            log_prices_new = np.linalg.solve(L, b)
        except:
            log_prices_new = np.linalg.lstsq(L, b, rcond=None)[0]
        
        # Conservative update of state
        for i, asset in enumerate(asset_list):
            old_log_price = self.log_prices.get(asset, 0.0)
            new_log_price = log_prices_new[i]
            
            # Conservative blending
            blend_factor = 0.2  # Only 20% weight to new estimate
            self.log_prices[asset] = (1 - blend_factor) * old_log_price + blend_factor * new_log_price
            
            # Update variance conservatively
            old_var = self.price_variances.get(asset, 0.1)
            self.price_variances[asset] = max(0.001, old_var * 0.95)
        
        # Return results
        result = {}
        for asset in self.known_assets:
            price = math.exp(self.log_prices[asset])
            std = math.sqrt(self.price_variances[asset])
            result[asset] = (price, std)
        
        return result

def run_fixed_comparison():
    """Run comparison with fixed implementations."""
    print("🔧 Running FIXED Pricing Algorithm Comparison")
    print("=" * 60)
    
    # Create fixed test data
    print("\n📊 Generating FIXED test data (20 slots)...")
    trade_slots = create_realistic_trade_data_fixed(n_slots=20)
    ground_truth = create_ground_truth_fixed(trade_slots)
    
    print(f"Generated {len(trade_slots)} slots with ground truth for {len(ground_truth)} assets")
    
    # Initialize fixed models
    models = {
        "Fixed EWMA": FixedEWMAPriceSolver(base_asset="USDC"),
        "Fixed Laplacian": FixedLaplacianPriceSolver(base_asset="USDC")
    }
    
    # Track results
    results = {}
    
    for name, model in models.items():
        print(f"\n🔬 Testing {name}...")
        
        price_series = defaultdict(list)
        execution_times = []
        
        for slot_idx, trades in enumerate(trade_slots):
            start_time = time.time()
            slot_prices = model.update_prices(trades)
            execution_times.append(time.time() - start_time)
            
            for asset, (price, _) in slot_prices.items():
                price_series[asset].append(price)
        
        results[name] = {
            'price_series': dict(price_series),
            'avg_execution_time': np.mean(execution_times),
            'total_execution_time': sum(execution_times)
        }
        
        print(f"  ✅ Avg execution: {np.mean(execution_times)*1000:.1f}ms per slot")
        print(f"  📈 Tracked {len(price_series)} assets")
    
    # Calculate volatility metrics
    print(f"\n📊 Volatility Analysis:")
    print("-" * 30)
    
    for name, data in results.items():
        print(f"\n{name}:")
        for asset in ['BTC', 'ETH', 'USDT', 'DOGE']:
            if asset in data['price_series']:
                prices = np.array(data['price_series'][asset])
                if len(prices) > 1:
                    # Slot-to-slot changes
                    changes = np.abs(np.diff(prices))
                    rel_changes = changes / prices[:-1]
                    
                    print(f"  {asset}:")
                    print(f"    Avg slot change: {np.mean(changes):.2f}")
                    print(f"    Avg relative change: {np.mean(rel_changes)*100:.3f}%")
                    print(f"    Max relative change: {np.max(rel_changes)*100:.3f}%")
                    print(f"    Final price: ${prices[-1]:.2f}")
    
    # Plot comparison
    print(f"\n📈 Creating comparison plot...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    assets_to_plot = ['BTC', 'ETH', 'USDT', 'DOGE']
    
    for i, asset in enumerate(assets_to_plot):
        ax = axes[i]
        
        for name, data in results.items():
            if asset in data['price_series']:
                prices = data['price_series'][asset]
                ax.plot(range(len(prices)), prices, 
                       label=name, marker='o', markersize=4, linewidth=2)
        
        # Plot ground truth if available
        if asset in ground_truth:
            truth_prices = ground_truth[asset][:len(prices)]
            ax.plot(range(len(truth_prices)), truth_prices, 
                   label='Ground Truth', linestyle='--', color='black', linewidth=3)
        
        ax.set_title(f'{asset} Price Evolution (FIXED)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Slot')
        ax.set_ylabel('Price (USD)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add price stability info
        if asset in results["Fixed EWMA"]['price_series']:
            ewma_prices = np.array(results["Fixed EWMA"]['price_series'][asset])
            if len(ewma_prices) > 1:
                max_change = np.max(np.abs(np.diff(ewma_prices)) / ewma_prices[:-1]) * 100
                ax.text(0.02, 0.98, f'Max change: {max_change:.2f}%', 
                       transform=ax.transAxes, fontsize=10, 
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                       verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig('/Users/scottlai/Documents/GitHub/Quant-pricing-problem/fixed_price_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n✅ Fixed comparison complete!")
    print(f"📁 Plot saved as: fixed_price_comparison.png")
    
    # Summary
    print(f"\n🎯 Key Improvements:")
    print(f"  • Conservative alpha values prevent over-reaction")
    print(f"  • Strong regularization in Laplacian method")
    print(f"  • Max change limits prevent price shocks")
    print(f"  • Better stablecoin detection and handling")
    print(f"  • More realistic trade data generation")

if __name__ == "__main__":
    run_fixed_comparison()