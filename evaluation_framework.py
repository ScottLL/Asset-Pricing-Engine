import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import math
import time

class PricingEvaluator:
    """
    Comprehensive evaluation framework for comparing pricing algorithms.
    Implements the metrics discussed: volatility, log loss, consistency, and performance.
    """
    
    def __init__(self, ground_truth_prices: Optional[Dict[str, List[float]]] = None):
        """
        Initialize evaluator.
        
        Args:
            ground_truth_prices: Optional dict of asset -> list of true prices for comparison
        """
        self.ground_truth_prices = ground_truth_prices or {}
        self.results = defaultdict(list)
        
    def evaluate_model(self, 
                      model, 
                      trade_slots: List[List[Dict]], 
                      model_name: str) -> Dict[str, Any]:
        """
        Evaluate a pricing model across multiple slots of trades.
        
        Args:
            model: Pricing model with update_prices method
            trade_slots: List of slots, each containing list of trades
            model_name: Name for this model variant
            
        Returns:
            Dictionary of evaluation metrics
        """
        price_series = defaultdict(list)
        execution_times = []
        
        # Run model through all slots
        for slot_idx, trades in enumerate(trade_slots):
            start_time = time.time()
            
            # Update model prices
            slot_prices = model.update_prices(trades)
            
            execution_times.append(time.time() - start_time)
            
            # Record prices for all assets
            for asset, (price, _) in slot_prices.items():
                price_series[asset].append(price)
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'avg_execution_time': np.mean(execution_times),
            'total_execution_time': sum(execution_times),
            'assets_tracked': len(price_series),
            'total_slots': len(trade_slots)
        }
        
        # Per-asset metrics
        asset_metrics = {}
        for asset, prices in price_series.items():
            if len(prices) < 2:
                continue
                
            asset_metrics[asset] = self._calculate_asset_metrics(
                asset, prices, model_name
            )
        
        metrics['asset_metrics'] = asset_metrics
        metrics['price_series'] = dict(price_series)
        
        # Store for comparison
        self.results[model_name] = metrics
        
        return metrics
    
    def _calculate_asset_metrics(self, 
                               asset: str, 
                               prices: List[float], 
                               model_name: str) -> Dict[str, float]:
        """Calculate metrics for a specific asset."""
        prices = np.array(prices)
        
        # Slot-to-slot volatility
        price_changes = np.abs(np.diff(prices))
        avg_volatility = np.mean(price_changes)
        max_change = np.max(price_changes)
        
        # Relative volatility (as percentage)
        rel_changes = np.abs(np.diff(prices) / prices[:-1])
        avg_rel_volatility = np.mean(rel_changes)
        
        metrics = {
            'avg_slot_volatility': avg_volatility,
            'max_slot_change': max_change,
            'avg_relative_volatility': avg_rel_volatility,
            'price_std': np.std(prices),
            'final_price': prices[-1] if len(prices) > 0 else 0.0
        }
        
        # Log loss vs ground truth if available
        if asset in self.ground_truth_prices:
            truth = np.array(self.ground_truth_prices[asset][:len(prices)])
            if len(truth) == len(prices):
                log_loss = np.mean(np.abs(np.log(prices + 1e-10) - np.log(truth + 1e-10)))
                metrics['log_loss'] = log_loss
                
                # Mean absolute percentage error
                mape = np.mean(np.abs((prices - truth) / (truth + 1e-10)))
                metrics['mape'] = mape
        
        return metrics
    
    def compare_models(self) -> pd.DataFrame:
        """Create comparison table of model performance."""
        if len(self.results) < 2:
            print("Need at least 2 models to compare")
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, metrics in self.results.items():
            row = {
                'Model': model_name,
                'Avg Execution Time (ms)': metrics['avg_execution_time'] * 1000,
                'Assets Tracked': metrics['assets_tracked'],
                'Total Slots': metrics['total_slots']
            }
            
            # Aggregate asset metrics
            if metrics['asset_metrics']:
                all_volatilities = [am['avg_slot_volatility'] for am in metrics['asset_metrics'].values()]
                all_rel_vols = [am['avg_relative_volatility'] for am in metrics['asset_metrics'].values()]
                
                row['Mean Slot Volatility'] = np.mean(all_volatilities)
                row['Mean Relative Volatility'] = np.mean(all_rel_vols)
                
                # Log loss if available
                log_losses = [am['log_loss'] for am in metrics['asset_metrics'].values() 
                             if 'log_loss' in am]
                if log_losses:
                    row['Mean Log Loss'] = np.mean(log_losses)
                
                # MAPE if available
                mapes = [am['mape'] for am in metrics['asset_metrics'].values() 
                        if 'mape' in am]
                if mapes:
                    row['Mean MAPE'] = np.mean(mapes)
            
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def plot_price_evolution(self, assets: List[str] = None, save_path: str = None):
        """Plot price evolution comparison for specified assets."""
        if not self.results:
            print("No results to plot")
            return
        
        # Get common assets if not specified
        if assets is None:
            all_assets = set()
            for metrics in self.results.values():
                all_assets.update(metrics['price_series'].keys())
            assets = sorted(list(all_assets))[:4]  # Plot first 4 assets
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, asset in enumerate(assets[:4]):
            ax = axes[i]
            
            for model_name, metrics in self.results.items():
                if asset in metrics['price_series']:
                    prices = metrics['price_series'][asset]
                    ax.plot(prices, label=model_name, marker='o', markersize=3)
            
            # Plot ground truth if available
            if asset in self.ground_truth_prices:
                truth = self.ground_truth_prices[asset]
                ax.plot(truth[:len(prices)], label='Ground Truth', 
                       linestyle='--', color='black', linewidth=2)
            
            ax.set_title(f'{asset} Price Evolution')
            ax.set_xlabel('Slot')
            ax.set_ylabel('Price')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def detect_stablecoins(self, threshold: float = 0.01) -> Dict[str, bool]:
        """
        Detect which assets behave like stablecoins across all models.
        
        Args:
            threshold: Relative volatility threshold for stablecoin classification
            
        Returns:
            Dict of asset -> is_stablecoin
        """
        stablecoin_votes = defaultdict(list)
        
        for model_name, metrics in self.results.items():
            for asset, asset_metrics in metrics['asset_metrics'].items():
                rel_vol = asset_metrics.get('avg_relative_volatility', float('inf'))
                stablecoin_votes[asset].append(rel_vol < threshold)
        
        # Asset is stablecoin if majority of models agree
        stablecoins = {}
        for asset, votes in stablecoin_votes.items():
            stablecoins[asset] = sum(votes) > len(votes) / 2
        
        return stablecoins
    
    def consistency_score(self, model_name: str) -> float:
        """
        Calculate consistency score based on arbitrage opportunities.
        Lower score = more consistent pricing.
        """
        if model_name not in self.results:
            return float('inf')
        
        # Simple consistency check: for each slot, check if A->B->C path
        # gives same price as direct A->C (if both exist)
        # This is a simplified version - full implementation would need trade graph
        
        # For now, return relative volatility as proxy for consistency
        metrics = self.results[model_name]
        if not metrics['asset_metrics']:
            return 0.0
        
        all_rel_vols = [am['avg_relative_volatility'] 
                       for am in metrics['asset_metrics'].values()]
        return np.mean(all_rel_vols)


def create_realistic_trade_data(n_slots: int = 100) -> List[List[Dict]]:
    """
    Create realistic synthetic trade data for testing.
    
    Args:
        n_slots: Number of time slots to generate
        
    Returns:
        List of trade slots, each containing list of trades
    """
    np.random.seed(42)  # For reproducibility
    
    # Define asset universe
    stablecoins = ['USDC', 'USDT', 'DAI']
    major_coins = ['BTC', 'ETH', 'SOL', 'ADA']
    meme_coins = ['DOGE', 'SHIB', 'PEPE', 'BONK']
    long_tail = [f'TOKEN{i}' for i in range(1, 11)]
    
    all_assets = stablecoins + major_coins + meme_coins + long_tail
    
    # Initial prices (USDC = 1.0)
    prices = {
        'USDC': 1.0, 'USDT': 0.9999, 'DAI': 1.001,
        'BTC': 35000, 'ETH': 2200, 'SOL': 180, 'ADA': 0.45,
        'DOGE': 0.08, 'SHIB': 0.000012, 'PEPE': 0.0000008, 'BONK': 0.000003
    }
    
    # Add random prices for long tail
    for token in long_tail:
        prices[token] = np.random.uniform(0.01, 10.0)
    
    trade_slots = []
    
    for slot in range(n_slots):
        slot_trades = []
        
        # Generate trades for this slot
        n_trades = np.random.poisson(15)  # Average 15 trades per slot
        
        for _ in range(n_trades):
            # Pick trade type based on probabilities
            trade_type = np.random.choice(['stable_major', 'major_major', 'major_meme', 'long_tail'], 
                                        p=[0.4, 0.3, 0.2, 0.1])
            
            if trade_type == 'stable_major':
                asset_in = np.random.choice(stablecoins)
                asset_out = np.random.choice(major_coins)
                volume_usd = np.random.uniform(1000, 50000)
                
            elif trade_type == 'major_major':
                assets = np.random.choice(major_coins, 2, replace=False)
                asset_in, asset_out = assets[0], assets[1]
                volume_usd = np.random.uniform(500, 20000)
                
            elif trade_type == 'major_meme':
                asset_in = np.random.choice(major_coins + stablecoins)
                asset_out = np.random.choice(meme_coins)
                volume_usd = np.random.uniform(100, 5000)
                
            else:  # long_tail
                asset_in = np.random.choice(all_assets[:-5])  # Exclude some long tail
                asset_out = np.random.choice(long_tail)
                volume_usd = np.random.uniform(50, 1000)
            
            # Calculate amounts based on current prices
            price_ratio = prices[asset_out] / prices[asset_in]
            amount_in = volume_usd / prices[asset_in]
            
            # Add some noise to the price (market impact, spreads)
            noise_factor = 1 + np.random.normal(0, 0.002)  # 0.2% noise
            if asset_out in stablecoins:
                noise_factor = 1 + np.random.normal(0, 0.0005)  # Less noise for stables
            
            amount_out = amount_in * price_ratio * noise_factor
            
            slot_trades.append({
                'asset_in': asset_in,
                'amount_in': amount_in,
                'asset_out': asset_out,
                'amount_out': amount_out
            })
            
            # Update prices slightly for next trade (momentum)
            if np.random.random() < 0.3:  # 30% chance of price update
                if asset_out not in stablecoins:
                    momentum = np.random.normal(1.0, 0.005)
                    prices[asset_out] *= momentum
        
        # Add some random price drift
        for asset in major_coins + meme_coins:
            if np.random.random() < 0.1:  # 10% chance of significant move
                drift = np.random.normal(1.0, 0.02)
                prices[asset] *= drift
        
        trade_slots.append(slot_trades)
    
    return trade_slots


def create_ground_truth_prices(trade_slots: List[List[Dict]]) -> Dict[str, List[float]]:
    """
    Create 'ground truth' prices by running a simple VWAP calculation.
    This simulates having an external price oracle.
    """
    ground_truth = defaultdict(list)
    current_prices = {'USDC': 1.0}  # Start with USDC = 1
    
    for slot_trades in trade_slots:
        # Calculate VWAP for each asset in this slot
        slot_vwap = defaultdict(lambda: {'total_value': 0.0, 'total_volume': 0.0})
        
        for trade in slot_trades:
            asset_in = trade['asset_in']
            asset_out = trade['asset_out']
            amount_in = trade['amount_in']
            amount_out = trade['amount_out']
            
            # Calculate implied prices
            if asset_in == 'USDC':
                price_out = amount_in / amount_out
                slot_vwap[asset_out]['total_value'] += price_out * amount_out
                slot_vwap[asset_out]['total_volume'] += amount_out
            elif asset_out == 'USDC':
                price_in = amount_out / amount_in
                slot_vwap[asset_in]['total_value'] += price_in * amount_in
                slot_vwap[asset_in]['total_volume'] += amount_in
        
        # Update prices with VWAP
        for asset, vwap_data in slot_vwap.items():
            if vwap_data['total_volume'] > 0:
                new_price = vwap_data['total_value'] / vwap_data['total_volume']
                # Smooth update
                old_price = current_prices.get(asset, new_price)
                current_prices[asset] = 0.8 * old_price + 0.2 * new_price
        
        # Record current prices
        for asset, price in current_prices.items():
            ground_truth[asset].append(price)
    
    return dict(ground_truth)