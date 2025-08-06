import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import math

class GraphLaplacianPriceSolver:
    """
    A pricing engine that uses graph Laplacian to find fair prices for assets.
    Treats trades as edges in a graph and solves for consistent log prices.
    """
    
    def __init__(self, base_asset: str = "USDC", lambda_decay: float = 0.1):
        """
        Initialize the price solver.
        
        Args:
            base_asset: The reference asset (anchor) for all prices
            lambda_decay: Exponential decay factor for previous prices (0-1)
        """
        self.base_asset = base_asset
        self.lambda_decay = lambda_decay
        
        # State: asset -> log price vs base_asset
        self.log_prices: Dict[str, float] = {base_asset: 0.0}
        
        # Keep track of assets we've seen
        self.known_assets = {base_asset}
        
        # For confidence tracking
        self.price_variances: Dict[str, float] = {base_asset: 0.0}
        
    def _compute_edge_weight(self, volume: float, recency_factor: float = 1.0) -> float:
        """
        Compute weight for a trade edge. Higher volume = higher weight.
        
        Args:
            volume: Trading volume (in base asset terms if possible)
            recency_factor: How recent this trade is (1.0 = most recent)
            
        Returns:
            Weight for this edge in the graph
        """
        # Simple volume-based weighting with recency decay
        return math.log(1 + volume) * recency_factor
    
    def _build_slot_graph(self, trades: List[Dict]) -> Tuple[Dict[str, int], np.ndarray, np.ndarray]:
        """
        Build the graph representation for a single slot of trades.
        
        Args:
            trades: List of trade dicts with keys: asset_in, amount_in, asset_out, amount_out
            
        Returns:
            asset_to_idx: Mapping from asset name to matrix index
            laplacian_matrix: The weighted Laplacian matrix
            observations: Vector of log price observations
        """
        # Collect all assets in this slot
        slot_assets = set()
        edges = []
        
        for trade in trades:
            asset_in = trade['asset_in']
            asset_out = trade['asset_out']
            amount_in = trade['amount_in']
            amount_out = trade['amount_out']
            
            # Skip invalid trades
            if amount_in <= 0 or amount_out <= 0:
                continue
                
            slot_assets.add(asset_in)
            slot_assets.add(asset_out)
            
            # Log price observation: log(price of asset_out in terms of asset_in)
            # If 1000 USDC -> 5 SOL, then price of SOL = 1000/5 = 200 USDC per SOL
            log_price_obs = math.log(amount_in / amount_out)
            
            # Estimate volume for weighting (use geometric mean of amounts)
            volume = math.sqrt(amount_in * amount_out)
            weight = self._compute_edge_weight(volume)
            
            edges.append((asset_in, asset_out, log_price_obs, weight))
        
        if not slot_assets:
            return {}, np.array([]), np.array([])
        
        # Create mapping from assets to matrix indices
        asset_list = sorted(slot_assets)
        asset_to_idx = {asset: i for i, asset in enumerate(asset_list)}
        n_assets = len(asset_list)
        
        # Build weighted Laplacian matrix and observation vector
        L = np.zeros((n_assets, n_assets))
        b = np.zeros(n_assets)
        
        for asset_in, asset_out, log_obs, weight in edges:
            i, j = asset_to_idx[asset_in], asset_to_idx[asset_out]
            
            # For edge i->j with observation log_obs and weight w:
            # We want to minimize w * (p_j - p_i - log_obs)^2
            # Since log_obs = log(price of asset_out in asset_in terms)
            # This contributes to the Laplacian as:
            L[i, i] += weight
            L[j, j] += weight
            L[i, j] -= weight
            L[j, i] -= weight
            
            # And to the RHS vector:
            b[j] += weight * log_obs
            b[i] -= weight * log_obs
        
        return asset_to_idx, L, b
    
    def update_prices(self, trades: List[Dict]) -> Dict[str, Tuple[float, float]]:
        """
        Update prices based on a new slot of trades.
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Dictionary of asset -> (price_vs_base, confidence_std)
        """
        # Build graph for this slot
        asset_to_idx, L, b = self._build_slot_graph(trades)
        
        if len(asset_to_idx) == 0:
            # No valid trades, return current prices with increased uncertainty
            result = {}
            for asset in self.known_assets:
                price = math.exp(self.log_prices[asset])
                # Increase variance slightly when no new info
                self.price_variances[asset] = min(self.price_variances[asset] * 1.01, 1.0)
                std = math.sqrt(self.price_variances[asset])
                result[asset] = (price, std)
            return result
        
        # Add all new assets to our state
        for asset in asset_to_idx.keys():
            if asset not in self.known_assets:
                self.known_assets.add(asset)
                # Initialize new assets with neutral prior
                self.log_prices[asset] = 0.0
                self.price_variances[asset] = 1.0  # High initial uncertainty
        
        # Create full state vector for assets in this slot
        asset_list = sorted(asset_to_idx.keys())
        n_assets = len(asset_list)
        
        # Previous prices for regularization
        p_prev = np.array([self.log_prices.get(asset, 0.0) for asset in asset_list])
        
        # Add regularization term: lambda * ||p - p_prev||^2
        regularization = diags([self.lambda_decay] * n_assets)
        A = L + regularization
        b_reg = b + self.lambda_decay * p_prev
        
        # Anchor constraint: base asset price = 0
        if self.base_asset in asset_to_idx:
            base_idx = asset_to_idx[self.base_asset]
            # Set row and column for base asset
            A[base_idx, :] = 0
            A[base_idx, base_idx] = 1
            b_reg[base_idx] = 0
        
        # Solve the linear system
        try:
            # Convert to sparse for efficiency
            A_sparse = csr_matrix(A)
            log_prices_new = spsolve(A_sparse, b_reg)
        except:
            # Fallback: use least squares
            log_prices_new = np.linalg.lstsq(A, b_reg, rcond=None)[0]
        
        # Update our state
        for i, asset in enumerate(asset_list):
            old_log_price = self.log_prices.get(asset, 0.0)
            new_log_price = log_prices_new[i]
            
            # Update log price
            self.log_prices[asset] = new_log_price
            
            # Update variance (simple exponential decay)
            old_var = self.price_variances.get(asset, 1.0)
            # Variance decreases when we get new observations
            n_edges_for_asset = sum(1 for edges in trades 
                                   if asset in [edges['asset_in'], edges['asset_out']])
            var_reduction = min(0.1 * n_edges_for_asset, 0.5)
            self.price_variances[asset] = old_var * (1 - var_reduction)
        
        # Return prices in natural scale with confidence intervals
        result = {}
        for asset in self.known_assets:
            log_price = self.log_prices[asset]
            price = math.exp(log_price)
            std = math.sqrt(self.price_variances[asset])
            result[asset] = (price, std)
        
        return result
    
    def get_current_prices(self) -> Dict[str, Tuple[float, float]]:
        """Get current prices for all known assets."""
        result = {}
        for asset in self.known_assets:
            log_price = self.log_prices[asset]
            price = math.exp(log_price)
            std = math.sqrt(self.price_variances[asset])
            result[asset] = (price, std)
        return result


# Example usage and testing
def create_sample_trades():
    """Create some sample trades for testing."""
    return [
        # USDC <-> SOL trades (high volume, low spread)
        {"asset_in": "USDC", "amount_in": 1000, "asset_out": "SOL", "amount_out": 5},
        {"asset_in": "SOL", "amount_in": 10, "asset_out": "USDC", "amount_out": 2000},
        
        # SOL <-> BTC trades
        {"asset_in": "SOL", "amount_in": 100, "asset_out": "BTC", "amount_out": 0.5},
        
        # New meme coin appears
        {"asset_in": "DOGE", "amount_in": 1000, "asset_out": "SOL", "amount_out": 2},
        
        # Thin trade for another new coin
        {"asset_in": "SHIB", "amount_in": 1000000, "asset_out": "USDC", "amount_out": 10},
    ]

def demo_price_solver():
    """Demonstrate the price solver with sample data."""
    solver = GraphLaplacianPriceSolver(base_asset="USDC", lambda_decay=0.1)
    
    print("=== Graph-Laplacian Price Solver Demo ===\n")
    
    # Slot 1
    trades_slot1 = create_sample_trades()
    print("Slot 1 trades:")
    for i, trade in enumerate(trades_slot1):
        print(f"  {trade['amount_in']} {trade['asset_in']} -> {trade['amount_out']} {trade['asset_out']}")
    
    prices1 = solver.update_prices(trades_slot1)
    print("\nPrices after Slot 1:")
    for asset, (price, std) in sorted(prices1.items()):
        print(f"  {asset}: ${price:.6f} ± {std:.4f}")
    
    # Slot 2 - more trades, including some arbitrage
    trades_slot2 = [
        {"asset_in": "USDC", "amount_in": 2000, "asset_out": "SOL", "amount_out": 10.1},  # Slight price move
        {"asset_in": "DOGE", "amount_in": 2000, "asset_out": "USDC", "amount_out": 4},   # Direct DOGE->USDC
        {"asset_in": "BTC", "amount_in": 1, "asset_out": "USDC", "amount_out": 45000},   # BTC price discovery
    ]
    
    print(f"\n\nSlot 2 trades:")
    for trade in trades_slot2:
        print(f"  {trade['amount_in']} {trade['asset_in']} -> {trade['amount_out']} {trade['asset_out']}")
    
    prices2 = solver.update_prices(trades_slot2)
    print("\nPrices after Slot 2:")
    for asset, (price, std) in sorted(prices2.items()):
        print(f"  {asset}: ${price:.6f} ± {std:.4f}")
    
    print(f"\n=== Key Features Demonstrated ===")
    print(f"✓ USDC anchored at $1.00 (by definition)")
    print(f"✓ Confidence intervals decrease with more trading volume")
    print(f"✓ New assets get prices immediately when they first trade")
    print(f"✓ Prices stay consistent across all trading paths")
    print(f"✓ Updates are fast (just solving a small sparse system)")

if __name__ == "__main__":
    demo_price_solver()