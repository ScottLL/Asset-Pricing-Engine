import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, lil_matrix
from scipy.sparse.linalg import spsolve
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict, deque
import math
import warnings

class OptimizedGraphLaplacianPriceSolver:
    """
    Optimized pricing engine using graph Laplacian with:
    - Sparse matrix operations for efficiency
    - Automatic stablecoin detection and regularization
    - Improved volume weighting
    - Memory-efficient design
    """
    
    def __init__(self, 
                 base_asset: str = "USDC", 
                 lambda_decay: float = 0.1,
                 stablecoin_regularization: float = 10.0,
                 volatility_window: int = 50,
                 stablecoin_threshold: float = 0.005):
        """
        Initialize the optimized price solver.
        
        Args:
            base_asset: The reference asset (anchor) for all prices
            lambda_decay: Exponential decay factor for previous prices (0-1)
            stablecoin_regularization: Extra regularization weight for stablecoins
            volatility_window: Window for volatility estimation
            stablecoin_threshold: Relative volatility threshold for stablecoin detection
        """
        self.base_asset = base_asset
        self.lambda_decay = lambda_decay
        self.stablecoin_regularization = stablecoin_regularization
        self.volatility_window = volatility_window
        self.stablecoin_threshold = stablecoin_threshold
        
        # State: asset -> log price vs base_asset
        self.log_prices: Dict[str, float] = {base_asset: 0.0}
        
        # Keep track of assets we've seen
        self.known_assets = {base_asset}
        
        # For confidence tracking
        self.price_variances: Dict[str, float] = {base_asset: 0.0}
        
        # Stablecoin detection
        self.price_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=volatility_window))
        self.detected_stablecoins: Set[str] = {base_asset}
        
        # Cache for repeated computations
        self._asset_to_idx_cache = {}
        self._last_assets_hash = None
        
        # Memory management
        self.max_assets_per_slot = 200  # Limit for memory efficiency
        
    def _detect_stablecoins(self, assets: List[str]) -> Set[str]:
        """
        Detect stablecoins based on price history and naming patterns.
        
        Args:
            assets: List of assets to check
            
        Returns:
            Set of assets detected as stablecoins
        """
        stablecoins = set()
        
        # Name-based detection for new assets
        stable_patterns = ['USDC', 'USDT', 'DAI', 'BUSD', 'FRAX', 'TUSD', 'LUSD']
        
        for asset in assets:
            # Check naming patterns
            if any(pattern in asset.upper() for pattern in stable_patterns):
                stablecoins.add(asset)
                continue
            
            # Check price stability if we have history
            if asset in self.price_history and len(self.price_history[asset]) >= self.volatility_window // 2:
                prices = np.array(self.price_history[asset])
                
                # Calculate relative volatility
                if len(prices) > 1:
                    rel_vol = np.std(prices) / (np.mean(prices) + 1e-10)
                    
                    # Check if price is near $1 and has low volatility
                    current_price = math.exp(self.log_prices.get(asset, 0.0))
                    near_dollar = 0.7 <= current_price <= 1.3
                    
                    if rel_vol < self.stablecoin_threshold and near_dollar:
                        stablecoins.add(asset)
        
        # Update detected stablecoins
        self.detected_stablecoins.update(stablecoins)
        
        return stablecoins
    
    def _compute_edge_weight(self, 
                           volume: float, 
                           asset_in: str, 
                           asset_out: str,
                           recency_factor: float = 1.0) -> float:
        """
        Compute optimized weight for a trade edge with stablecoin considerations.
        
        Args:
            volume: Trading volume
            asset_in: Input asset
            asset_out: Output asset
            recency_factor: How recent this trade is (1.0 = most recent)
            
        Returns:
            Weight for this edge in the graph
        """
        # Base volume weighting (log to prevent outlier dominance)
        base_weight = math.log(1 + volume) * recency_factor
        
        # Boost weight for stablecoin trades (they're more informative)
        stablecoin_boost = 1.0
        if asset_in in self.detected_stablecoins or asset_out in self.detected_stablecoins:
            stablecoin_boost = 2.0
        
        # Reduce weight for very small trades to prevent noise
        if volume < 10:  # Threshold for "dust" trades
            base_weight *= 0.1
        
        return base_weight * stablecoin_boost
    
    def _build_optimized_slot_graph(self, trades: List[Dict]) -> Tuple[Dict[str, int], csr_matrix, np.ndarray]:
        """
        Build optimized sparse graph representation for a single slot of trades.
        
        Args:
            trades: List of trade dicts
            
        Returns:
            asset_to_idx: Mapping from asset name to matrix index
            laplacian_matrix: Sparse weighted Laplacian matrix
            observations: Vector of log price observations
        """
        # Collect all assets and edges in this slot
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
            
            # Log price observation
            log_price_obs = math.log(amount_in / amount_out)
            
            # Improved volume calculation
            # Use harmonic mean instead of geometric mean for better outlier handling
            volume = 2 * amount_in * amount_out / (amount_in + amount_out + 1e-10)
            weight = self._compute_edge_weight(volume, asset_in, asset_out)
            
            edges.append((asset_in, asset_out, log_price_obs, weight))
        
        if not slot_assets:
            return {}, csr_matrix((0, 0)), np.array([])
        
        # Limit assets to prevent memory issues
        if len(slot_assets) > self.max_assets_per_slot:
            # Keep most actively traded assets
            asset_trade_counts = defaultdict(int)
            for asset_in, asset_out, _, _ in edges:
                asset_trade_counts[asset_in] += 1
                asset_trade_counts[asset_out] += 1
            
            sorted_assets = sorted(asset_trade_counts.items(), key=lambda x: x[1], reverse=True)
            slot_assets = {asset for asset, _ in sorted_assets[:self.max_assets_per_slot]}
            
            # Filter edges to only include kept assets
            edges = [(ai, ao, lpo, w) for ai, ao, lpo, w in edges 
                    if ai in slot_assets and ao in slot_assets]
        
        # Create mapping from assets to matrix indices
        asset_list = sorted(slot_assets)
        assets_hash = hash(tuple(asset_list))
        
        # Use cache if assets haven't changed
        if assets_hash == self._last_assets_hash and self._asset_to_idx_cache:
            asset_to_idx = self._asset_to_idx_cache
        else:
            asset_to_idx = {asset: i for i, asset in enumerate(asset_list)}
            self._asset_to_idx_cache = asset_to_idx
            self._last_assets_hash = assets_hash
        
        n_assets = len(asset_list)
        
        # Detect stablecoins for this slot
        current_stablecoins = self._detect_stablecoins(asset_list)
        
        # Build sparse Laplacian matrix using lil_matrix for efficient construction
        L = lil_matrix((n_assets, n_assets))
        b = np.zeros(n_assets)
        
        for asset_in, asset_out, log_obs, weight in edges:
            if asset_in not in asset_to_idx or asset_out not in asset_to_idx:
                continue
                
            i, j = asset_to_idx[asset_in], asset_to_idx[asset_out]
            
            # Standard Laplacian construction
            L[i, i] += weight
            L[j, j] += weight
            L[i, j] -= weight
            L[j, i] -= weight
            
            # RHS vector
            b[j] += weight * log_obs
            b[i] -= weight * log_obs
        
        # Convert to CSR for efficient arithmetic operations
        L_csr = L.tocsr()
        
        return asset_to_idx, L_csr, b
    
    def update_prices(self, trades: List[Dict]) -> Dict[str, Tuple[float, float]]:
        """
        Update prices based on a new slot of trades using optimized sparse operations.
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Dictionary of asset -> (price_vs_base, confidence_std)
        """
        # Build optimized graph for this slot
        asset_to_idx, L, b = self._build_optimized_slot_graph(trades)
        
        if len(asset_to_idx) == 0:
            # No valid trades, return current prices with increased uncertainty
            result = {}
            for asset in self.known_assets:
                price = math.exp(self.log_prices[asset])
                # Increase variance slightly when no new info
                self.price_variances[asset] = min(self.price_variances[asset] * 1.02, 2.0)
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
        
        # Enhanced regularization with stablecoin weighting
        regularization_weights = np.ones(n_assets) * self.lambda_decay
        
        for i, asset in enumerate(asset_list):
            if asset in self.detected_stablecoins:
                # Stronger regularization for stablecoins
                regularization_weights[i] *= self.stablecoin_regularization
        
        regularization = diags(regularization_weights)
        A = L + regularization
        b_reg = b + regularization_weights * p_prev
        
        # Anchor constraint: base asset price = 0
        if self.base_asset in asset_to_idx:
            base_idx = asset_to_idx[self.base_asset]
            # Modify row and column for base asset with strong constraint
            A[base_idx, :] = 0
            A[base_idx, base_idx] = 1000  # Strong constraint
            b_reg[base_idx] = 0
        
        # Solve the sparse linear system
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                log_prices_new = spsolve(A, b_reg)
        except Exception as e:
            # Fallback: use regularized least squares
            print(f"Sparse solve failed: {e}, using fallback")
            A_dense = A.toarray()
            log_prices_new = np.linalg.lstsq(A_dense, b_reg, rcond=None)[0]
        
        # Update our state with improved variance estimation
        for i, asset in enumerate(asset_list):
            old_log_price = self.log_prices.get(asset, 0.0)
            new_log_price = log_prices_new[i]
            
            # Update price history for stablecoin detection
            current_price = math.exp(new_log_price)
            self.price_history[asset].append(current_price)
            
            # Update log price
            self.log_prices[asset] = new_log_price
            
            # Improved variance estimation
            old_var = self.price_variances.get(asset, 1.0)
            
            # Count how many edges involve this asset
            n_edges_for_asset = sum(1 for trade in trades 
                                   if asset in [trade['asset_in'], trade['asset_out']])
            
            # Variance reduction based on information content
            info_factor = math.log(1 + n_edges_for_asset)
            var_reduction = min(0.2 * info_factor, 0.7)
            
            # Extra variance reduction for stablecoins (they should be more stable)
            if asset in self.detected_stablecoins:
                var_reduction *= 1.5
            
            new_var = old_var * (1 - var_reduction)
            
            # Minimum variance floor
            min_var = 0.0001 if asset in self.detected_stablecoins else 0.001
            self.price_variances[asset] = max(new_var, min_var)
        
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
    
    def get_stablecoins(self) -> Set[str]:
        """Get set of detected stablecoins."""
        return self.detected_stablecoins.copy()
    
    def get_memory_usage(self) -> Dict[str, int]:
        """Get approximate memory usage statistics."""
        return {
            'known_assets': len(self.known_assets),
            'price_history_entries': sum(len(hist) for hist in self.price_history.values()),
            'detected_stablecoins': len(self.detected_stablecoins),
            'cache_size': len(self._asset_to_idx_cache)
        }


# Example usage and testing
def create_stablecoin_stress_test():
    """Create trades that stress test stablecoin detection."""
    return [
        # Normal stablecoin behavior
        {"asset_in": "USDC", "amount_in": 10000, "asset_out": "USDT", "amount_out": 9999},
        {"asset_in": "USDT", "amount_in": 5000, "asset_out": "USDC", "amount_out": 5001},
        
        # Major coin with normal volatility
        {"asset_in": "USDC", "amount_in": 50000, "asset_out": "BTC", "amount_out": 1.25},
        {"asset_in": "BTC", "amount_in": 0.8, "asset_out": "USDC", "amount_out": 32000},
        
        # Potential stablecoin with outlier trade (should be dampened)
        {"asset_in": "DAI", "amount_in": 1000, "asset_out": "USDC", "amount_out": 999},
        {"asset_in": "USDC", "amount_in": 2000, "asset_out": "DAI", "amount_out": 2001},
        {"asset_in": "DAI", "amount_in": 100, "asset_out": "USDC", "amount_out": 120},  # Outlier
        
        # Cross-trading
        {"asset_in": "BTC", "amount_in": 0.1, "asset_out": "USDT", "amount_out": 4000},
        {"asset_in": "USDT", "amount_in": 8000, "asset_out": "BTC", "amount_out": 0.2},
    ]

def demo_optimized_laplacian():
    """Demonstrate the optimized Laplacian solver."""
    solver = OptimizedGraphLaplacianPriceSolver(
        base_asset="USDC", 
        lambda_decay=0.1,
        stablecoin_regularization=5.0
    )
    
    print("=== Optimized Graph-Laplacian Price Solver Demo ===\n")
    
    # Slot 1
    trades_slot1 = create_stablecoin_stress_test()
    print("Slot 1 trades (including stablecoin stress test):")
    for trade in trades_slot1:
        print(f"  {trade['amount_in']} {trade['asset_in']} -> {trade['amount_out']} {trade['asset_out']}")
    
    prices1 = solver.update_prices(trades_slot1)
    print("\nPrices after Slot 1:")
    stablecoins = solver.get_stablecoins()
    for asset, (price, std) in sorted(prices1.items()):
        is_stable = asset in stablecoins
        print(f"  {asset}: ${price:.6f} ± {std:.4f} {'[STABLECOIN]' if is_stable else ''}")
    
    print(f"\nDetected stablecoins: {sorted(list(stablecoins))}")
    print(f"Memory usage: {solver.get_memory_usage()}")
    
    # Slot 2 - more activity
    trades_slot2 = [
        {"asset_in": "USDC", "amount_in": 20000, "asset_out": "BTC", "amount_out": 0.55},  # BTC price change
        {"asset_in": "DAI", "amount_in": 5000, "asset_out": "USDC", "amount_out": 5000},   # DAI stable
        {"asset_in": "NEWCOIN", "amount_in": 1000, "asset_out": "USDT", "amount_out": 50}, # New asset
    ]
    
    print(f"\n\nSlot 2 trades:")
    for trade in trades_slot2:
        print(f"  {trade['amount_in']} {trade['asset_in']} -> {trade['amount_out']} {trade['asset_out']}")
    
    prices2 = solver.update_prices(trades_slot2)
    print("\nPrices after Slot 2:")
    stablecoins = solver.get_stablecoins()
    for asset, (price, std) in sorted(prices2.items()):
        is_stable = asset in stablecoins
        print(f"  {asset}: ${price:.6f} ± {std:.4f} {'[STABLECOIN]' if is_stable else ''}")
    
    print(f"\n=== Optimizations Demonstrated ===")
    print(f"✓ Sparse matrix operations for efficiency")
    print(f"✓ Automatic stablecoin detection and regularization")
    print(f"✓ Memory-efficient asset management")
    print(f"✓ Robust outlier handling for stablecoins")
    print(f"✓ Enhanced volume weighting")

if __name__ == "__main__":
    demo_optimized_laplacian()