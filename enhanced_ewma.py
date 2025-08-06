import math
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum

@dataclass
class EnhancedPriceInfo:
    """Enhanced container for price information with volatility tracking."""
    price: float
    confidence: float
    last_updated_slot: int
    trade_count: int
    volatility: float
    volatility_history: deque  # Rolling window for volatility calculation
    volume_weighted_price: float  # VWAP component
    is_stablecoin: bool = False
    stablecoin_confidence: float = 0.0

class AssetClassification(Enum):
    STABLECOIN = "stablecoin"
    MAJOR = "major"
    LONGTAIL = "longtail"

class EnhancedEWMAPriceSolver:
    """
    Enhanced EWMA pricing engine with automatic stablecoin detection,
    volume weighting, and improved pathfinding.
    """
    
    def __init__(self, 
                 base_asset: str = "USDC",
                 volatility_window: int = 50,
                 stablecoin_threshold: float = 0.005):
        """
        Initialize the enhanced EWMA price solver.
        
        Args:
            base_asset: The reference asset (always price = 1.0)
            volatility_window: Window size for volatility estimation
            stablecoin_threshold: Relative volatility threshold for stablecoin detection
        """
        self.base_asset = base_asset
        self.current_slot = 0
        self.volatility_window = volatility_window
        self.stablecoin_threshold = stablecoin_threshold
        
        # Dynamic asset classification based on observed behavior
        self.asset_configs = {
            # Will be populated dynamically based on trading patterns
        }
        
        # Price state for all assets
        self.prices: Dict[str, EnhancedPriceInfo] = {
            base_asset: EnhancedPriceInfo(
                price=1.0, 
                confidence=1.0, 
                last_updated_slot=0, 
                trade_count=0, 
                volatility=0.0,
                volatility_history=deque(maxlen=volatility_window),
                volume_weighted_price=1.0,
                is_stablecoin=True,
                stablecoin_confidence=1.0
            )
        }
        
        # Enhanced trade graph with volume information
        self.trade_graph = defaultdict(dict)  # {from_asset: {to_asset: (price, volume, slot)}}
        self.graph_history_length = 20  # Keep more history for better pathfinding
        
        # Volume tracking for better weighting
        self.asset_volumes = defaultdict(lambda: deque(maxlen=volatility_window))
        
    def _classify_asset(self, asset: str) -> AssetClassification:
        """Dynamically classify asset based on observed behavior."""
        if asset not in self.prices:
            return AssetClassification.LONGTAIL
        
        price_info = self.prices[asset]
        
        # Check if it's a stablecoin
        if price_info.is_stablecoin:
            return AssetClassification.STABLECOIN
        
        # Check if it's a major asset (high confidence, many trades)
        if (price_info.confidence > 0.8 and 
            price_info.trade_count > 100 and 
            price_info.volatility < 0.1):
            return AssetClassification.MAJOR
        
        return AssetClassification.LONGTAIL
    
    def _detect_stablecoin(self, asset: str) -> bool:
        """
        Detect if an asset is a stablecoin based on price stability.
        Uses rolling volatility and price level analysis.
        """
        if asset not in self.prices:
            return False
        
        price_info = self.prices[asset]
        
        # Need sufficient history for detection
        if len(price_info.volatility_history) < self.volatility_window // 2:
            # Use name-based heuristics for new assets
            stable_names = ['USDC', 'USDT', 'DAI', 'BUSD', 'FRAX', 'TUSD']
            if any(name in asset.upper() for name in stable_names):
                return True
            return False
        
        # Calculate relative volatility over the window
        vol_array = np.array(price_info.volatility_history)
        if len(vol_array) == 0:
            return False
        
        mean_vol = np.mean(vol_array)
        
        # Additional checks for stablecoin behavior
        price_near_dollar = 0.8 <= price_info.price <= 1.2  # Near $1
        low_volatility = mean_vol < self.stablecoin_threshold
        
        # Update stablecoin confidence
        if low_volatility and price_near_dollar:
            price_info.stablecoin_confidence = min(1.0, price_info.stablecoin_confidence + 0.1)
        else:
            price_info.stablecoin_confidence = max(0.0, price_info.stablecoin_confidence - 0.05)
        
        # Asset is stablecoin if confidence is high enough
        is_stable = price_info.stablecoin_confidence > 0.7
        price_info.is_stablecoin = is_stable
        
        return is_stable
    
    def _get_alpha_for_asset(self, asset: str, volume_factor: float = 1.0) -> float:
        """
        Get adaptive alpha based on asset classification and current volume.
        
        Args:
            asset: Asset name
            volume_factor: Multiplier based on trade volume (higher = more responsive)
            
        Returns:
            Alpha value for EWMA update
        """
        classification = self._classify_asset(asset)
        base_alpha = 0.2  # Default
        
        if classification == AssetClassification.STABLECOIN:
            base_alpha = 0.02  # Very slow for stablecoins
        elif classification == AssetClassification.MAJOR:
            base_alpha = 0.15  # Moderate for major assets
        else:  # LONGTAIL
            base_alpha = 0.3   # Fast for long-tail assets
        
        # Adjust based on volume (more volume = more responsive, but capped)
        volume_adjusted = base_alpha * (1 + 0.5 * math.log(1 + volume_factor))
        
        # Cap the alpha to prevent over-reaction
        max_alpha = 0.5 if classification != AssetClassification.STABLECOIN else 0.1
        return min(volume_adjusted, max_alpha)
    
    def _calculate_volume_weighted_price(self, asset: str, trades: List[Dict]) -> Tuple[Optional[float], float]:
        """
        Calculate volume-weighted average price for an asset against the base currency.
        
        Returns:
            (vwap_price, total_volume) or (None, 0.0) if no valid trades
        """
        total_value = 0.0
        total_volume = 0.0
        
        for trade in trades:
            asset_in = trade["asset_in"]
            asset_out = trade["asset_out"]
            amount_in = trade["amount_in"]
            amount_out = trade["amount_out"]
            
            if amount_in <= 0 or amount_out <= 0:
                continue
            
            # Direct trades against base asset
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
        
        if total_volume == 0:
            return None, 0.0
        
        return total_value / total_volume, total_volume
    
    def _find_path_to_base(self, asset: str, max_hops: int = 3) -> Optional[List[Tuple[str, float, float]]]:
        """
        Find shortest volume-weighted path from asset to base currency.
        
        Args:
            asset: Starting asset
            max_hops: Maximum number of hops allowed
            
        Returns:
            List of (asset, price_ratio, volume) tuples representing the path,
            or None if no path found
        """
        if asset == self.base_asset:
            return [(asset, 1.0, float('inf'))]
        
        # BFS with volume weighting
        queue = deque([(asset, [(asset, 1.0, float('inf'))], 0)])
        visited = {asset}
        min_slot = self.current_slot - self.graph_history_length
        
        while queue:
            current_asset, path, hops = queue.popleft()
            
            if hops >= max_hops:
                continue
            
            # Check direct connections
            for next_asset, (price, volume, slot) in self.trade_graph[current_asset].items():
                if slot < min_slot:  # Skip stale data
                    continue
                
                if next_asset == self.base_asset:
                    # Found path to base
                    return path + [(next_asset, price, volume)]
                
                if next_asset not in visited:
                    visited.add(next_asset)
                    new_path = path + [(next_asset, price, volume)]
                    queue.append((next_asset, new_path, hops + 1))
            
            # Also check reverse connections
            for from_asset, connections in self.trade_graph.items():
                if current_asset in connections and from_asset not in visited:
                    price, volume, slot = connections[current_asset]
                    if slot >= min_slot:
                        if from_asset == self.base_asset:
                            return path + [(from_asset, 1.0 / price, volume)]
                        
                        visited.add(from_asset)
                        new_path = path + [(from_asset, 1.0 / price, volume)]
                        queue.append((from_asset, new_path, hops + 1))
        
        return None
    
    def _propagate_price_via_path(self, path: List[Tuple[str, float, float]]) -> Optional[Tuple[float, float]]:
        """
        Calculate price by propagating along a path, with confidence weighting.
        
        Returns:
            (final_price, confidence) or None if path invalid
        """
        if not path or len(path) < 2:
            return None
        
        cumulative_price = 1.0
        min_volume = float('inf')
        
        # Propagate price along path
        for i in range(1, len(path)):
            _, price_ratio, volume = path[i]
            cumulative_price *= price_ratio
            min_volume = min(min_volume, volume)
        
        # Final price in base currency terms
        if path[-1][0] == self.base_asset:
            final_price = cumulative_price
        else:
            # Need to get base price for final asset
            final_asset = path[-1][0]
            if final_asset in self.prices:
                final_price = cumulative_price * self.prices[final_asset].price
            else:
                return None
        
        # Confidence decreases with path length and low volume
        path_length = len(path) - 1
        confidence = min_volume / (100.0 * path_length**2)  # Heuristic
        confidence = min(0.8, confidence)  # Cap at 0.8 for path-based prices
        
        return final_price, confidence
    
    def _update_trade_graph(self, trades: List[Dict]) -> None:
        """Update the trade graph with volume information."""
        for trade in trades:
            asset_in = trade["asset_in"]
            asset_out = trade["asset_out"]
            amount_in = trade["amount_in"]
            amount_out = trade["amount_out"]
            
            if amount_in <= 0 or amount_out <= 0:
                continue
            
            price = amount_out / amount_in
            volume = math.sqrt(amount_in * amount_out)  # Geometric mean as volume proxy
            
            self.trade_graph[asset_in][asset_out] = (price, volume, self.current_slot)
        
        # Clean old entries
        min_slot = self.current_slot - self.graph_history_length
        for from_asset in list(self.trade_graph.keys()):
            for to_asset in list(self.trade_graph[from_asset].keys()):
                if self.trade_graph[from_asset][to_asset][2] < min_slot:
                    del self.trade_graph[from_asset][to_asset]
            if not self.trade_graph[from_asset]:
                del self.trade_graph[from_asset]
    
    def _update_asset_price(self, asset: str, trades: List[Dict]) -> None:
        """Update price for a specific asset with enhanced logic."""
        if asset == self.base_asset:
            return  # Base asset is always 1.0
        
        # Try direct VWAP first
        vwap_price, volume = self._calculate_volume_weighted_price(asset, trades)
        
        # If no direct trades, try path propagation
        if vwap_price is None:
            path = self._find_path_to_base(asset)
            if path:
                path_result = self._propagate_price_via_path(path)
                if path_result:
                    vwap_price, path_confidence = path_result
                    volume = 100.0  # Default volume for path-based prices
        
        if vwap_price is None:
            return  # Cannot price this asset
        
        # Get or create price info
        old_info = self.prices.get(asset, EnhancedPriceInfo(
            price=vwap_price,
            confidence=0.1,
            last_updated_slot=0,
            trade_count=0,
            volatility=0.5,
            volatility_history=deque(maxlen=self.volatility_window),
            volume_weighted_price=vwap_price
        ))
        
        # Detect if this is a stablecoin
        self._detect_stablecoin(asset)
        
        # Calculate volume factor for alpha adjustment
        volume_factor = math.log(1 + volume / 1000.0)
        alpha = self._get_alpha_for_asset(asset, volume_factor)
        
        # EWMA update
        if old_info.trade_count == 0:
            new_price = vwap_price
        else:
            new_price = alpha * vwap_price + (1 - alpha) * old_info.price
        
        # Update volatility
        if old_info.trade_count > 0:
            price_change = abs((vwap_price - old_info.price) / old_info.price)
            old_info.volatility_history.append(price_change)
            
            if len(old_info.volatility_history) > 5:
                new_volatility = np.std(old_info.volatility_history)
            else:
                new_volatility = alpha * old_info.volatility + (1 - alpha) * price_change
        else:
            new_volatility = 0.1
            old_info.volatility_history.append(0.0)
        
        # Update confidence
        confidence_boost = 0.1 * math.log(1 + volume / 100.0)
        max_confidence = 0.95 if not old_info.is_stablecoin else 0.99
        new_confidence = min(max_confidence, old_info.confidence + confidence_boost)
        
        # Update volume tracking
        self.asset_volumes[asset].append(volume)
        
        # Store updated info
        self.prices[asset] = EnhancedPriceInfo(
            price=new_price,
            confidence=new_confidence,
            last_updated_slot=self.current_slot,
            trade_count=old_info.trade_count + 1,
            volatility=new_volatility,
            volatility_history=old_info.volatility_history,
            volume_weighted_price=vwap_price,
            is_stablecoin=old_info.is_stablecoin,
            stablecoin_confidence=old_info.stablecoin_confidence
        )
    
    def update_prices(self, trades: List[Dict]) -> Dict[str, Tuple[float, float]]:
        """
        Update prices based on new slot of trades.
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Dictionary of asset -> (price_vs_base, error_estimate)
        """
        self.current_slot += 1
        
        # Update trade graph
        self._update_trade_graph(trades)
        
        # Get all assets in this slot
        assets_in_slot = set()
        for trade in trades:
            assets_in_slot.add(trade["asset_in"])
            assets_in_slot.add(trade["asset_out"])
        
        # Update prices for all assets
        for asset in assets_in_slot:
            self._update_asset_price(asset, trades)
        
        # Return results with error estimates
        result = {}
        for asset, price_info in self.prices.items():
            # Error estimate based on volatility and confidence
            base_error = price_info.volatility / math.sqrt(price_info.confidence + 0.01)
            
            # Additional error for path-based prices
            if asset != self.base_asset and price_info.trade_count < 5:
                base_error *= 2.0
            
            result[asset] = (price_info.price, base_error)
        
        return result
    
    def get_current_prices(self) -> Dict[str, Tuple[float, float]]:
        """Get current prices for all known assets."""
        result = {}
        for asset, price_info in self.prices.items():
            error_estimate = price_info.volatility / math.sqrt(price_info.confidence + 0.01)
            result[asset] = (price_info.price, error_estimate)
        return result
    
    def get_asset_info(self, asset: str) -> Optional[Dict]:
        """Get detailed info about an asset."""
        if asset not in self.prices:
            return None
        
        price_info = self.prices[asset]
        classification = self._classify_asset(asset)
        
        return {
            "asset": asset,
            "classification": classification.value,
            "price": price_info.price,
            "confidence": price_info.confidence,
            "volatility": price_info.volatility,
            "trade_count": price_info.trade_count,
            "last_updated": price_info.last_updated_slot,
            "is_stablecoin": price_info.is_stablecoin,
            "stablecoin_confidence": price_info.stablecoin_confidence,
            "volume_weighted_price": price_info.volume_weighted_price,
            "slots_since_update": self.current_slot - price_info.last_updated_slot
        }
    
    def get_stablecoins(self) -> List[str]:
        """Get list of detected stablecoins."""
        return [asset for asset, info in self.prices.items() if info.is_stablecoin]


# Demo function
def demo_enhanced_ewma():
    """Demonstrate the enhanced EWMA solver."""
    solver = EnhancedEWMAPriceSolver()
    
    print("=== Enhanced EWMA Price Solver Demo ===\n")
    
    # Create sample trades with realistic stablecoin behavior
    trades_slot1 = [
        # Stablecoin trades (should be detected as stable)
        {"asset_in": "USDC", "amount_in": 10000, "asset_out": "USDT", "amount_out": 9998},
        {"asset_in": "USDT", "amount_in": 5000, "asset_out": "USDC", "amount_out": 5001},
        
        # Major coin trades
        {"asset_in": "USDC", "amount_in": 50000, "asset_out": "BTC", "amount_out": 1.25},
        {"asset_in": "BTC", "amount_in": 0.5, "asset_out": "USDC", "amount_out": 20000},
        
        # Long tail trades
        {"asset_in": "DOGE", "amount_in": 10000, "asset_out": "USDC", "amount_out": 800},
        {"asset_in": "NEWTOKEN", "amount_in": 1000, "asset_out": "BTC", "amount_out": 0.002},
    ]
    
    print("Slot 1 trades:")
    for trade in trades_slot1:
        print(f"  {trade['amount_in']} {trade['asset_in']} -> {trade['amount_out']} {trade['asset_out']}")
    
    prices1 = solver.update_prices(trades_slot1)
    print("\nPrices after Slot 1:")
    for asset, (price, error) in sorted(prices1.items()):
        info = solver.get_asset_info(asset)
        classification = info['classification'] if info else 'unknown'
        is_stable = info['is_stablecoin'] if info else False
        stable_conf = info['stablecoin_confidence'] if info else 0
        print(f"  {asset} ({classification}): ${price:.6f} ± {error:.4f} [stable: {is_stable}, conf: {stable_conf:.2f}]")
    
    print(f"\nDetected stablecoins: {solver.get_stablecoins()}")

if __name__ == "__main__":
    demo_enhanced_ewma()