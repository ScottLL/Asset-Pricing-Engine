import math
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict, deque
import heapq
from dataclasses import dataclass
from enum import Enum

@dataclass
class PriceInfo:
    """Container for price information with confidence metrics."""
    price: float
    confidence: float  # Higher = more confident (based on trade count and recency)
    last_updated_slot: int
    trade_count: int
    volatility: float  # Rolling standard deviation

class AssetTier(Enum):
    ANCHOR = "anchor"  # Tier A: highly liquid base assets
    LONGTAIL = "longtail"  # Tier B: everything else

class TwoTierEWMAPriceSolver:
    """
    A pricing engine using two-tier EWMA with path propagation.
    Anchor assets get direct EWMA updates, long-tail assets propagate through paths.
    """
    
    def __init__(self, base_asset: str = "USDC"):
        """
        Initialize the two-tier price solver.
        
        Args:
            base_asset: The reference asset (always price = 1.0)
        """
        self.base_asset = base_asset
        self.current_slot = 0
        
        # Define anchor basket (Tier A) - highly liquid assets
        self.anchor_assets = {
            "USDC": {"alpha": 0.9, "target_vol": 0.001},  # Very stable
            "USDT": {"alpha": 0.9, "target_vol": 0.001},  # Very stable  
            "SOL": {"alpha": 0.7, "target_vol": 0.05},    # Moderate volatility
            "BTC": {"alpha": 0.8, "target_vol": 0.03},    # Lower volatility
            "ETH": {"alpha": 0.8, "target_vol": 0.03},    # Lower volatility
        }
        
        # Price state for all assets
        self.prices: Dict[str, PriceInfo] = {
            base_asset: PriceInfo(1.0, 1.0, 0, 0, 0.0)
        }
        
        # Recent trade graph for path finding (last few slots)
        self.trade_graph = defaultdict(dict)  # {from_asset: {to_asset: (price, slot)}}
        self.graph_history_length = 10  # Keep last N slots for pathfinding
        
        # VWAP accumulators for current slot
        self.slot_vwaps = defaultdict(lambda: {"total_value": 0.0, "total_volume": 0.0})
        
    def _get_asset_tier(self, asset: str) -> AssetTier:
        """Determine if asset is anchor or long-tail."""
        return AssetTier.ANCHOR if asset in self.anchor_assets else AssetTier.LONGTAIL
    
    def _calculate_vwap_price(self, asset_in: str, asset_out: str) -> Optional[float]:
        """Calculate VWAP price for a trading pair from current slot data."""
        key = f"{asset_in}→{asset_out}"
        vwap_data = self.slot_vwaps[key]
        
        if vwap_data["total_volume"] > 0:
            return vwap_data["total_value"] / vwap_data["total_volume"]
        return None
    
    def _update_anchor_asset(self, asset: str, trades: List[Dict]) -> None:
        """Update anchor asset price using EWMA of VWAP."""
        if asset not in self.anchor_assets:
            return
            
        config = self.anchor_assets[asset]
        alpha = config["alpha"]
        
        # Calculate VWAP for this asset vs base currency
        total_value = 0.0
        total_volume = 0.0
        
        for trade in trades:
            if trade["asset_in"] == asset and trade["asset_out"] == self.base_asset:
                # Selling asset for base currency
                price = trade["amount_out"] / trade["amount_in"]
                volume = trade["amount_in"]
                total_value += price * volume
                total_volume += volume
                
            elif trade["asset_in"] == self.base_asset and trade["asset_out"] == asset:
                # Buying asset with base currency  
                price = trade["amount_in"] / trade["amount_out"]
                volume = trade["amount_out"]
                total_value += price * volume
                total_volume += volume
        
        if total_volume == 0:
            return  # No trades for this anchor asset
            
        slot_vwap = total_value / total_volume
        
        # EWMA update
        old_price_info = self.prices.get(asset, PriceInfo(1.0, 0.1, 0, 0, 0.1))
        
        if old_price_info.trade_count == 0:
            # First observation
            new_price = slot_vwap
            new_vol = config["target_vol"]
        else:
            new_price = alpha * old_price_info.price + (1 - alpha) * slot_vwap
            
            # Update volatility estimate
            price_change = abs((slot_vwap - old_price_info.price) / old_price_info.price)
            new_vol = alpha * old_price_info.volatility + (1 - alpha) * price_change
        
        # Update confidence (more trades = more confidence, capped at 1.0)
        new_confidence = min(0.95, old_price_info.confidence + 0.1 * math.log(1 + total_volume / 1000))
        
        self.prices[asset] = PriceInfo(
            price=new_price,
            confidence=new_confidence,
            last_updated_slot=self.current_slot,
            trade_count=old_price_info.trade_count + 1,
            volatility=new_vol
        )
    
    def _find_path_to_anchor(self, asset: str) -> Optional[List[str]]:
        """Find shortest trading path from asset to any anchor using recent trades."""
        if asset in self.anchor_assets:
            return [asset]  # Already an anchor
            
        # BFS to find shortest path to any anchor
        
        queue = deque([(asset, [asset])])
        visited = {asset}
        
        while queue:
            current, path = queue.popleft()
            
            # Check if we reached an anchor
            if current in self.anchor_assets:
                return path
                
            # Look at recent trading partners
            for neighbor, (price, slot) in self.trade_graph[current].items():
                if neighbor not in visited and slot >= self.current_slot - self.graph_history_length:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
                    
            # Also check reverse direction
            for from_asset, connections in self.trade_graph.items():
                if current in connections and from_asset not in visited:
                    price, slot = connections[current]
                    if slot >= self.current_slot - self.graph_history_length:
                        visited.add(from_asset)
                        queue.append((from_asset, path + [from_asset]))
        
        return None  # No path found
    
    def _propagate_price_along_path(self, path: List[str]) -> Optional[float]:
        """Calculate price by propagating along a path to an anchor."""
        if len(path) < 2:
            return None
            
        price = 1.0  # Start with ratio of 1
        
        for i in range(len(path) - 1):
            from_asset = path[i]
            to_asset = path[i + 1]
            
            # Look for direct trade rate
            if to_asset in self.trade_graph[from_asset]:
                trade_price, slot = self.trade_graph[from_asset][to_asset]
                if slot >= self.current_slot - self.graph_history_length:
                    price *= trade_price
                    continue
                    
            # Try reverse direction
            if from_asset in self.trade_graph[to_asset]:
                trade_price, slot = self.trade_graph[to_asset][from_asset]
                if slot >= self.current_slot - self.graph_history_length:
                    price *= (1.0 / trade_price)
                    continue
                    
            # No valid connection found
            return None
        
        # Final step: multiply by anchor price
        anchor = path[-1]
        if anchor in self.prices:
            return price * self.prices[anchor].price
            
        return None
    
    def _update_longtail_asset(self, asset: str, trades: List[Dict]) -> None:
        """Update long-tail asset using path propagation and fast decay EWMA."""
        # Fast decay for thin assets
        gamma = 0.3  # More responsive to new trades
        
        # First, try direct trades against anchors
        direct_price = None
        trade_volume = 0.0
        
        for trade in trades:
            anchor_asset = None
            conversion_rate = None
            volume = 0.0
            
            if trade["asset_in"] == asset and trade["asset_out"] in self.anchor_assets:
                anchor_asset = trade["asset_out"]
                conversion_rate = trade["amount_out"] / trade["amount_in"]
                volume = trade["amount_in"]
                
            elif trade["asset_in"] in self.anchor_assets and trade["asset_out"] == asset:
                anchor_asset = trade["asset_in"]  
                conversion_rate = trade["amount_in"] / trade["amount_out"]
                volume = trade["amount_out"]
            
            if anchor_asset and anchor_asset in self.prices:
                anchor_price = self.prices[anchor_asset].price
                trade_price = conversion_rate * anchor_price
                
                if direct_price is None:
                    direct_price = trade_price
                    trade_volume = volume
                else:
                    # Volume-weighted average of direct trades
                    total_vol = trade_volume + volume
                    direct_price = (direct_price * trade_volume + trade_price * volume) / total_vol
                    trade_volume = total_vol
        
        # If no direct anchor trades, try path propagation
        if direct_price is None:
            path = self._find_path_to_anchor(asset)
            if path and len(path) > 1:
                direct_price = self._propagate_price_along_path(path)
                trade_volume = 100  # Default volume for path-based prices
        
        if direct_price is None:
            return  # No way to price this asset
        
        # EWMA update
        old_price_info = self.prices.get(asset, PriceInfo(direct_price, 0.1, 0, 0, 0.5))
        
        if old_price_info.trade_count == 0:
            # First time seeing this asset
            new_price = direct_price
            new_confidence = 0.3
            new_vol = 0.5  # High initial volatility for new assets
        else:
            new_price = gamma * old_price_info.price + (1 - gamma) * direct_price
            
            # Update volatility
            price_change = abs((direct_price - old_price_info.price) / old_price_info.price)
            new_vol = gamma * old_price_info.volatility + (1 - gamma) * price_change
            
            # Confidence grows slowly for long-tail assets
            confidence_boost = 0.05 * math.log(1 + trade_volume / 100)
            new_confidence = min(0.7, old_price_info.confidence + confidence_boost)  # Cap lower than anchors
        
        self.prices[asset] = PriceInfo(
            price=new_price,
            confidence=new_confidence,
            last_updated_slot=self.current_slot,
            trade_count=old_price_info.trade_count + 1,
            volatility=new_vol
        )
    
    def _update_trade_graph(self, trades: List[Dict]) -> None:
        """Update the recent trade graph for pathfinding."""
        for trade in trades:
            asset_in = trade["asset_in"]
            asset_out = trade["asset_out"]
            price = trade["amount_out"] / trade["amount_in"]
            
            self.trade_graph[asset_in][asset_out] = (price, self.current_slot)
            
        # Clean old entries
        min_slot = self.current_slot - self.graph_history_length
        for from_asset in list(self.trade_graph.keys()):
            for to_asset in list(self.trade_graph[from_asset].keys()):
                if self.trade_graph[from_asset][to_asset][1] < min_slot:
                    del self.trade_graph[from_asset][to_asset]
            if not self.trade_graph[from_asset]:
                del self.trade_graph[from_asset]
    
    def _accumulate_slot_vwaps(self, trades: List[Dict]) -> None:
        """Accumulate VWAP data for current slot."""
        self.slot_vwaps.clear()
        
        for trade in trades:
            asset_in = trade["asset_in"]
            asset_out = trade["asset_out"]
            amount_in = trade["amount_in"]
            amount_out = trade["amount_out"]
            
            if amount_in <= 0 or amount_out <= 0:
                continue
                
            price = amount_out / amount_in
            volume = amount_in
            
            key = f"{asset_in}→{asset_out}"
            self.slot_vwaps[key]["total_value"] += price * volume
            self.slot_vwaps[key]["total_volume"] += volume
    
    def update_prices(self, trades: List[Dict]) -> Dict[str, Tuple[float, float]]:
        """
        Update prices based on new slot of trades.
        
        Args:
            trades: List of trade dictionaries
            
        Returns:
            Dictionary of asset -> (price_vs_base, error_estimate)
        """
        self.current_slot += 1
        
        # Accumulate VWAP data for this slot
        self._accumulate_slot_vwaps(trades)
        
        # Update trade graph for pathfinding
        self._update_trade_graph(trades)
        
        # Group trades by asset
        assets_in_slot = set()
        for trade in trades:
            assets_in_slot.add(trade["asset_in"])
            assets_in_slot.add(trade["asset_out"])
        
        # Tier A: Update anchor assets first
        for asset in assets_in_slot:
            if self._get_asset_tier(asset) == AssetTier.ANCHOR:
                self._update_anchor_asset(asset, trades)
        
        # Tier B: Update long-tail assets
        for asset in assets_in_slot:
            if self._get_asset_tier(asset) == AssetTier.LONGTAIL:
                self._update_longtail_asset(asset, trades)
        
        # Return results
        result = {}
        for asset, price_info in self.prices.items():
            # Error estimate based on volatility and confidence
            error_estimate = price_info.volatility / math.sqrt(price_info.confidence + 0.1)
            result[asset] = (price_info.price, error_estimate)
        
        return result
    
    def get_current_prices(self) -> Dict[str, Tuple[float, float]]:
        """Get current prices for all known assets."""
        result = {}
        for asset, price_info in self.prices.items():
            error_estimate = price_info.volatility / math.sqrt(price_info.confidence + 0.1)
            result[asset] = (price_info.price, error_estimate)
        return result
    
    def get_asset_info(self, asset: str) -> Optional[Dict]:
        """Get detailed info about an asset."""
        if asset not in self.prices:
            return None
            
        price_info = self.prices[asset]
        return {
            "asset": asset,
            "tier": self._get_asset_tier(asset).value,
            "price": price_info.price,
            "confidence": price_info.confidence,
            "volatility": price_info.volatility,
            "trade_count": price_info.trade_count,
            "last_updated": price_info.last_updated_slot,
            "slots_since_update": self.current_slot - price_info.last_updated_slot
        }


# Example usage and testing
def create_sample_trades_ewma():
    """Create sample trades for testing EWMA solver."""
    return [
        # Anchor trades (high volume, tight spreads)
        {"asset_in": "USDC", "amount_in": 10000, "asset_out": "SOL", "amount_out": 50},
        {"asset_in": "SOL", "amount_in": 20, "asset_out": "USDC", "amount_out": 4000},
        {"asset_in": "USDC", "amount_in": 50000, "asset_out": "BTC", "amount_out": 1.25},
        
        # Long tail trades
        {"asset_in": "DOGE", "amount_in": 1000, "asset_out": "SOL", "amount_out": 2.5},
        {"asset_in": "SHIB", "amount_in": 1000000, "asset_out": "USDC", "amount_out": 12},
        
        # New token appears via path
        {"asset_in": "NEWCOIN", "amount_in": 500, "asset_out": "DOGE", "amount_out": 100},
    ]

def demo_ewma_solver():
    """Demonstrate the EWMA price solver."""
    solver = TwoTierEWMAPriceSolver(base_asset="USDC")
    
    print("=== Two-Tier EWMA Price Solver Demo ===\n")
    
    # Slot 1
    trades_slot1 = create_sample_trades_ewma()
    print("Slot 1 trades:")
    for trade in trades_slot1:
        print(f"  {trade['amount_in']} {trade['asset_in']} -> {trade['amount_out']} {trade['asset_out']}")
    
    prices1 = solver.update_prices(trades_slot1)
    print("\nPrices after Slot 1:")
    for asset, (price, error) in sorted(prices1.items()):
        info = solver.get_asset_info(asset)
        tier = info['tier'] if info else 'unknown'
        print(f"  {asset} ({tier}): ${price:.6f} ± {error:.4f}")
    
    # Slot 2 - price movements and new connections
    trades_slot2 = [
        {"asset_in": "USDC", "amount_in": 8000, "asset_out": "SOL", "amount_out": 40.5},  # SOL price drop
        {"asset_in": "BTC", "amount_in": 0.5, "asset_out": "USDC", "amount_out": 19000},  # BTC price move
        {"asset_in": "NEWCOIN", "amount_in": 1000, "asset_out": "USDC", "amount_out": 25}, # Direct path now
        {"asset_in": "ANOTHERCOIN", "amount_in": 200, "asset_out": "NEWCOIN", "amount_out": 50}, # 2-hop path
    ]
    
    print(f"\n\nSlot 2 trades:")
    for trade in trades_slot2:
        print(f"  {trade['amount_in']} {trade['asset_in']} -> {trade['amount_out']} {trade['asset_out']}")
    
    prices2 = solver.update_prices(trades_slot2)
    print("\nPrices after Slot 2:")
    for asset, (price, error) in sorted(prices2.items()):
        info = solver.get_asset_info(asset)
        tier = info['tier'] if info else 'unknown'
        confidence = info['confidence'] if info else 0
        print(f"  {asset} ({tier}): ${price:.6f} ± {error:.4f} [conf: {confidence:.2f}]")
    
    print(f"\n=== Key Features Demonstrated ===")
    print(f"✓ Anchor assets (SOL, BTC) get stable EWMA updates")
    print(f"✓ Long-tail assets use path propagation and fast decay")
    print(f"✓ Confidence scores reflect trading frequency and asset tier")
    print(f"✓ New assets get priced via shortest path to anchors")
    print(f"✓ Very simple - basically moving averages and multiplication")

if __name__ == "__main__":
    demo_ewma_solver()