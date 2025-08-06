import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import time
import json
from pathlib import Path

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle NumPy data types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
 
# We'll include simplified versions here for completeness

import math
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum

# Simplified versions of our solvers for this demo
class GraphLaplacianPriceSolver:
    def __init__(self, base_asset: str = "USDC", lambda_decay: float = 0.1):
        self.base_asset = base_asset
        self.lambda_decay = lambda_decay
        self.log_prices = {base_asset: 0.0}
        self.known_assets = {base_asset}
        self.price_variances = {base_asset: 0.0}
    
    def _compute_edge_weight(self, volume: float) -> float:
        return math.log(1 + volume)
    
    def update_prices(self, trades: List[Dict]) -> Dict[str, Tuple[float, float]]:
        if not trades:
            return self.get_current_prices()
        
        # Simple implementation for demo
        for trade in trades:
            asset_in = trade['asset_in']
            asset_out = trade['asset_out']
            amount_in = trade['amount_in']
            amount_out = trade['amount_out']
            
            if amount_in <= 0 or amount_out <= 0:
                continue
            
            log_obs = math.log(amount_out / amount_in)
            weight = self._compute_edge_weight(amount_in * amount_out)
            
            # Add new assets
            for asset in [asset_in, asset_out]:
                if asset not in self.known_assets:
                    self.known_assets.add(asset)
                    self.log_prices[asset] = 0.0
                    self.price_variances[asset] = 1.0
            
            # Simple update (not full Laplacian solve for demo)
            alpha = 0.1
            if asset_out == self.base_asset:
                old_price = self.log_prices.get(asset_in, 0.0)
                self.log_prices[asset_in] = alpha * old_price + (1 - alpha) * (-log_obs)
            elif asset_in == self.base_asset:
                old_price = self.log_prices.get(asset_out, 0.0)
                self.log_prices[asset_out] = alpha * old_price + (1 - alpha) * log_obs
            
        return self.get_current_prices()
    
    def get_current_prices(self) -> Dict[str, Tuple[float, float]]:
        result = {}
        for asset in self.known_assets:
            price = math.exp(self.log_prices[asset])
            std = math.sqrt(self.price_variances.get(asset, 0.1))
            result[asset] = (price, std)
        return result

@dataclass
class PriceInfo:
    price: float
    confidence: float
    last_updated_slot: int
    trade_count: int
    volatility: float

class TwoTierEWMAPriceSolver:
    def __init__(self, base_asset: str = "USDC"):
        self.base_asset = base_asset
        self.current_slot = 0
        
        self.anchor_assets = {
            "USDC": {"alpha": 0.9, "target_vol": 0.001},
            "USDT": {"alpha": 0.9, "target_vol": 0.001},
            "SOL": {"alpha": 0.7, "target_vol": 0.05},
            "BTC": {"alpha": 0.8, "target_vol": 0.03},
            "ETH": {"alpha": 0.8, "target_vol": 0.03},
        }
        
        self.prices = {base_asset: PriceInfo(1.0, 1.0, 0, 0, 0.0)}
        self.trade_graph = defaultdict(dict)
    
    def _get_asset_tier(self, asset: str) -> str:
        return "anchor" if asset in self.anchor_assets else "longtail"
    
    def update_prices(self, trades: List[Dict]) -> Dict[str, Tuple[float, float]]:
        self.current_slot += 1
        
        if not trades:
            return self.get_current_prices()
        
        # Update trade graph
        for trade in trades:
            asset_in = trade["asset_in"]
            asset_out = trade["asset_out"]
            if trade["amount_in"] > 0:
                price = trade["amount_out"] / trade["amount_in"]
                self.trade_graph[asset_in][asset_out] = (price, self.current_slot)
        
        # Simple price updates
        for trade in trades:
            asset_in = trade["asset_in"]
            asset_out = trade["asset_out"]
            amount_in = trade["amount_in"]
            amount_out = trade["amount_out"]
            
            if amount_in <= 0 or amount_out <= 0:
                continue
            
            # Direct updates for anchor pairs
            if asset_in == self.base_asset and asset_out in self.anchor_assets:
                price = amount_in / amount_out
                old_info = self.prices.get(asset_out, PriceInfo(price, 0.1, 0, 0, 0.1))
                alpha = self.anchor_assets[asset_out]["alpha"]
                new_price = alpha * old_info.price + (1 - alpha) * price
                
                self.prices[asset_out] = PriceInfo(
                    price=new_price,
                    confidence=min(0.95, old_info.confidence + 0.05),
                    last_updated_slot=self.current_slot,
                    trade_count=old_info.trade_count + 1,
                    volatility=old_info.volatility * 0.9 + abs((price - old_info.price) / old_info.price) * 0.1
                )
            
            elif asset_out == self.base_asset and asset_in in self.anchor_assets:
                price = amount_out / amount_in
                old_info = self.prices.get(asset_in, PriceInfo(price, 0.1, 0, 0, 0.1))
                alpha = self.anchor_assets[asset_in]["alpha"]
                new_price = alpha * old_info.price + (1 - alpha) * price
                
                self.prices[asset_in] = PriceInfo(
                    price=new_price,
                    confidence=min(0.95, old_info.confidence + 0.05),
                    last_updated_slot=self.current_slot,
                    trade_count=old_info.trade_count + 1,
                    volatility=old_info.volatility * 0.9 + abs((price - old_info.price) / old_info.price) * 0.1
                )
        
        # Simple propagation for long-tail assets
        for trade in trades:
            for asset in [trade["asset_in"], trade["asset_out"]]:
                if asset not in self.prices and asset not in self.anchor_assets:
                    # Find path to anchor
                    if asset in self.trade_graph:
                        for connected_asset, (price, slot) in self.trade_graph[asset].items():
                            if connected_asset in self.prices:
                                asset_price = price * self.prices[connected_asset].price
                                self.prices[asset] = PriceInfo(
                                    price=asset_price,
                                    confidence=0.3,
                                    last_updated_slot=self.current_slot,
                                    trade_count=1,
                                    volatility=0.5
                                )
                                break
        
        return self.get_current_prices()
    
    def get_current_prices(self) -> Dict[str, Tuple[float, float]]:
        result = {}
        for asset, price_info in self.prices.items():
            error_estimate = price_info.volatility / math.sqrt(price_info.confidence + 0.1)
            result[asset] = (price_info.price, error_estimate)
        return result

class PriceSolverTester:
    """Test harness for comparing price solvers on CSV data."""
    
    def __init__(self):
        self.results = {}
        
    def load_trades_from_csv(self, filename: str) -> pd.DataFrame:
        """Load trades from CSV file."""
        df = pd.read_csv(filename)
        print(f"Loaded {len(df)} trades from {filename}")
        print(f"Slots: {df['slot'].min()} to {df['slot'].max()}")
        print(f"Assets: {len(set(df['asset_in']) | set(df['asset_out']))}")
        return df
    
    def run_solver_test(self, solver, solver_name: str, trades_df: pd.DataFrame) -> Dict:
        """Run a single solver on the test data and collect results."""
        print(f"\n=== Testing {solver_name} ===")
        
        results = {
            "solver_name": solver_name,
            "slot_results": [],
            "performance_metrics": {},
            "final_prices": {}
        }
        
        start_time = time.time()
        total_update_time = 0
        
        # Process trades slot by slot
        for slot in sorted(trades_df['slot'].unique()):
            slot_trades = trades_df[trades_df['slot'] == slot].to_dict('records')
            
            # Measure update time
            update_start = time.time()
            prices = solver.update_prices(slot_trades)
            update_time = time.time() - update_start
            total_update_time += update_time
            
            # Record results for this slot
            slot_result = {
                "slot": slot,
                "num_trades": len(slot_trades),
                "update_time_ms": update_time * 1000,
                "num_assets_priced": len(prices),
                "prices": dict(prices),  # Convert to regular dict for JSON serialization
                "assets_in_slot": list(set([t['asset_in'] for t in slot_trades] + [t['asset_out'] for t in slot_trades]))
            }
            results["slot_results"].append(slot_result)
            
            if slot % 2 == 0:  # Progress update every 2 slots
                print(f"  Slot {slot}: {len(slot_trades)} trades, {len(prices)} assets priced, {update_time*1000:.2f}ms")
        
        total_time = time.time() - start_time
        
        # Calculate performance metrics
        results["performance_metrics"] = {
            "total_runtime_ms": total_time * 1000,
            "total_update_time_ms": total_update_time * 1000,
            "avg_update_time_ms": (total_update_time / len(trades_df['slot'].unique())) * 1000,
            "trades_per_second": len(trades_df) / total_update_time if total_update_time > 0 else 0,
            "final_asset_count": len(prices)
        }
        
        results["final_prices"] = dict(prices)
        
        print(f"  Completed: {total_time*1000:.1f}ms total, {len(prices)} final assets")
        return results
    
    def compare_solvers(self, trades_df: pd.DataFrame) -> Dict:
        """Compare both solvers on the same dataset."""
        print("=== Comparing Price Solvers ===")
        
        # Initialize solvers
        graph_solver = GraphLaplacianPriceSolver()
        ewma_solver = TwoTierEWMAPriceSolver()
        
        # Test both solvers
        graph_results = self.run_solver_test(graph_solver, "Graph-Laplacian", trades_df)
        ewma_results = self.run_solver_test(ewma_solver, "Two-Tier EWMA", trades_df)
        
        # Comparison analysis
        comparison = {
            "graph_laplacian": graph_results,
            "two_tier_ewma": ewma_results,
            "comparison_metrics": self._compare_results(graph_results, ewma_results)
        }
        
        return comparison
    
    def _compare_results(self, graph_results: Dict, ewma_results: Dict) -> Dict:
        """Compare key metrics between the two solvers."""
        graph_perf = graph_results["performance_metrics"]
        ewma_perf = ewma_results["performance_metrics"]
        
        # Price comparison for common assets
        graph_final = graph_results["final_prices"]
        ewma_final = ewma_results["final_prices"]
        common_assets = set(graph_final.keys()) & set(ewma_final.keys())
        
        price_diffs = {}
        for asset in common_assets:
            if asset != "USDC":  # Skip base asset
                graph_price = graph_final[asset][0]
                ewma_price = ewma_final[asset][0]
                rel_diff = abs(graph_price - ewma_price) / max(graph_price, ewma_price)
                price_diffs[asset] = {
                    "graph_price": graph_price,
                    "ewma_price": ewma_price,
                    "relative_difference": rel_diff
                }
        
        return {
            "performance_comparison": {
                "graph_total_time_ms": graph_perf["total_runtime_ms"],
                "ewma_total_time_ms": ewma_perf["total_runtime_ms"],
                "graph_avg_update_ms": graph_perf["avg_update_time_ms"],
                "ewma_avg_update_ms": ewma_perf["avg_update_time_ms"],
                "graph_trades_per_sec": graph_perf["trades_per_second"],
                "ewma_trades_per_sec": ewma_perf["trades_per_second"]
            },
            "price_differences": price_diffs,
            "common_assets_count": len(common_assets),
            "avg_price_difference": np.mean([d["relative_difference"] for d in price_diffs.values()]) if price_diffs else 0
        }
    
    def save_results(self, results: Dict, filename: str = "solver_comparison_results.json"):
        """Save results to JSON file."""
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, cls=NumpyEncoder)
        print(f"Results saved to {filename}")
    
    def plot_price_evolution(self, results: Dict, assets_to_plot: List[str] = None):
        """Plot price evolution over time for key assets."""
        if assets_to_plot is None:
            assets_to_plot = ["BTC", "ETH", "SOL", "DOGE"]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle("Price Evolution Comparison: Graph-Laplacian vs Two-Tier EWMA")
        
        for i, asset in enumerate(assets_to_plot[:4]):
            row, col = i // 2, i % 2
            ax = axes[row, col]
            
            # Extract price data for both solvers
            slots = []
            graph_prices = []
            ewma_prices = []
            
            for slot_data in results["graph_laplacian"]["slot_results"]:
                if asset in slot_data["prices"]:
                    slots.append(slot_data["slot"])
                    graph_prices.append(slot_data["prices"][asset][0])
            
            ewma_slots = []
            for slot_data in results["two_tier_ewma"]["slot_results"]:
                if asset in slot_data["prices"]:
                    ewma_slots.append(slot_data["slot"])
                    ewma_prices.append(slot_data["prices"][asset][0])
            
            if slots and ewma_slots:
                ax.plot(slots, graph_prices, 'b-', label="Graph-Laplacian", linewidth=2)
                ax.plot(ewma_slots, ewma_prices, 'r--', label="Two-Tier EWMA", linewidth=2)
                ax.set_title(f"{asset} Price Evolution")
                ax.set_xlabel("Slot")
                ax.set_ylabel(f"Price (USD)")
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("price_evolution_comparison.png", dpi=150, bbox_inches='tight')
        print("Price evolution plot saved to price_evolution_comparison.png")

def main():
    """Main function to run the comprehensive test."""
    # Generate test data
    print("Generating test data...")
    
    # Import modules needed by the CSV generator and make them available in global scope
    import random
    import csv
    import math
    
    # Create a namespace that includes the required modules
    exec_globals = globals().copy()
    exec_globals.update({
        'random': random,
        'csv': csv,
        'math': math
    })
    
    exec(open("test_trades_csv.py").read(), exec_globals)  # Run the CSV generator
    
    # Initialize tester
    tester = PriceSolverTester()
    
    # Load data
    trades_df = tester.load_trades_from_csv("comprehensive_test_trades.csv")
    
    # Run comparison
    results = tester.compare_solvers(trades_df)
    
    # Save results
    tester.save_results(results)
    
    # Print summary
    print("\n" + "="*50)
    print("FINAL COMPARISON SUMMARY")
    print("="*50)
    
    comp = results["comparison_metrics"]["performance_comparison"]
    print(f"Graph-Laplacian: {comp['graph_total_time_ms']:.1f}ms total, {comp['graph_avg_update_ms']:.2f}ms avg/slot")
    print(f"Two-Tier EWMA:   {comp['ewma_total_time_ms']:.1f}ms total, {comp['ewma_avg_update_ms']:.2f}ms avg/slot")
    print(f"Average price difference: {results['comparison_metrics']['avg_price_difference']:.1%}")
    
    # Plot results
    try:
        tester.plot_price_evolution(results)
    except Exception as e:
        print(f"Plotting failed: {e}")
    
    print("Test completed successfully!")

if __name__ == "__main__":
    main()