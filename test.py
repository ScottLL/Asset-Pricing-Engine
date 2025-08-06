import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import time
import json
from pathlib import Path

# Import the actual solver classes from the existing files
from graph_laplacian import GraphLaplacianPriceSolver
from two_tier import TwoTierEWMAPriceSolver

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
    trades_df = tester.load_trades_from_csv("realistic_test_trades.csv")
    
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