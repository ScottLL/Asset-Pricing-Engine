#!/usr/bin/env python3
"""
Comprehensive comparison of pricing algorithms.
This script implements the evaluation framework discussed in the conversation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from typing import Dict, List, Any
import warnings
warnings.filterwarnings('ignore')

# Import our implementations
from evaluation_framework import PricingEvaluator, create_realistic_trade_data, create_ground_truth_prices
from enhanced_ewma import EnhancedEWMAPriceSolver
from optimized_laplacian import OptimizedGraphLaplacianPriceSolver
from two_tier import TwoTierEWMAPriceSolver
from graph_laplacian import GraphLaplacianPriceSolver

def create_stablecoin_stress_scenario() -> List[List[Dict]]:
    """
    Create a scenario that specifically tests stablecoin handling.
    This tests the key weakness identified in the discussion.
    """
    scenarios = []
    
    # Slot 1: Normal trading
    scenarios.append([
        {"asset_in": "USDC", "amount_in": 10000, "asset_out": "USDT", "amount_out": 9999},
        {"asset_in": "USDC", "amount_in": 50000, "asset_out": "BTC", "amount_out": 1.25},
        {"asset_in": "BTC", "amount_in": 0.5, "asset_out": "USDC", "amount_out": 20000},
    ])
    
    # Slot 2: Large stablecoin trade that could cause price shock
    scenarios.append([
        {"asset_in": "USDT", "amount_in": 1000000, "asset_out": "USDC", "amount_out": 1050000},  # Large trade
        {"asset_in": "BTC", "amount_in": 0.3, "asset_out": "USDC", "amount_out": 12000},
    ])
    
    # Slot 3: Recovery
    scenarios.append([
        {"asset_in": "USDC", "amount_in": 5000, "asset_out": "USDT", "amount_out": 5001},
        {"asset_in": "USDT", "amount_in": 8000, "asset_out": "USDC", "amount_out": 7998},
    ])
    
    return scenarios

def create_path_finding_scenario() -> List[List[Dict]]:
    """
    Test path finding capabilities for long-tail assets.
    """
    scenarios = []
    
    # Slot 1: Establish anchors
    scenarios.append([
        {"asset_in": "USDC", "amount_in": 10000, "asset_out": "BTC", "amount_out": 0.25},
        {"asset_in": "USDC", "amount_in": 20000, "asset_out": "ETH", "amount_out": 10},
    ])
    
    # Slot 2: Long-tail assets via paths
    scenarios.append([
        {"asset_in": "NEWTOKEN", "amount_in": 1000, "asset_out": "BTC", "amount_out": 0.001},
        {"asset_in": "ANOTHERCOIN", "amount_in": 500, "asset_out": "ETH", "amount_out": 0.1},
    ])
    
    # Slot 3: Indirect paths
    scenarios.append([
        {"asset_in": "INDIRECT", "amount_in": 2000, "asset_out": "NEWTOKEN", "amount_out": 400},
        {"asset_in": "VERYINDIRECT", "amount_in": 100, "asset_out": "ANOTHERCOIN", "amount_out": 50},
    ])
    
    return scenarios

def run_comprehensive_evaluation():
    """Run the comprehensive evaluation comparing all methods."""
    
    print("🚀 Starting Comprehensive Pricing Algorithm Evaluation")
    print("=" * 60)
    
    # Create test scenarios
    print("\n📊 Generating test data...")
    
    # 1. Large realistic dataset
    realistic_trades = create_realistic_trade_data(n_slots=50)
    ground_truth = create_ground_truth_prices(realistic_trades)
    
    # 2. Stablecoin stress test
    stablecoin_stress = create_stablecoin_stress_scenario()
    
    # 3. Path finding test
    path_finding_test = create_path_finding_scenario()
    
    # Initialize evaluator
    evaluator = PricingEvaluator(ground_truth_prices=ground_truth)
    
    # Initialize all models
    models = {
        "Enhanced EWMA": EnhancedEWMAPriceSolver(
            base_asset="USDC",
            volatility_window=30,
            stablecoin_threshold=0.01
        ),
        "Optimized Laplacian": OptimizedGraphLaplacianPriceSolver(
            base_asset="USDC",
            lambda_decay=0.15,
            stablecoin_regularization=8.0
        ),
        "Original EWMA": TwoTierEWMAPriceSolver(base_asset="USDC"),
        "Original Laplacian": GraphLaplacianPriceSolver(
            base_asset="USDC",
            lambda_decay=0.1
        )
    }
    
    # Test 1: Realistic trading scenario
    print("\n🔬 Test 1: Realistic Trading Scenario (50 slots)")
    print("-" * 50)
    
    realistic_results = {}
    for name, model in models.items():
        print(f"  Running {name}...")
        start_time = time.time()
        
        try:
            result = evaluator.evaluate_model(model, realistic_trades, f"Realistic_{name}")
            realistic_results[name] = result
            
            elapsed = time.time() - start_time
            print(f"    ✅ Completed in {elapsed:.2f}s")
            print(f"    📈 Tracked {result['assets_tracked']} assets")
            print(f"    ⚡ Avg execution: {result['avg_execution_time']*1000:.1f}ms per slot")
            
        except Exception as e:
            print(f"    ❌ Failed: {e}")
    
    # Test 2: Stablecoin stress test
    print("\n🔬 Test 2: Stablecoin Stress Test")
    print("-" * 50)
    
    stablecoin_results = {}
    for name, model in models.items():
        print(f"  Running {name} on stablecoin stress test...")
        
        # Reset model for clean test
        model_class = type(model)
        fresh_model = model_class(base_asset="USDC")
        
        try:
            result = evaluator.evaluate_model(fresh_model, stablecoin_stress, f"Stablecoin_{name}")
            stablecoin_results[name] = result
            print(f"    ✅ Completed")
            
        except Exception as e:
            print(f"    ❌ Failed: {e}")
    
    # Test 3: Path finding test
    print("\n🔬 Test 3: Path Finding Test")
    print("-" * 50)
    
    pathfinding_results = {}
    for name, model in models.items():
        print(f"  Running {name} on path finding test...")
        
        # Reset model for clean test
        model_class = type(model)
        fresh_model = model_class(base_asset="USDC")
        
        try:
            result = evaluator.evaluate_model(fresh_model, path_finding_test, f"Pathfinding_{name}")
            pathfinding_results[name] = result
            print(f"    ✅ Completed")
            
        except Exception as e:
            print(f"    ❌ Failed: {e}")
    
    # Generate comparison reports
    print("\n📋 Generating Comparison Reports")
    print("=" * 60)
    
    # Overall comparison
    comparison_df = evaluator.compare_models()
    if not comparison_df.empty:
        print("\n🏆 Overall Performance Comparison:")
        print(comparison_df.to_string(index=False, float_format='%.4f'))
    
    # Detailed analysis
    print("\n📊 Detailed Analysis:")
    print("-" * 30)
    
    # Stablecoin detection analysis
    stablecoin_detection = {}
    for name, model in models.items():
        if hasattr(model, 'get_stablecoins'):
            detected = model.get_stablecoins()
            stablecoin_detection[name] = detected
        elif hasattr(model, 'detected_stablecoins'):
            detected = model.detected_stablecoins
            stablecoin_detection[name] = detected
    
    if stablecoin_detection:
        print("\n💰 Stablecoin Detection:")
        for name, stablecoins in stablecoin_detection.items():
            print(f"  {name}: {sorted(list(stablecoins))}")
    
    # Performance analysis
    print("\n⚡ Performance Analysis:")
    for name, result in realistic_results.items():
        if result:
            print(f"  {name}:")
            print(f"    Avg execution time: {result['avg_execution_time']*1000:.1f}ms")
            print(f"    Total execution time: {result['total_execution_time']:.2f}s")
            print(f"    Assets tracked: {result['assets_tracked']}")
    
    # Memory usage (if available)
    print("\n💾 Memory Usage:")
    for name, model in models.items():
        if hasattr(model, 'get_memory_usage'):
            usage = model.get_memory_usage()
            print(f"  {name}: {usage}")
    
    # Consistency analysis
    print("\n🎯 Consistency Scores (lower = more consistent):")
    for name in realistic_results.keys():
        if f"Realistic_{name}" in evaluator.results:
            score = evaluator.consistency_score(f"Realistic_{name}")
            print(f"  {name}: {score:.4f}")
    
    # Generate plots
    print("\n📈 Generating visualizations...")
    
    try:
        # Plot price evolution for key assets
        key_assets = ['BTC', 'USDT', 'ETH'] if any(asset in ground_truth for asset in ['BTC', 'USDT', 'ETH']) else None
        if key_assets:
            evaluator.plot_price_evolution(
                assets=key_assets,
                save_path="/Users/scottlai/Documents/GitHub/Quant-pricing-problem/price_evolution_comparison.png"
            )
            print("  ✅ Price evolution plot saved")
    except Exception as e:
        print(f"  ⚠️  Plotting failed: {e}")
    
    # Summary recommendations
    print("\n🎯 Summary and Recommendations")
    print("=" * 60)
    
    print("\n📝 Key Findings:")
    
    # Find best performing models
    if not comparison_df.empty and 'Mean Slot Volatility' in comparison_df.columns:
        best_stability = comparison_df.loc[comparison_df['Mean Slot Volatility'].idxmin(), 'Model']
        print(f"  🏆 Most Stable Pricing: {best_stability}")
    
    if not comparison_df.empty and 'Avg Execution Time (ms)' in comparison_df.columns:
        fastest = comparison_df.loc[comparison_df['Avg Execution Time (ms)'].idxmin(), 'Model']
        print(f"  ⚡ Fastest Execution: {fastest}")
    
    if not comparison_df.empty and 'Mean Log Loss' in comparison_df.columns:
        most_accurate = comparison_df.loc[comparison_df['Mean Log Loss'].idxmin(), 'Model']
        print(f"  🎯 Most Accurate: {most_accurate}")
    
    print("\n💡 Recommendations:")
    print("  • For high-frequency trading: Choose the fastest method")
    print("  • For stablecoin-heavy markets: Choose method with best stablecoin detection")
    print("  • For complex asset networks: Consider Laplacian for global consistency")
    print("  • For simple setups: Enhanced EWMA offers good balance of speed and accuracy")
    
    print(f"\n✅ Evaluation complete! Results saved to price_evolution_comparison.png")

def create_summary_table(evaluator: PricingEvaluator) -> pd.DataFrame:
    """Create a comprehensive summary table."""
    summary_data = []
    
    for model_name, metrics in evaluator.results.items():
        if not metrics['asset_metrics']:
            continue
            
        # Aggregate metrics
        all_vols = [am['avg_slot_volatility'] for am in metrics['asset_metrics'].values()]
        all_rel_vols = [am['avg_relative_volatility'] for am in metrics['asset_metrics'].values()]
        
        row = {
            'Model': model_name,
            'Execution Time (ms)': metrics['avg_execution_time'] * 1000,
            'Assets Tracked': metrics['assets_tracked'],
            'Mean Volatility': np.mean(all_vols),
            'Mean Rel. Volatility': np.mean(all_rel_vols),
            'Max Volatility': np.max(all_vols),
        }
        
        # Add accuracy metrics if available
        log_losses = [am.get('log_loss', float('nan')) for am in metrics['asset_metrics'].values()]
        if not all(np.isnan(log_losses)):
            row['Mean Log Loss'] = np.nanmean(log_losses)
        
        summary_data.append(row)
    
    return pd.DataFrame(summary_data)

if __name__ == "__main__":
    run_comprehensive_evaluation()