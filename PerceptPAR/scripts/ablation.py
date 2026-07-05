#!/usr/bin/env python3
"""
Automated Ablation Study Runner for PerceptPAR
Distributes experiments across 4 GPUs in parallel batches
"""

import subprocess
import sys
import os
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Dict, Optional

@dataclass
class AblationConfig:
    """Configuration for a single ablation experiment"""
    exp_id: str
    description: str
    device: str
    extra_args: List[str]
    seed: int = 42
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.0003

class AblationRunner:
    """Manages parallel ablation experiments across multiple GPUs"""
    
    def __init__(self, dataset_path: str = "../msp60k", base_dir: str = "ablation_results"):
        self.dataset_path = dataset_path
        self.base_dir = Path(base_dir)
        self.devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
        
        # Create result directories
        self.base_dir.mkdir(exist_ok=True)
        (self.base_dir / "logs").mkdir(exist_ok=True)
        (self.base_dir / "analysis").mkdir(exist_ok=True)
        (self.base_dir / "checkpoints").mkdir(exist_ok=True)
        
        # Track completed experiments
        self.results_file = self.base_dir / "results_summary.json"
        self.completed = self._load_completed()
    
    def _load_completed(self) -> Dict:
        """Load previously completed experiments"""
        if self.results_file.exists():
            with open(self.results_file) as f:
                return json.load(f)
        return {}
    
    def _save_result(self, exp_id: str, result: Dict):
        """Save experiment result"""
        self.completed[exp_id] = result
        with open(self.results_file, 'w') as f:
            json.dump(self.completed, f, indent=2)
    
    def _is_completed(self, exp_id: str) -> bool:
        """Check if experiment is already completed"""
        checkpoint_path = f"checkpoints/{exp_id}_seed42.pth"
        test_log = self.base_dir / "logs" / f"{exp_id}_test.log"
        return os.path.exists(checkpoint_path) and test_log.exists()
    
    def run_single_experiment(self, config: AblationConfig) -> Dict:
        """Run a single ablation experiment"""
        
        # Skip if already completed
        if self._is_completed(config.exp_id):
            print(f"⚠️  {config.exp_id} already completed, skipping...")
            return {"status": "skipped", "exp_id": config.exp_id}
        
        print(f"\n{'='*70}")
        print(f"🚀 Running {config.exp_id}: {config.description}")
        print(f"   Device: {config.device}")
        print(f"{'='*70}\n")
        
        # Prepare paths
        checkpoint_name = f"{config.exp_id}_seed{config.seed}.pth"
        train_log = self.base_dir / "logs" / f"{config.exp_id}_train.log"
        test_log = self.base_dir / "logs" / f"{config.exp_id}_test.log"
        analysis_dir = self.base_dir / "analysis" / config.exp_id
        
        # Build training command
        train_cmd = [
            sys.executable, "train.py",
            "--dataset-path", self.dataset_path,
            "--device", config.device,
            "--checkpoint-name", checkpoint_name,
            "--epochs", str(config.epochs),
            "--batch-size", str(config.batch_size),
            "--lr", str(config.lr),
            "--seed", str(config.seed),
        ] + config.extra_args
        
        # Run training
        print(f"📊 Training {config.exp_id}...")
        start_time = time.time()
        
        try:
            with open(train_log, 'w') as f:
                result = subprocess.run(
                    train_cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True
                )
            train_time = time.time() - start_time
            print(f"✅ Training completed in {train_time/60:.1f} min")
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Training failed for {config.exp_id}")
            return {
                "status": "train_failed",
                "exp_id": config.exp_id,
                "error": str(e)
            }
        
        # Run testing
        print(f"🧪 Testing {config.exp_id}...")
        test_cmd = [
            sys.executable, "test.py",
            "--checkpoint", f"checkpoints/{checkpoint_name}",
            "--dataset-path", self.dataset_path,
            "--device", config.device,
        ]
        
        try:
            with open(test_log, 'w') as f:
                subprocess.run(
                    test_cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True
                )
            print(f"✅ Testing completed")
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Testing failed for {config.exp_id}")
            return {
                "status": "test_failed",
                "exp_id": config.exp_id,
                "error": str(e)
            }
        
        # Run analysis
        print(f"📈 Analyzing {config.exp_id}...")
        analysis_cmd = [
            sys.executable, "scripts/analyze_attributes.py",
            "--checkpoint", f"checkpoints/{checkpoint_name}",
            "--dataset-path", self.dataset_path,
            "--device", config.device,
            "--output-dir", str(analysis_dir),
        ]
        
        try:
            subprocess.run(
                analysis_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True
            )
            print(f"✅ Analysis completed")
            
        except subprocess.CalledProcessError:
            print(f"⚠️  Analysis failed for {config.exp_id} (non-critical)")
        
        # Extract metrics from test log
        metrics = self._extract_metrics(test_log)
        
        result = {
            "status": "completed",
            "exp_id": config.exp_id,
            "description": config.description,
            "train_time_min": train_time / 60,
            "metrics": metrics
        }
        
        # Save result
        self._save_result(config.exp_id, result)
        
        print(f"✨ {config.exp_id} completed successfully!")
        if metrics:
            print(f"   Unseen F1: {metrics.get('unseen_f1', 'N/A')}, Unseen AUROC: {metrics.get('unseen_auroc', 'N/A')}")
        
        return result
    
    def _extract_metrics(self, log_file: Path) -> Dict:
        """Extract key metrics from test log"""
        metrics = {}
        try:
            with open(log_file) as f:
                lines = f.readlines()
            
            # Parse calibrated metrics section
            in_calibrated = False
            for line in lines:
                if "CALIBRATED PER-ATTRIBUTE THRESHOLDS" in line:
                    in_calibrated = True
                    continue
                
                if in_calibrated:
                    if "Unseen" in line:
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if part == "F1":
                                metrics['unseen_f1'] = float(parts[i+2])
                            elif part == "AUROC":
                                metrics['unseen_auroc'] = float(parts[i+2])
                            elif part == "mAP":
                                metrics['unseen_map'] = float(parts[i+2])
                    elif "Overall" in line:
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if part == "F1":
                                metrics['overall_f1'] = float(parts[i+2])
                    elif "Seen" in line:
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if part == "F1":
                                metrics['seen_f1'] = float(parts[i+2])
        except Exception as e:
            print(f"⚠️  Could not extract metrics: {e}")
        
        return metrics
    
    def run_parallel_batch(self, configs: List[AblationConfig], max_workers: int = 4):
        """Run a batch of experiments in parallel"""
        results = []
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_config = {
                executor.submit(self.run_single_experiment, config): config
                for config in configs
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_config):
                config = future_to_config[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    print(f"❌ Exception for {config.exp_id}: {e}")
                    results.append({
                        "status": "exception",
                        "exp_id": config.exp_id,
                        "error": str(e)
                    })
        
        return results
    
    def print_summary(self):
        """Print summary of all completed experiments"""
        print("\n" + "="*80)
        print("ABLATION RESULTS SUMMARY")
        print("="*80 + "\n")
        
        if not self.completed:
            print("No completed experiments found.")
            return
        
        # Print table header
        print(f"{'Exp ID':<15} {'Unseen F1':<12} {'Unseen AUROC':<14} {'Unseen mAP':<12} {'Overall F1':<12}")
        print("-" * 80)
        
        # Print each experiment
        for exp_id, result in sorted(self.completed.items()):
            if result.get('status') == 'completed' and 'metrics' in result:
                m = result['metrics']
                print(f"{exp_id:<15} "
                      f"{m.get('unseen_f1', 'N/A'):<12} "
                      f"{m.get('unseen_auroc', 'N/A'):<14} "
                      f"{m.get('unseen_map', 'N/A'):<12} "
                      f"{m.get('overall_f1', 'N/A'):<12}")
        
        print("\n" + "="*80)
        print(f"Total completed: {len(self.completed)}")
        print(f"Detailed logs: {self.base_dir / 'logs'}")
        print(f"Analysis: {self.base_dir / 'analysis'}")
        print("="*80 + "\n")


def define_core_ablations() -> List[AblationConfig]:
    """Define core component ablations (Section 1.1)"""
    return [
        AblationConfig(
            exp_id="A1_1_baseline",
            description="Baseline (no Phase 3)",
            device="cuda:0",
            extra_args=["--no-asymmetric-loss", "--no-pos-weight"]
        ),
        AblationConfig(
            exp_id="A1_2_asym_loss",
            description="Baseline + Asymmetric Loss",
            device="cuda:1",
            extra_args=["--no-pos-weight"]
        ),
        AblationConfig(
            exp_id="A1_5_full",
            description="Full System (Default)",
            device="cuda:2",
            extra_args=[]
        ),
        AblationConfig(
            exp_id="A6_7_standard_edl",
            description="Standard EDL (MSE+var)",
            device="cuda:3",
            extra_args=["--no-asymmetric-loss"]
        ),
    ]


def define_seed_robustness() -> List[AblationConfig]:
    """Define seed robustness experiments (Section 5.4)"""
    seeds = [42, 123, 456, 789, 2024]
    configs = []
    
    for i, seed in enumerate(seeds):
        configs.append(AblationConfig(
            exp_id=f"A5_{12+i}_seed{seed}",
            description=f"Full System Seed {seed}",
            device=f"cuda:{i % 4}",  # Distribute across GPUs
            extra_args=[],
            seed=seed
        ))
    
    return configs


def define_priority_ablations() -> List[AblationConfig]:
    """Define minimum viable paper experiments"""
    ablations = []
    
    # Core ablations
    ablations.extend(define_core_ablations())
    
    # Seed robustness (5 runs)
    ablations.extend(define_seed_robustness())
    
    return ablations


def define_all_ablations() -> List[AblationConfig]:
    """Define all ablation experiments"""
    # For now, return priority ablations
    # Expand this as needed with more configurations
    return define_priority_ablations()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--dataset-path", default="../msp60k", help="Path to MSP60K dataset")
    parser.add_argument("--mode", choices=["core", "seeds", "priority", "all", "summary"],
                       default="priority", help="Which ablations to run")
    parser.add_argument("--base-dir", default="ablation_results", help="Base directory for results")
    
    args = parser.parse_args()
    
    # Initialize runner
    runner = AblationRunner(
        dataset_path=args.dataset_path,
        base_dir=args.base_dir
    )
    
    # Handle summary mode
    if args.mode == "summary":
        runner.print_summary()
        return
    
    # Select experiments to run
    if args.mode == "core":
        configs = define_core_ablations()
    elif args.mode == "seeds":
        configs = define_seed_robustness()
    elif args.mode == "priority":
        configs = define_priority_ablations()
    else:  # all
        configs = define_all_ablations()
    
    print(f"\n{'='*80}")
    print(f"ABLATION STUDY: {args.mode.upper()} MODE")
    print(f"Total experiments: {len(configs)}")
    print(f"GPUs: 4 (cuda:0, cuda:1, cuda:2, cuda:3)")
    print(f"Running in batches of 4")
    print(f"{'='*80}\n")
    
    # Run experiments in batches of 4 (one per GPU)
    batch_size = 4
    total_batches = (len(configs) + batch_size - 1) // batch_size
    
    for batch_idx in range(0, len(configs), batch_size):
        batch = configs[batch_idx:batch_idx + batch_size]
        batch_num = batch_idx // batch_size + 1
        
        print(f"\n{'#'*80}")
        print(f"# BATCH {batch_num}/{total_batches}")
        print(f"# Running {len(batch)} experiments in parallel")
        print(f"{'#'*80}\n")
        
        results = runner.run_parallel_batch(batch, max_workers=4)
        
        print(f"\n✅ Batch {batch_num}/{total_batches} completed!")
        print(f"   Success: {sum(1 for r in results if r.get('status') == 'completed')}/{len(results)}")
    
    # Print final summary
    runner.print_summary()
    
    print("\n🎉 All ablation experiments completed!")
    print(f"Results saved to: {args.base_dir}")


if __name__ == "__main__":
    main()
