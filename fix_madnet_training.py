#!/usr/bin/env python3
"""
Script to fix MADNet training issues:
1. Ensure distributed training is disabled
2. Fix dataset configuration issues
3. Resolve ZeroDivisionError in training pipeline
"""

import os
import yaml
import json
from pathlib import Path

def find_config_files(root_path="/content/drive/MyDrive/MADNet-main/MADNet-main"):
    """Find configuration files in the MADNet directory"""
    config_files = []
    if os.path.exists(root_path):
        for ext in ['*.yml', '*.yaml', '*.json']:
            config_files.extend(Path(root_path).rglob(ext))
    return config_files

def disable_distributed_training(config_path):
    """Disable distributed training in configuration file"""
    try:
        with open(config_path, 'r') as f:
            if config_path.suffix in ['.yml', '.yaml']:
                config = yaml.safe_load(f)
            else:
                config = json.load(f)
        
        # Disable distributed training
        if 'dist' in config:
            config['dist'] = False
        
        if 'dist_params' in config:
            config['dist_params']['backend'] = 'nccl'  # Keep but won't be used
        
        # Ensure single GPU setup
        if 'num_gpu' in config:
            config['num_gpu'] = 1
        
        # Fix batch size issues that might cause ZeroDivisionError
        if 'datasets' in config:
            for dataset_type in ['train', 'val']:
                if dataset_type in config['datasets']:
                    dataset = config['datasets'][dataset_type]
                    if isinstance(dataset, list):
                        for ds in dataset:
                            if 'batch_size_per_gpu' in ds and ds['batch_size_per_gpu'] == 0:
                                ds['batch_size_per_gpu'] = 1
                            if 'num_worker_per_gpu' in ds:
                                ds['num_worker_per_gpu'] = 0  # Disable multiprocessing
                    else:
                        if 'batch_size_per_gpu' in dataset and dataset['batch_size_per_gpu'] == 0:
                            dataset['batch_size_per_gpu'] = 1
                        if 'num_worker_per_gpu' in dataset:
                            dataset['num_worker_per_gpu'] = 0
        
        # Write back the configuration
        with open(config_path, 'w') as f:
            if config_path.suffix in ['.yml', '.yaml']:
                yaml.dump(config, f, default_flow_style=False)
            else:
                json.dump(config, f, indent=2)
        
        print(f"✓ Updated configuration: {config_path}")
        return True
    
    except Exception as e:
        print(f"✗ Error updating {config_path}: {e}")
        return False

def check_dataset_paths(config_path):
    """Check if dataset paths exist and suggest fixes"""
    try:
        with open(config_path, 'r') as f:
            if config_path.suffix in ['.yml', '.yaml']:
                config = yaml.safe_load(f)
            else:
                config = json.load(f)
        
        issues = []
        if 'datasets' in config:
            for dataset_type, dataset_config in config['datasets'].items():
                if isinstance(dataset_config, list):
                    dataset_config = dataset_config[0]  # Take first dataset
                
                # Check GT and LQ paths
                for path_key in ['dataroot_gt', 'dataroot_lq']:
                    if path_key in dataset_config:
                        path = dataset_config[path_key]
                        if not os.path.exists(path):
                            issues.append(f"Missing {path_key}: {path}")
                
                # Check meta info file
                if 'meta_info_file' in dataset_config:
                    meta_file = dataset_config['meta_info_file']
                    if not os.path.exists(meta_file):
                        issues.append(f"Missing meta_info_file: {meta_file}")
        
        return issues
    
    except Exception as e:
        return [f"Error reading config: {e}"]

def create_dummy_dataset_structure(base_path="/content/drive/MyDrive/MADNet-main/MADNet-main/datasets"):
    """Create dummy dataset structure to prevent path errors"""
    try:
        # Create directory structure
        train_gt = Path(base_path) / "train" / "GT"
        train_lq = Path(base_path) / "train" / "LR4x"
        eval_gt = Path(base_path) / "eval" / "GT"
        eval_lq = Path(base_path) / "eval" / "LR4x"
        
        for path in [train_gt, train_lq, eval_gt, eval_lq]:
            path.mkdir(parents=True, exist_ok=True)
            print(f"✓ Created directory: {path}")
        
        # Create dummy meta info file
        meta_info_path = Path(base_path).parent / "meta_info_GT.txt"
        if not meta_info_path.exists():
            with open(meta_info_path, 'w') as f:
                f.write("# Dummy meta info file\n")
                f.write("# Add your actual dataset information here\n")
            print(f"✓ Created dummy meta info: {meta_info_path}")
        
        return True
    
    except Exception as e:
        print(f"✗ Error creating dataset structure: {e}")
        return False

def fix_train_script_zero_division(script_path="/content/drive/MyDrive/MADNet-main/MADNet-main/basicsr/train.py"):
    """Fix the ZeroDivisionError in train.py"""
    if not os.path.exists(script_path):
        print(f"✗ Train script not found: {script_path}")
        return False
    
    try:
        with open(script_path, 'r') as f:
            content = f.read()
        
        # Look for the problematic division
        if "total_epochs = math.ceil(total_iters / (num_iter_per_epoch))" in content:
            # Add a check to prevent division by zero
            fix = """    if num_iter_per_epoch == 0:
        logger.warning("No training samples found. Please check your dataset configuration.")
        logger.warning("Setting num_iter_per_epoch to 1 to prevent division by zero.")
        num_iter_per_epoch = 1
    total_epochs = math.ceil(total_iters / (num_iter_per_epoch))"""
            
            content = content.replace(
                "total_epochs = math.ceil(total_iters / (num_iter_per_epoch))",
                fix
            )
            
            with open(script_path, 'w') as f:
                f.write(content)
            
            print(f"✓ Fixed ZeroDivisionError in: {script_path}")
            return True
    
    except Exception as e:
        print(f"✗ Error fixing train script: {e}")
        return False

def main():
    print("🔧 MADNet Training Fix Script")
    print("=" * 40)
    
    # 1. Find and update configuration files
    print("\n1. Searching for configuration files...")
    config_files = find_config_files()
    
    if not config_files:
        print("   No configuration files found. Creating sample config fix...")
        # Create a sample configuration with distributed training disabled
        sample_config = {
            "name": "MADNet_JiLin189",
            "model_type": "VideoRecurrentModel",
            "scale": 4,
            "num_gpu": 1,
            "manual_seed": 0,
            "dist": False,  # Explicitly disable distributed training
            "dist_params": {
                "backend": "nccl",
                "port": 29500
            },
            "datasets": {
                "train": {
                    "name": "REDS",
                    "type": "REDSRecurrentDataset",
                    "batch_size_per_gpu": 1,  # Ensure non-zero batch size
                    "num_worker_per_gpu": 0   # Disable multiprocessing
                }
            }
        }
        
        config_path = "/workspace/madnet_config_fixed.yml"
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f, default_flow_style=False)
        print(f"   ✓ Created sample fixed config: {config_path}")
    
    else:
        for config_file in config_files:
            print(f"   Processing: {config_file}")
            disable_distributed_training(config_file)
            
            # Check dataset paths
            issues = check_dataset_paths(config_file)
            if issues:
                print(f"   ⚠️  Dataset issues found:")
                for issue in issues:
                    print(f"      - {issue}")
    
    # 2. Create dummy dataset structure
    print("\n2. Creating dataset structure...")
    create_dummy_dataset_structure()
    
    # 3. Fix train script
    print("\n3. Fixing train script...")
    fix_train_script_zero_division()
    
    print("\n✅ Fix script completed!")
    print("\nNext steps:")
    print("1. Ensure your dataset files are in the correct directories")
    print("2. Update the meta_info_GT.txt file with your actual dataset information")
    print("3. Re-run your training command")
    print("4. If you still get errors, check that your dataset contains actual image files")

if __name__ == "__main__":
    main()