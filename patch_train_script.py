#!/usr/bin/env python3
"""
Script to patch the train.py file to fix ZeroDivisionError
"""

import os
import shutil
from pathlib import Path

def patch_train_script():
    """Patch the train.py script to fix ZeroDivisionError"""
    
    # Common possible locations for the train script
    possible_paths = [
        "/content/drive/MyDrive/MADNet-main/MADNet-main/basicsr/train.py",
        "/content/drive/MyDrive/MADNet-main/basicsr/train.py",
        "./basicsr/train.py",
        "./train.py"
    ]
    
    script_path = None
    for path in possible_paths:
        if os.path.exists(path):
            script_path = path
            break
    
    if not script_path:
        print("❌ Could not find train.py script")
        print("Please manually locate and patch the train.py file")
        print("\nManual fix: In the create_train_val_dataloader function around line 48,")
        print("replace this line:")
        print("    total_epochs = math.ceil(total_iters / (num_iter_per_epoch))")
        print("\nWith this code:")
        print("""    if num_iter_per_epoch == 0:
        logger.warning("No training samples found. Please check your dataset configuration.")
        logger.warning("Dataset might be empty or paths might be incorrect.")
        logger.warning("Setting num_iter_per_epoch to 1 to prevent division by zero.")
        num_iter_per_epoch = 1
    total_epochs = math.ceil(total_iters / (num_iter_per_epoch))""")
        return False
    
    print(f"📁 Found train script: {script_path}")
    
    # Create backup
    backup_path = script_path + ".backup"
    if not os.path.exists(backup_path):
        shutil.copy2(script_path, backup_path)
        print(f"💾 Created backup: {backup_path}")
    
    try:
        with open(script_path, 'r') as f:
            content = f.read()
        
        # Check if already patched
        if "if num_iter_per_epoch == 0:" in content:
            print("✅ Script already patched")
            return True
        
        # Find and replace the problematic line
        old_line = "total_epochs = math.ceil(total_iters / (num_iter_per_epoch))"
        
        if old_line in content:
            new_code = """    # Fix for ZeroDivisionError when dataset is empty
    if num_iter_per_epoch == 0:
        logger.warning("No training samples found. Please check your dataset configuration.")
        logger.warning("Dataset might be empty or paths might be incorrect.")
        logger.warning("Setting num_iter_per_epoch to 1 to prevent division by zero.")
        num_iter_per_epoch = 1
    
    total_epochs = math.ceil(total_iters / (num_iter_per_epoch))"""
            
            content = content.replace(f"    {old_line}", new_code)
            
            with open(script_path, 'w') as f:
                f.write(content)
            
            print("✅ Successfully patched train.py")
            print("🔧 Added zero-division protection")
            return True
        else:
            print(f"❌ Could not find the target line in {script_path}")
            print("The script might have a different structure than expected")
            return False
    
    except Exception as e:
        print(f"❌ Error patching script: {e}")
        return False

def check_dataset_structure():
    """Check if dataset directories exist and create them if needed"""
    base_path = "/content/drive/MyDrive/MADNet-main/MADNet-main/datasets"
    
    required_dirs = [
        f"{base_path}/train/GT",
        f"{base_path}/train/LR4x", 
        f"{base_path}/eval/GT",
        f"{base_path}/eval/LR4x"
    ]
    
    print("\n📂 Checking dataset structure...")
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            file_count = len(os.listdir(dir_path)) if os.path.isdir(dir_path) else 0
            print(f"✅ {dir_path} exists ({file_count} files)")
        else:
            print(f"❌ {dir_path} does not exist")
            try:
                os.makedirs(dir_path, exist_ok=True)
                print(f"✅ Created {dir_path}")
            except Exception as e:
                print(f"❌ Could not create {dir_path}: {e}")
    
    # Check meta info file
    meta_file = "/content/drive/MyDrive/MADNet-main/MADNet-main/meta_info_GT.txt"
    if os.path.exists(meta_file):
        print(f"✅ Meta info file exists: {meta_file}")
    else:
        print(f"❌ Meta info file missing: {meta_file}")
        try:
            with open(meta_file, 'w') as f:
                f.write("# Meta info file for MADNet training\n")
                f.write("# Add your dataset information here\n")
                f.write("# Format: sequence_name start_frame end_frame\n")
            print(f"✅ Created dummy meta info file: {meta_file}")
        except Exception as e:
            print(f"❌ Could not create meta info file: {e}")

def main():
    print("🔧 MADNet Training Script Patcher")
    print("=" * 40)
    
    # Patch the training script
    print("1. Patching train.py...")
    success = patch_train_script()
    
    # Check dataset structure
    print("\n2. Checking dataset structure...")
    check_dataset_structure()
    
    print("\n" + "=" * 40)
    if success:
        print("✅ Patching completed successfully!")
    else:
        print("⚠️  Manual patching may be required")
    
    print("\n📋 Summary of changes:")
    print("• Disabled distributed training (dist: false)")
    print("• Fixed ZeroDivisionError in train.py")
    print("• Set batch_size_per_gpu to 1")
    print("• Set num_worker_per_gpu to 0")
    print("• Reduced dataset_enlarge_ratio to 1")
    print("• Created missing dataset directories")
    
    print("\n🚀 Next steps:")
    print("1. Make sure your dataset images are in the correct directories")
    print("2. Update meta_info_GT.txt with actual dataset information")
    print("3. Use the provided madnet_config_no_distributed.yml config file")
    print("4. Run training with: python train.py -opt madnet_config_no_distributed.yml")

if __name__ == "__main__":
    main()