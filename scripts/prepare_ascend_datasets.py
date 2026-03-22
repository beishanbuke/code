#!/usr/bin/env python3
"""
准备 POPE 数据集到本地指定位置
适用于华为昇腾环境
"""

import os
import json
from pathlib import Path
from datasets import load_dataset

# 数据集保存路径
DATASET_ROOT = "/data/user/user77/self/data/pope_datasets"

def prepare_pope_hard_with_guide():
    """准备 POPE-HARD-w-guide 数据集"""
    print("准备 POPE-HARD-w-guide 数据集...")
    
    save_dir = Path(DATASET_ROOT) / "pope-hard-w-guide"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        dataset = load_dataset("CMU-AIRe/POPE-HARD-w-guide", split="train")
        
        # 保存为 JSONL
        output_file = save_dir / "train.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        
        print(f"  ✓ 已保存到 {output_file}, 共 {len(dataset)} 条")
        return str(save_dir)
    except Exception as e:
        print(f"  ✗ 加载失败: {e}")
        return None


def prepare_open_reasoner_datasets():
    """准备 Open Reasoner Zero 数据集"""
    datasets_config = [
        ("open_reasoner_zero_57k", 
         "https://raw.githubusercontent.com/Open-Reasoner-Zero/Open-Reasoner-Zero/refs/heads/main/data/orz_math_57k_collected.json"),
        ("open_reasoner_zero_extended_72k",
         "https://raw.githubusercontent.com/Open-Reasoner-Zero/Open-Reasoner-Zero/refs/heads/main/data/orz_math_72k_collection_extended.json"),
        ("open_reasoner_zero_hard_13k",
         "https://raw.githubusercontent.com/Open-Reasoner-Zero/Open-Reasoner-Zero/refs/heads/main/data/orz_math_13k_collection_hard.json"),
    ]
    
    for name, url in datasets_config:
        print(f"准备 {name} 数据集...")
        try:
            dataset = load_dataset("json", data_files=url, split="train")
            
            save_dir = Path(DATASET_ROOT) / name
            save_dir.mkdir(parents=True, exist_ok=True)
            
            output_file = save_dir / "train.jsonl"
            with open(output_file, "w", encoding="utf-8") as f:
                for item in dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
            print(f"  ✓ 已保存到 {output_file}, 共 {len(dataset)} 条")
        except Exception as e:
            print(f"  ✗ 加载失败: {e}")


def prepare_test_datasets():
    """准备测试数据集"""
    test_datasets = [
        ("aime_2024", "AI-MO/aimo-validation-aime", "train"),
        ("amc_2023", "AI-MO/aimo-validation-amc", "train"),
        ("math_500", "HuggingFaceH4/MATH-500", "test"),
    ]
    
    for name, repo, split in test_datasets:
        print(f"准备 {name} 数据集...")
        try:
            dataset = load_dataset(repo, split=split)
            
            save_dir = Path(DATASET_ROOT) / name
            save_dir.mkdir(parents=True, exist_ok=True)
            
            output_file = save_dir / f"{split}.jsonl"
            with open(output_file, "w", encoding="utf-8") as f:
                for item in dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
            print(f"  ✓ 已保存到 {output_file}, 共 {len(dataset)} 条")
        except Exception as e:
            print(f"  ✗ 加载失败: {e}")


def create_ascend_dataset_config():
    """创建昇腾版本的数据集配置文件"""
    config = {
        "dataset_root": DATASET_ROOT,
        "train_datasets": {
            "pope_hard_w_guide": f"{DATASET_ROOT}/pope-hard-w-guide/train.jsonl",
            "open_reasoner_zero_57k": f"{DATASET_ROOT}/open_reasoner_zero_57k/train.jsonl",
            "open_reasoner_zero_extended_72k": f"{DATASET_ROOT}/open_reasoner_zero_extended_72k/train.jsonl",
            "open_reasoner_zero_hard_13k": f"{DATASET_ROOT}/open_reasoner_zero_hard_13k/train.jsonl",
        },
        "test_datasets": {
            "aime_2024": f"{DATASET_ROOT}/aime_2024/train.jsonl",
            "amc_2023": f"{DATASET_ROOT}/amc_2023/train.jsonl",
            "math_500": f"{DATASET_ROOT}/math_500/test.jsonl",
        }
    }
    
    config_file = Path(DATASET_ROOT) / "ascend_dataset_config.json"
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"\n配置文件已保存到: {config_file}")
    return config


def main():
    print("=" * 60)
    print("准备 POPE 数据集 (华为昇腾环境)")
    print("=" * 60)
    print(f"数据集保存路径: {DATASET_ROOT}\n")
    
    # 创建目录
    Path(DATASET_ROOT).mkdir(parents=True, exist_ok=True)
    
    # 准备各数据集
    prepare_pope_hard_with_guide()
    print()
    prepare_open_reasoner_datasets()
    print()
    prepare_test_datasets()
    print()
    
    # 创建配置文件
    create_ascend_dataset_config()
    
    print("\n" + "=" * 60)
    print("数据集准备完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
