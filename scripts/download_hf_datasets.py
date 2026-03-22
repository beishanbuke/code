#!/usr/bin/env python3
"""
下载 Hugging Face 数据集到本地
"""

import json
import os
from pathlib import Path

DATASET_ROOT = "/data/user/user77/self/data/pope_datasets"

def download_math_500():
    """下载 MATH-500 数据集"""
    print("下载 MATH-500...")
    from datasets import load_dataset
    
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
    output_file = Path(DATASET_ROOT) / "math_500" / "test.jsonl"
    
    with open(output_file, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"  ✓ 已保存 {len(dataset)} 条到 {output_file}")


def download_aime_2024():
    """下载 AIME 2024 数据集"""
    print("下载 AIME 2024...")
    from datasets import load_dataset
    
    dataset = load_dataset("AI-MO/aimo-validation-aime", split="train")
    dataset = dataset.filter(lambda x: "2024" in x.get("url", ""))
    output_file = Path(DATASET_ROOT) / "aime_2024" / "train.jsonl"
    
    with open(output_file, "w", encoding="utf-8") as f:
        for item in dataset:
            record = {
                "problem": item.get("problem", ""),
                "answer": str(item.get("answer", "")),
                "url": item.get("url", "")
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    print(f"  ✓ 已保存 {len(dataset)} 条到 {output_file}")


def download_amc_2023():
    """下载 AMC 2023 数据集"""
    print("下载 AMC 2023...")
    from datasets import load_dataset
    
    dataset = load_dataset("AI-MO/aimo-validation-amc", split="train")
    dataset = dataset.filter(lambda x: "2023" in x.get("url", ""))
    output_file = Path(DATASET_ROOT) / "amc_2023" / "train.jsonl"
    
    with open(output_file, "w", encoding="utf-8") as f:
        for item in dataset:
            record = {
                "problem": item.get("problem", ""),
                "answer": str(item.get("answer", "")),
                "url": item.get("url", "")
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    print(f"  ✓ 已保存 {len(dataset)} 条到 {output_file}")


def download_pope_hard():
    """下载 POPE-HARD 数据集"""
    print("下载 POPE-HARD-w-guide...")
    from datasets import load_dataset
    
    try:
        dataset = load_dataset("CMU-AIRe/POPE-HARD-w-guide", split="train")
        output_file = Path(DATASET_ROOT) / "pope-hard-w-guide" / "train.jsonl"
        
        with open(output_file, "w", encoding="utf-8") as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        
        print(f"  ✓ 已保存 {len(dataset)} 条到 {output_file}")
    except Exception as e:
        print(f"  ✗ 下载失败: {e}")


def main():
    print("=" * 60)
    print("下载 Hugging Face 数据集")
    print("=" * 60)
    
    # 创建目录
    Path(DATASET_ROOT).mkdir(parents=True, exist_ok=True)
    
    download_math_500()
    download_aime_2024()
    download_amc_2023()
    download_pope_hard()
    
    print("=" * 60)
    print("下载完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
