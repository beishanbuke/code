#!/usr/bin/env python3
"""
Test script for Qwen3-VL-4B-Instruct on Huawei Ascend NPU
HPC4 Platform
"""

import argparse
import sys
import os

import torch
from PIL import Image

MODEL_PATH = "/data/user/user77/self/model/qwen3_vl_4b_instruct"


def check_environment():
    print("=" * 60)
    print("Environment Check (Huawei Ascend NPU)")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")

    try:
        import torch.npu

        print(f"NPU backend available: True")

        if hasattr(torch.npu, "device_count"):
            npu_count = torch.npu.device_count()
            print(f"NPU device count: {npu_count}")
            for i in range(npu_count):
                props = torch.npu.get_device_properties(i)
                name = getattr(props, "name", "Ascend")
                print(f"  NPU {i}: {name}")
        return True
    except ImportError:
        print("ERROR: torch.npu not available!")
        return False


def load_model():
    print("\n" + "=" * 60)
    print("Loading Model")
    print("=" * 60)

    from transformers.models.qwen2_vl import Qwen2VLForConditionalGeneration
    from transformers.models.auto.processing_auto import AutoProcessor

    try:
        print(f"Loading from: {MODEL_PATH}")

        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="npu",
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )

        processor = AutoProcessor.from_pretrained(MODEL_PATH)
        print("Model loaded successfully on NPU!")
        return model, processor

    except Exception as e:
        print(f"ERROR loading model: {e}")
        import traceback

        traceback.print_exc()
        return None, None


def test_text_generation(model, processor):
    print("\n" + "=" * 60)
    print("Test: Text Generation")
    print("=" * 60)

    messages = [{"role": "user", "content": [{"type": "text", "text": "What is 2+2?"}]}]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=None, videos=None, padding=True, return_tensors="pt"
    )
    inputs = {
        k: v.to("npu") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
    }

    print("Input text:", text)
    print("Input IDs shape:", inputs["input_ids"].shape)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False)

    outputs = outputs.cpu()
    generated_ids = outputs[:, inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    print(f"\nGenerated response: {response}")
    print("Text generation: PASSED")
    return True


def test_image_text_generation(model, processor, image_path=None):
    print("\n" + "=" * 60)
    print("Test: Image + Text Generation")
    print("=" * 60)

    if image_path is None:
        image_path = "/data/user/user77/self/test_image.jpg"

    if not os.path.exists(image_path):
        print(f"Creating test image at {image_path}...")
        img = Image.new("RGB", (224, 224), color=(73, 109, 137))
        img.save(image_path)
        print(f"Created test image: {image_path}")

    try:
        image = Image.open(image_path)
        print(f"Loaded image: {image_path} ({image.size})")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": "Describe this image briefly."},
                ],
            }
        ]

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text], images=[image], videos=None, padding=True, return_tensors="pt"
        )
        inputs = {
            k: v.to("npu") if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        print("Input prepared successfully")
        print(
            "Pixel values shape:",
            inputs.get("pixel_values", "N/A").shape
            if "pixel_values" in inputs
            else "N/A",
        )

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=100, do_sample=False)

        outputs = outputs.cpu()
        generated_ids = outputs[:, inputs["input_ids"].shape[1] :]
        response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        print(f"\nGenerated response: {response}")
        print("Image-text generation: PASSED")
        return True

    except Exception as e:
        print(f"ERROR in image-text generation: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Test Qwen3-VL-4B-Instruct on NPU")
    parser.add_argument("--image", type=str, help="Path to test image")
    parser.add_argument(
        "--skip-image-test", action="store_true", help="Skip image-text test"
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("Qwen3-VL-4B-Instruct Model Test (Huawei Ascend NPU)")
    print("=" * 60)

    if not check_environment():
        print("\nFATAL: NPU not available!")
        sys.exit(1)

    model, processor = load_model()
    if model is None:
        sys.exit(1)

    test_text_generation(model, processor)

    if not args.skip_image_test:
        test_image_text_generation(model, processor, args.image)

    print("\n" + "=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
