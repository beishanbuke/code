#!/usr/bin/env python3
"""
Test script for Qwen3-VL-4B-Instruct model
Usage: python test_qwen3_vl.py [--image <image_path>] [--prompt <prompt>]
"""

import argparse
import sys
import os

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import torch
from transformers.models.qwen2_vl import Qwen2VLForConditionalGeneration
from transformers.models.auto.processing_auto import AutoProcessor
from PIL import Image

MODEL_PATH = "/data/user/user77/self/model/qwen3_vl_4b_instruct"


def check_environment():
    """Check GPU availability and memory"""
    print("=" * 60)
    print("Environment Check")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(
            f"Device type: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}"
        )
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}")
            print(f"    Memory: {props.total_memory / 1024**3:.2f} GB")

        free_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\nGPU memory available: ~{free_mem:.2f} GB")
        return True
    else:
        print("ERROR: No GPU available!")
        return False


def load_model():
    """Load Qwen2-VL model and processor"""
    print("\n" + "=" * 60)
    print("Loading Model")
    print("=" * 60)

    try:
        print(f"Loading from: {MODEL_PATH}")

        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2"
            if torch.cuda.is_available()
            else "eager",
        )

        processor = AutoProcessor.from_pretrained(MODEL_PATH)

        print("Model loaded successfully!")
        return model, processor

    except Exception as e:
        print(f"ERROR loading model: {e}")
        import traceback

        traceback.print_exc()
        return None, None


def test_text_generation(model, processor):
    """Test text-only generation"""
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
        k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
    }

    print("Input text:", text)
    print("Input IDs shape:", inputs["input_ids"].shape)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
        )

    generated_ids = outputs[:, inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    print(f"\nGenerated response: {response}")
    print("Text generation: PASSED")
    return True


def test_image_text_generation(model, processor, image_path=None):
    """Test image + text generation"""
    print("\n" + "=" * 60)
    print("Test: Image + Text Generation")
    print("=" * 60)

    if image_path is None:
        image_path = "/data/user/user77/self/test_image.jpg"

    if not os.path.exists(image_path):
        print(f"WARNING: Test image not found at {image_path}")
        print("Creating a test image...")
        try:
            img = Image.new("RGB", (224, 224), color=(73, 109, 137))
            img.save(image_path)
            print(f"Created test image: {image_path}")
        except Exception as e:
            print(f"Could not create test image: {e}")
            print("Skipping image test.")
            return False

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
            k: v.to("cuda") if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        print("Input prepared successfully")
        print(
            "Pixel values shape:",
            inputs["pixel_values"].shape if "pixel_values" in inputs else "N/A",
        )

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
            )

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
    parser = argparse.ArgumentParser(description="Test Qwen3-VL-4B-Instruct model")
    parser.add_argument("--image", type=str, help="Path to test image")
    parser.add_argument(
        "--prompt",
        type=str,
        default="What is shown in this image?",
        help="Prompt for image",
    )
    parser.add_argument(
        "--skip-image-test", action="store_true", help="Skip image-text test"
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("Qwen3-VL-4B-Instruct Model Test")
    print("=" * 60)

    if not check_environment():
        print("\nFATAL: GPU not available. Please run on a GPU-enabled machine.")
        sys.exit(1)

    model, processor = load_model()
    if model is None:
        sys.exit(1)

    test_text_generation(model, processor)

    if not args.skip_image_test:
        test_image_text_generation(model, processor, args.image)

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
