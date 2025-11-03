import os
import time
from io import BytesIO

import numpy as np
import requests
import cv2
import torch

__VERSION__ = "v1.1.0"

class CogViewImageGeneratorNode:
    CATEGORY = "QingForge"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("generated_image",)
    OUTPUT_NODE = False
    FUNCTION = "generate_image"

    def __init__(self):
        # Initialize reusable properties
        self.api_key = os.environ.get("OPENAI_API_KEY")
        self.url = "https://open.bigmodel.cn/api/paas/v4/images/generations"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        } if self.api_key else {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (["cogview-3-flash", "cogview-4-250304", "cogview-4"],),
                "prompt": ("STRING", {"multiline": True, "default": "a girl"}),
                "size": (["1024x1024", "768x1344", "864x1152", "1344x768", "1152x864", "1440x720", "720x1440"],),
                "seed": ("INT", {"default": 65536, "min": 0, "max": 1000000}),
            }
        }

    def generate_image(self, model, prompt, size, seed):
        """Generate image using ZhipuAI CogView model"""
        try:
            if not self.api_key:
                error_msg = "ZHIPUAI_API_KEY environment variable not set. Please set your ZhipuAI API key."
                print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
                raise Exception(error_msg)

            payload = {
                "model": model,
                "prompt": prompt,
                "size": size,
                "seed": seed
            }

            response = requests.post(self.url, headers=self.headers, json=payload)
            if response.status_code != 200:
                error_msg = f"API request failed with status code {response.status_code}: {response.text}"
                print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
                raise Exception(error_msg)

            try:
                response_data = response.json()
            except Exception as e:
                error_msg = f"Failed to parse JSON response: {str(e)}. Response content: {response.text}"
                print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
                raise Exception(error_msg)

            # Extract image URL from response
            if "data" not in response_data or not response_data["data"]:
                error_msg = "No image data in response"
                print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
                raise Exception(error_msg)

            image_url = response_data["data"][0]["url"]
            print(f"[CogViewImageGeneratorNode] Image generated successfully. URL: {image_url}")

            # Download the image
            image_response = requests.get(image_url)
            if image_response.status_code != 200:
                error_msg = f"Failed to download image from URL. Status code: {image_response.status_code}"
                print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
                raise Exception(error_msg)

            # Convert image to numpy array format expected by ComfyUI
            # image = Image.open(BytesIO(image_response.content))
            image = cv2.imdecode(np.frombuffer(image_response.content, np.uint8), cv2.IMREAD_COLOR)
            # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_np = image.astype(np.float32) / 255.0
            # image_np = np.expand_dims(image_np, axis=0)

            # Convert to tensor (B,H,W,C) format
            image_tensor = torch.from_numpy(image_np)[None,]
            return (image_tensor,)

        except Exception as e:
            error_msg = f"Image generation failed: {str(e)}"
            print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
            raise Exception(error_msg)
