import requests
import os
import time
import numpy as np
import torch
from io import BytesIO
from PIL import Image

__VERSION__ = "v1.0.0"

class CogViewImageGeneratorNode:
    CATEGORY = "QingForge"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("generated_image",)
    OUTPUT_NODE = False
    FUNCTION = "generate_image"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (["cogview-3-flash", "cogview-4-250304", "cogview-4"],),
                "prompt": ("STRING", {"multiline": True, "default": "a girl"}),
                "size": (["1024x1024", "768x1344", "864x1152", "1344x768", "1152x864", "1440x720", "720x1440"],),
                "seed": ("INT", {"default": 656545, "min": 0, "max": 1000000}),
            }
        }

    def generate_image(self, model, prompt, size, seed):
        """Generate image using ZhipuAI CogView model"""
        try:
            # Get API key from environment variable
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                error_msg = "OPENAI_API_KEY environment variable not set. Please set your OpenAI API key."
                print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
                raise Exception(error_msg)

            # API endpoint for image generation
            url = "https://open.bigmodel.cn/api/paas/v4/images/generations"

            # Prepare headers
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }

            # Prepare payload
            payload = {
                "model": model,
                "prompt": prompt,
                "size": size,
                "seed": seed
            }

            print(f"[CogViewImageGeneratorNode] Generating image with model {model}...")
            print(f"[CogViewImageGeneratorNode] Prompt: {prompt}")
            print(f"[CogViewImageGeneratorNode] Size: {size}")
            print(f"[CogViewImageGeneratorNode] Seed: {seed}")

            # Make API request
            response = requests.post(url, headers=headers, json=payload)

            # Check if request was successful
            if response.status_code != 200:
                error_msg = f"API request failed with status code {response.status_code}: {response.text}"
                print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
                raise Exception(error_msg)

            # Parse response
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

            # Convert image to tensor format expected by ComfyUI
            image = Image.open(BytesIO(image_response.content))
            print(f"[CogViewImageGeneratorNode] Image mode: {image.mode}, Size: {image.size}")
            
            # Handle RGBA images by converting to RGB
            if image.mode == 'RGBA':
                # Create a white background
                background = Image.new('RGB', image.size, (255, 255, 255))
                # Paste the RGBA image on the background using the alpha channel as mask
                background.paste(image, mask=image.split()[-1])
                image = background
                print(f"[CogViewImageGeneratorNode] Converted RGBA to RGB with white background")
            elif image.mode != 'RGB':
                # Convert other modes to RGB
                old_mode = image.mode
                image = image.convert('RGB')
                print(f"[CogViewImageGeneratorNode] Converted {old_mode} to RGB")
            
            # Ensure we're working with RGB (not BGR)
            image_np = np.array(image).astype(np.float32) / 255.0
            print(f"[CogViewImageGeneratorNode] NumPy array shape: {image_np.shape}")
            
            # Convert to tensor (B,H,W,C) format
            image_tensor = torch.from_numpy(image_np)[None,]
            
            print(f"[CogViewImageGeneratorNode] Image converted to tensor successfully. Tensor shape: {image_tensor.shape}")
            return (image_tensor,)

        except Exception as e:
            error_msg = f"Image generation failed: {str(e)}"
            print(f"[CogViewImageGeneratorNode] Error: {error_msg}")
            raise Exception(error_msg)