from .webp_saver import SimpleWebpSaverNode
from .image_resizer import SimpleImageResizerNode
from .text_translator import TextTranslatorNode
from .image_generator import CogViewImageGeneratorNode

NODE_CLASS_MAPPINGS = {
    "ImageToWebpSaver": SimpleWebpSaverNode,
    "SimpleImageResizer": SimpleImageResizerNode,
    "TextTranslator": TextTranslatorNode,
    "CogViewImageGenerator": CogViewImageGeneratorNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageToWebpSaver": f"Amor's Image WebpSaver",
    "SimpleImageResizer": "Amor's Image Resizer",
    "TextTranslator": "Amor's Text Translator",
    "CogViewImageGenerator": "Amor's CogView Image Generator",
}
