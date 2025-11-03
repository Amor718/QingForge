from .webp_saver import SimpleWebpSaverNode
from .image_resizer import SimpleImageResizerNode
from .text_translator import TextTranslatorNode

NODE_CLASS_MAPPINGS = {
    "ImageToWebpSaver": SimpleWebpSaverNode,
    "SimpleImageResizer": SimpleImageResizerNode,
    "TextTranslator": TextTranslatorNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageToWebpSaver": f"Amor's Image WebpSaver",
    "SimpleImageResizer": "Amor's Image Resizer",
    "TextTranslator": "Amor's Text Translator",
}
