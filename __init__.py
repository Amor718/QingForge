from .webp_saver import SimpleWebpSaverNode
from .image_resizer import SimpleImageResizerNode

NODE_CLASS_MAPPINGS = {
    "ImageToWebpSaver": SimpleWebpSaverNode,
    "SimpleImageResizer": SimpleImageResizerNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageToWebpSaver": f"Amor's Image WebpSaver",
    "SimpleImageResizer": "Amor's Image Resizer",
}
