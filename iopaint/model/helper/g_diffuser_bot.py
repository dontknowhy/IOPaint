import cv2
import numpy as np


def expand_image(cv2_img, top: int, right: int, bottom: int, left: int):
    """把图像向外扩 ``top/right/bottom/left`` 像素，返回 (扩图, 掩膜)。

    扩出来的区域在新图里用 BORDER_REPLICATE 填充，掩膜上标 255（待重绘）；
    原图区域在掩膜上是 0。
    """
    assert cv2_img.shape[2] == 3
    origin_h, origin_w = cv2_img.shape[:2]

    new_img = cv2.copyMakeBorder(
        cv2_img, top, bottom, left, right, cv2.BORDER_REPLICATE
    )

    mask_image = np.zeros((origin_h, origin_w), np.uint8)
    mask_image = cv2.copyMakeBorder(
        mask_image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    return new_img, mask_image


if __name__ == "__main__":
    from pathlib import Path

    image_path = Path(__file__).parents[2] / "tests" / "bunny.jpeg"
    init_image = cv2.imread(str(image_path))
    init_image, mask_image = expand_image(
        init_image,
        top=0,
        right=0,
        bottom=0,
        left=100,
    )
    print(mask_image.dtype, mask_image.min(), mask_image.max())
    print(init_image.dtype, init_image.min(), init_image.max())
    cv2.imwrite("expanded_image.png", init_image)
    cv2.imwrite("expanded_mask.png", mask_image)
