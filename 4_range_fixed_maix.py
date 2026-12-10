# -*- coding: utf-8 -*-
"""在 MaixCAM 上估算物体到镜头的距离。用 MaixVision 打开后点运行。

相机固定，机械臂不动。距离：

    Z = fy * 占位高度毫米 / 色块像素高度

HEIGHT_MM 和 BLOB_THRESHOLD 都是占位，后期按实拍物体改。
距离只打印，不按 30 cm 截断。

这个文件依赖板上的 maix 模块，不能在电脑上直接跑。
电脑上的验算用 4_range_fixed.py。
"""

from maix import app, camera, display, image

# 320×224 标定得到的 fy。重新标定前不要改。
FY = 221.75037965

# 占位高度，毫米。后期改成实测。现在按 550 ml 矿泉水的常见瓶高。
HEIGHT_MM = 220.0

# 占位颜色阈值，LAB。默认找偏暗的色块。后期按物体颜色改。
BLOB_THRESHOLD = [[0, 80, -128, 127, -128, 127]]


def lens_distance_mm(real_height_mm, pixel_height):
    return FY * float(real_height_mm) / float(pixel_height)


cam = camera.Camera(320, 224)
disp = display.Display()

while not app.need_exit():
    img = cam.read()
    blobs = img.find_blobs(BLOB_THRESHOLD, area_threshold=200, pixels_threshold=200)
    if blobs:
        blob = max(blobs, key=lambda item: item.w() * item.h())
        pixel_height = blob.h()
        if pixel_height > 0:
            distance = lens_distance_mm(HEIGHT_MM, pixel_height)
            text = "{:.0f} mm".format(distance)
            img.draw_string(2, 2, text, image.COLOR_WHITE)
            print(text, "h", pixel_height)
    disp.show(img)
