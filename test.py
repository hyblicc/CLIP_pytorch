import os
from PIL import Image

#简单验证模型能力
file =""

Image_dir = ""
for filename in os.listdir(Image_dir):
    if file == filename:
        img_path = os.path.join(Image_dir, filename)
        img = Image.open(img_path)
        img.show()