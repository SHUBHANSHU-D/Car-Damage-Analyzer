import os

import os

dataset_path = os.path.dirname(os.path.abspath(__file__))
folders = ["dataset/train", "valid", "test"]

for folder in folders:

    print(f"\n{folder.upper()} DATA")

    folder_path = os.path.join(dataset_path, folder)

    for category in os.listdir(folder_path):

        category_path = os.path.join(folder_path, category)

        if os.path.isdir(category_path):

            images = [
                f for f in os.listdir(category_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            print(category, ":", len(images), "images")