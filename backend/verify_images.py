import os
from PIL import Image

path = "dataset"
bad = []
total = 0

for split in ["train", "val", "test"]:
    for cls in ["glioma", "meningioma", "no_tumor", "pituitary"]:

        folder = os.path.join(path, split, cls)

        for file in os.listdir(folder):
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                total += 1
                img_path = os.path.join(folder, file)

                try:
                    with Image.open(img_path) as img:
                        img.verify()
                except Exception:
                    bad.append(img_path)

print("Total images checked:", total)
print("Corrupted images:", len(bad))

if bad:
    print("\nProblematic files:")
    for f in bad[:20]:
        print(f)
else:
    print("All images are readable!")