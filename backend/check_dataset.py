import os

path = "dataset"
splits = ["train", "val", "test"]
total = 0

for s in splits:
    print(f"\n========== {s.upper()} ==========")
    st = 0

    for c in ["glioma", "meningioma", "no_tumor", "pituitary"]:
        p = os.path.join(path, s, c)

        imgs = [
            f for f in os.listdir(p)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        n = len(imgs)
        st += n
        print(f"{c}: {n}")

    print(f"Subtotal: {st}")
    total += st

print(f"\nTOTAL MRI IMAGES: {total}")