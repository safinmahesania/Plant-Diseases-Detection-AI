import os
import shutil
import random
import matplotlib.pyplot as plt

original_dataset_path = "dataset/original_dataset"
binary_dataset_path = "dataset/binary_dataset"

healthy_dataset_folders = ["Pepper__bell___healthy", "Potato___healthy", "Tomato___healthy"]

os.makedirs(os.path.join(binary_dataset_path, 'healthy'), exist_ok=True)
os.makedirs(os.path.join(binary_dataset_path, 'diseased'), exist_ok=True)

for folder in os.listdir(original_dataset_path):
    folder_path = os.path.join(original_dataset_path, folder)
    if not os.path.isdir(folder_path):
        continue

    if folder in healthy_dataset_folders:
        binary_dataset_subpath = 'healthy'
    else:
        binary_dataset_subpath = 'diseased'

    for file in os.listdir(folder_path):
        original_dataset_file = os.path.join(folder_path, file)
        binary_dataset_file = os.path.join(binary_dataset_path, binary_dataset_subpath, file)
        shutil.copy(original_dataset_file, binary_dataset_file)

for cls in ["healthy", "diseased"]:
    path = os.path.join(binary_dataset_path, cls)
    print(f"{cls}: {len(os.listdir(path))} images")

binary_dataset_path = "dataset/binary_dataset"
VALID_EXT = ('.jpg', '.jpeg', '.png')


def show_random_samples_of_both_classes(num_each):
    classes = ["healthy", "diseased"]
    all_samples = []

    for cls in classes:
        folder = os.path.join(binary_dataset_path, cls)

        # checking if folder exists
        if not os.path.exists(folder):
            print(f"Folder not found: {folder}")
            continue

        # filtering valid image files
        images = [f for f in os.listdir(folder) if f.lower().endswith(VALID_EXT)]

        # if no images
        if len(images) == 0:
            print(f"⚠ No images found in {cls} folder.\n")
            continue
        else:
            print(f"{cls}: {len(images)} image files found.")

        # Pick samples safely
        sample = random.sample(images, min(num_each, len(images)))

        for img_name in sample:
            img_path = os.path.join(folder, img_name)
            try:
                # checking if image is readable
                img = plt.imread(img_path)
                all_samples.append((cls, img, img_name))
            except Exception as e:
                print(f"Could not read {img_name} in {cls}: {e}")

    # displaying random samples for each class
    if len(all_samples) == 0:
        print("No images to display.")
        return

    plt.figure(figsize=(15, 6))

    for i, (cls, img, img_name) in enumerate(all_samples):
        plt.subplot(2, len(all_samples) // 2, i + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(cls)

    plt.tight_layout()
    plt.show()


# displaying random samples for each class
show_random_samples_of_both_classes(num_each=10)

