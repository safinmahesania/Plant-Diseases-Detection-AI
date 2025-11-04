import os
import shutil
import random
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

original_dataset_path = "dataset/original_dataset"
binary_dataset_path = "dataset/binary_dataset"
classes = ["healthy", "diseased"]
VALID_EXT = ('.jpg', '.jpeg', '.png')
healthy_dataset_folders = ["Pepper__bell___healthy", "Potato___healthy", "Tomato___healthy"]

os.makedirs(os.path.join(binary_dataset_path, classes[0]), exist_ok=True)
os.makedirs(os.path.join(binary_dataset_path, classes[1]), exist_ok=True)

for folder in os.listdir(original_dataset_path):
    folder_path = os.path.join(original_dataset_path, folder)
    if not os.path.isdir(folder_path):
        continue

    if folder in healthy_dataset_folders:
        binary_dataset_subpath = classes[0]
    else:
        binary_dataset_subpath = classes[1]

    for file in os.listdir(folder_path):
        original_dataset_file = os.path.join(folder_path, file)
        binary_dataset_file = os.path.join(binary_dataset_path, binary_dataset_subpath, file)
        shutil.copy(original_dataset_file, binary_dataset_file)

for cls in classes:
    path = os.path.join(binary_dataset_path, cls)
    print(f"{cls}: {len(os.listdir(path))} images")


def show_random_samples_of_both_classes(num_each):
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
            print(f"No images found in {cls} folder.\n")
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
                all_samples.append((cls, img))
            except Exception as e:
                print(f"Could not read {img_name} in {cls}: {e}")

    # displaying random samples for each class
    if len(all_samples) == 0:
        print("No images to display.")
        return

    plt.figure(figsize=(15, 6))

    for i, (cls, img) in enumerate(all_samples):
        plt.subplot(2, len(all_samples) // 2, i + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(cls)

    plt.tight_layout()
    plt.show()


# displaying random samples for each class
show_random_samples_of_both_classes(num_each=10)

# Splitting dataset
dataset_split = {"train": 0.7, "val": 0.2, "test": 0.1}

# Moving 10% test dataset into test folder
test_dataset_path = "dataset/test_dataset"

# creating test folder
for cls in classes:
    os.makedirs(os.path.join(test_dataset_path, cls), exist_ok=True)

# Moving 10% images to test forder
for cls in classes:
    cls_source = os.path.join(binary_dataset_path, cls)
    cls_test = os.path.join(test_dataset_path, cls)

    # list all files in the healthy and diseased folder
    images = os.listdir(cls_source)

    # checking if the folder has any image
    if len(images) == 0:
        print(f"No images found in {cls_source}.")
        continue

    n_test = max(1, int(len(images) * dataset_split["test"]))  # atleast 1 image
    test_images = random.sample(images, n_test)

    for img in test_images:
        src = os.path.join(cls_source, img)
        dest = os.path.join(cls_test, img)
        shutil.copy(src, dest)

# splitting dataset into train validate sets
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.222,
)

# training generator (70% of total dataset)
train_generator = train_datagen.flow_from_directory(
    binary_dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    subset="training",
)

# validation set generator (20% of total dataset)
validation_generator = train_datagen.flow_from_directory(
    binary_dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    subset="validation",
)

# validation set generator (10% of total dataset)
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    test_dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    shuffle=False,
)

