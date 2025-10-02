import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

CAT_FOLDER = r"C:\Users\om\Cat"
DOG_FOLDER = r"C:\Users\om\Dog"

IMG_SIZE = 64       # Resize images to 64x64
N_COMPONENTS = 100  # PCA components
MAX_IMAGES = 1000   # Use only first 1000 images per class

def load_data(img_size=IMG_SIZE, max_images=MAX_IMAGES):
    data, labels = [], []

    cat_files = os.listdir(CAT_FOLDER)[:max_images]
    print(f" Loading {len(cat_files)} cat images...")
    for idx, file in enumerate(cat_files, 1):
        path = os.path.join(CAT_FOLDER, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (img_size, img_size))
            data.append(img.flatten())
            labels.append(0)  # Cat label
        if idx % 200 == 0:
            print(f"  Loaded {idx} cat images...")

    # Load dog images
    dog_files = os.listdir(DOG_FOLDER)[:max_images]
    print(f" Loading {len(dog_files)} dog images...")
    for idx, file in enumerate(dog_files, 1):
        path = os.path.join(DOG_FOLDER, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (img_size, img_size))
            data.append(img.flatten())
            labels.append(1)  # Dog label
        if idx % 200 == 0:
            print(f"  Loaded {idx} dog images...")

    print(f"Loaded {len(data)} images in total")
    return np.array(data), np.array(labels)

X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n⚙ Applying PCA...")
pca = PCA(n_components=N_COMPONENTS, whiten=True, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)
print(f"Reduced feature size from {X.shape[1]} to {N_COMPONENTS}")

print("\nTraining SVM model...")
model = SVC(kernel='linear', C=10)
model.fit(X_train_pca, y_train)

y_pred = model.predict(X_test_pca)
print("\n Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))