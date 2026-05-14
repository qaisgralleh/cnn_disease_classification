import os
import tifffile as tiff
import numpy as np

def load_data(folder_path):
    data = []
    labels = []

    for file in os.listdir(folder_path):
        if file.endswith(".tif"):
            img_path = os.path.join(folder_path, file)
            img = tiff.imread(img_path)

            if len(img.shape) == 3 and img.shape == (32, 32, 125):

                features = img.reshape(-1, 125)

                if "Health" in file:
                    label = 0
                else:
                    label = 1

                data.extend(features)
                labels.extend([label] * features.shape[0])

    return np.array(data), np.array(labels)
base_path = r"C:\Users\qaisg\OneDrive\Desktop\Kaggle_Prepared"

train_folder = os.path.join(base_path, "train", "HS")
val_folder = os.path.join(base_path, "val", "HS")

X_train, y_train = load_data(train_folder)
X_test, y_test = load_data(val_folder)

print("Train:", X_train.shape)
print("Test:", X_test.shape)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=50)

model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

print("Accuracy:", accuracy)
