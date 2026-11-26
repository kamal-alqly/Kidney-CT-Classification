import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

tf.keras.backend.clear_session()

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

BASE_DIR = r"C:\Users\ALMasdar\Desktop\الكلاء\الكلاء\dataset"
VAL_DIR = os.path.join(BASE_DIR, "validation")
MODEL_PATH = r"C:\Users\ALMasdar\Desktop\الكلاء\الكلاء\kidney_vgg16_model.h5"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
)

class_names = list(val_gen.class_indices.keys())
print("Classes:", val_gen.class_indices)

best_model = tf.keras.models.load_model(MODEL_PATH)

# التقييم على validation فقط (مجلد test غير مستدعى نهائياً)
val_gen.reset()
preds = best_model.predict(val_gen)
y_pred = np.argmax(preds, axis=1)
y_true = val_gen.classes

val_acc = accuracy_score(y_true, y_pred)
print(f"\nValidation Accuracy: {val_acc*100:.2f}%")

print("\nClassification Report (Validation):")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
plt.colorbar(im, ax=ax)

ax.set_xticks(range(len(class_names)))
ax.set_yticks(range(len(class_names)))
ax.set_xticklabels(class_names, rotation=20)
ax.set_yticklabels(class_names)

for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (Validation)")
plt.tight_layout()
plt.show()