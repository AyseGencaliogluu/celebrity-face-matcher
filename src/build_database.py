import os
import pickle
from deepface import DeepFace

DATASET_PATH = "dataset"
OUTPUT_PATH = "embeddings/celebrity_embeddings.pkl"

database = []

for person_name in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_path):
        continue

    print(f"Processing: {person_name}")

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        try:
            embedding = DeepFace.represent(
                img_path=img_path,
                model_name="VGG-Face",
                enforce_detection=False
            )[0]["embedding"]

            database.append({
                "name": person_name,
                "embedding": embedding
            })

        except Exception as e:
            print(f"Error processing {img_path}: {e}")

# Kaydet
with open(OUTPUT_PATH, "wb") as f:
    pickle.dump(database, f)

print("Database created successfully!")