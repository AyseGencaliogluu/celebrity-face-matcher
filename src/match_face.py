import pickle
import numpy as np
from collections import defaultdict
from deepface import DeepFace

DATABASE_PATH = "embeddings/celebrity_embeddings.pkl"
USER_IMAGE_PATH = "input/user.jpg"

LOW_CONFIDENCE_THRESHOLD = 0.30

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def format_name(name):
    parts = name.split("_")
    return " ".join(word.capitalize() for word in parts)

with open(DATABASE_PATH, "rb") as f:
    database = pickle.load(f)

user_embedding = DeepFace.represent(
    img_path=USER_IMAGE_PATH,
    model_name="VGG-Face",
    enforce_detection=False
)[0]["embedding"]

grouped_scores = defaultdict(list)

for item in database:
    similarity = cosine_similarity(user_embedding, item["embedding"])
    grouped_scores[item["name"]].append(similarity)

final_results = []
for name, scores in grouped_scores.items():
    avg_score = sum(scores) / len(scores)
    max_score = max(scores)
    final_results.append({
        "name": name,
        "avg_score": avg_score,
        "max_score": max_score
    })

final_results.sort(key=lambda x: x["avg_score"], reverse=True)

print("\nTop 3 Character Matches:")
for i, result in enumerate(final_results[:3], start=1):
    print(
        f"{i}. {format_name(result['name'])} | "
        f"Average Score: {result['avg_score']:.4f} | "
        f"Best Photo Score: {result['max_score']:.4f}"
    )

best_match = final_results[0]

print("\nFinal Result:")
print(f"Closest Match: {format_name(best_match['name'])}")
print(f"Match Score: {best_match['avg_score']:.4f}")

if best_match["avg_score"] < LOW_CONFIDENCE_THRESHOLD:
    print("Status: Low-confidence match")
    print("Note: No strong match found in the current dataset.")
else:
    print("Status: Stronger match found")