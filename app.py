import streamlit as st
import pickle
import numpy as np
from collections import defaultdict
from deepface import DeepFace
from PIL import Image
import os

DATABASE_PATH = "embeddings/celebrity_embeddings.pkl"
LOW_CONFIDENCE_THRESHOLD = 0.30

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def format_name(name):
    parts = name.split("_")
    return " ".join(word.capitalize() for word in parts)

def display_score(score):
    normalized = max(0, min(100, (score / 0.45) * 100))
    return normalized

def match_face(user_image_path):
    with open(DATABASE_PATH, "rb") as f:
        database = pickle.load(f)

    user_embedding = DeepFace.represent(
        img_path=user_image_path,
        model_name="VGG-Face",
        enforce_detection=True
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
    return final_results, user_embedding # buraya da user_embedding ekledik

# st.set_page_config(page_title="Celebrity Face Matcher", layout="centered")
st.set_page_config(page_title="Celebrity Face Matcher", layout="wide")

st.markdown("""
<style>
/* Genel sayfa */
.stApp {
    background: linear-gradient(135deg, #080b12 0%, #111827 50%, #1f2937 100%);
}

/* Ana içerik genişliği */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Başlık */
h1 {
    text-align: center;
    font-size: 48px !important;
    color: #f8fafc;
    margin-bottom: 0.5rem;
}

p {
    color: #e5e7eb;
}

/* Buton */
.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #db2777);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.7rem 1.4rem;
    font-weight: 700;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6d28d9, #be185d);
    color: white;
}

/* Görseller */
img {
    border-radius: 16px;
}

/* File uploader alanı */
[data-testid="stFileUploader"] {
    background-color: rgba(255,255,255,0.06);
    padding: 1rem;
    border-radius: 16px;
}

/* Başlıklar */
h2, h3 {
    color: #f8fafc;
}

/* Alert */
[data-testid="stAlert"] {
    border-radius: 14px;
}
</style>
""", unsafe_allow_html=True)



st.title("Face Similarity-Based Celebrity Matching System")
st.write("Upload a face photo and find out which Muhteşem Yüzyıl character you resemble most.")

uploaded_file = st.file_uploader("Upload your image", type=["jpg", "jpeg", "png"])
camera_file = st.camera_input("Or take a photo with your camera")

input_file = uploaded_file if uploaded_file is not None else camera_file

if input_file is not None:
    os.makedirs("input", exist_ok=True)
    user_image_path = "input/user_uploaded.jpg"

    with open(user_image_path, "wb") as f:
        f.write(input_file.getbuffer())

    image = Image.open(input_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Find My Match"):
        with st.spinner("Analyzing your face and searching for the closest Muhteşem Yüzyıl character..."):
            try:
                results, user_embedding = match_face(user_image_path)
            except Exception:
                st.error("No face detected. Please upload or capture a clear face image.")
                st.stop()

        best_match = results[0]

        st.subheader("🏆 Top 3 Character Matches")

        # cols = st.columns(3)
        cols = st.columns(3, gap="large")

        for i, result in enumerate(results[:3]):
            character_name = result["name"]
            character_folder = f"dataset/{character_name}"

            image_path = None
            if os.path.exists(character_folder):
                images = os.listdir(character_folder)
                if images:
                    image_path = os.path.join(character_folder, images[0])

            with cols[i]:
                if image_path:
                    st.image(image_path, use_container_width=True)

                st.markdown(f"### {i + 1}. {format_name(character_name)}")
                st.write(f"Similarity: **{display_score(result['avg_score']):.2f}%**")
                st.write(f"Best photo score: `{result['max_score']:.4f}`")

        st.subheader("Final Result")
        st.markdown(f"## You look like **{format_name(best_match['name'])}**")
        st.write(f"**Match Score:** {display_score(best_match['avg_score']):.2f}%")

        character_name = best_match["name"]
        character_folder = f"dataset/{character_name}"

        best_image = None
        best_score = -1

        if os.path.exists(character_folder):
            images = os.listdir(character_folder)

            with st.spinner("Finding the most similar photo of this character..."):
                for img_name in images:
                    img_path = os.path.join(character_folder, img_name)

                    try:
                        emb = DeepFace.represent(
                            img_path=img_path,
                            model_name="VGG-Face",
                            enforce_detection=True
                        )[0]["embedding"]

                        score = cosine_similarity(user_embedding, emb)

                        if score > best_score:
                            best_score = score
                            best_image = img_path

                    except:
                        continue

            if best_image:
                st.image(
                    best_image,
                    caption=f"Most similar photo: {format_name(character_name)}",
                    use_container_width=True
                )