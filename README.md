# Celebrity Face Matcher

AI-powered face similarity web application built with DeepFace and VGG-Face.

This project compares a user's face with a custom dataset of Muhteşem Yüzyıl characters and returns the top 3 most similar matches using cosine similarity.

---

## Features

- Face similarity matching
- Webcam photo capture
- Image upload support
- Top 3 similar character ranking
- Similarity percentage display
- Best matching character image
- Streamlit interactive interface

---

## Technologies Used

- Python
- DeepFace
- VGG-Face
- NumPy
- Pillow
- Streamlit

---

## How It Works

1. User uploads or captures a face image
2. DeepFace extracts facial embeddings
3. Cosine similarity compares embeddings
4. The system ranks the most similar characters
5. Results are displayed in the web interface

---

## Project Structure

```bash
dataset/
embeddings/
input/
src/
app.py
requirements.txt
```

---

## Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit app:

```bash
streamlit run app.py
```

---

## Example Interface

Top 3 similar character matches are displayed together with similarity scores and the best matching image.

---

## Notes

- The system uses a pre-trained VGG-Face model.
- No custom training was performed.
- Similarity scores depend heavily on image quality and dataset diversity.

---
