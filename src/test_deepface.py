from deepface import DeepFace

result = DeepFace.verify(
    img1_path="../dataset/test1.jpg",
    img2_path="../dataset/test2.jpg",
    enforce_detection=False
)

print(result)