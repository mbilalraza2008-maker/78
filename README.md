# Fruit and Vegetable Classification — Streamlit Assignment

## Files
- `app.py` — Streamlit web application
- `requirements.txt` — Python dependencies
- `labels.txt` — one class name per line, in the exact order used during training
- `model.keras` — **your trained model** (not included because it was not provided)

## 1. Add your trained model
Copy your trained Keras model into this folder and name it `model.keras`.
If it has another name, change `MODEL_PATH` near the top of `app.py`.

Create `labels.txt` with one class name per line, matching the model's output order. Example only:

    apple
    banana
    carrot
    potato

Replace these example labels with the actual classes from your dataset.

## 2. Check preprocessing
The starter app resizes images to 224 × 224 and divides pixel values by 255.
Your app must use the same image size, color mode, and preprocessing used when training the model. Update `IMAGE_SIZE` and the preprocessing code in `app.py` if needed.

## 3. Install and run
Use Python 3.10 or 3.11 in a virtual environment:

    pip install -r requirements.txt
    streamlit run app.py

## 4. Deploy
1. Put `app.py`, `requirements.txt`, `labels.txt`, and your model file in one GitHub repository.
2. Open Streamlit Community Cloud and sign in with GitHub.
3. Choose **Create app**, select your repository and `app.py`.
4. Deploy the app.

Large model files may exceed GitHub's normal file limits. Use Git LFS or an approved model-hosting option if needed.

## Important
This is a deployment starter, not a trained classifier. It will not make real predictions until you add your own trained model and correct class labels. The model architecture, output format, image dimensions, and preprocessing must match the code.
