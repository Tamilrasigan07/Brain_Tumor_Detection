from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import requests


app = Flask(__name__)

# Load the pre-trained model
model = load_model('nas_model.h5')

# Ensure the uploads folder exists
UPLOAD_FOLDER = 'static/uploads/'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Dictionary for class labels and their corresponding suggestions
class_labels = {0: 'glioma', 1: 'meningioma', 2: 'notumor', 3: 'pituitary'}

suggestions = {
    'glioma': 'Consult a neurologist or oncologist. Gliomas may require imaging (e.g., MRI), biopsy, and a treatment plan involving surgery, radiation therapy, or chemotherapy based on the tumor type and stage.',
    'meningioma': 'Meningiomas are often benign but require regular monitoring through imaging. Consult a specialist to determine if surgical removal or radiation therapy is necessary, especially for symptomatic or growing tumors.',
    'notumor': 'No action needed. Maintain a healthy lifestyle, including regular exercise, a balanced diet, and routine check-ups to ensure continued good health.',
    'pituitary': 'Consult an endocrinologist. Pituitary tumors may affect hormone levels and require tests, imaging, and possibly medication or surgery to manage symptoms or growth.'
}

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    suggestion = None
    image_path = None

    if request.method == 'POST':
        file = request.files['file']
        if file:
            # Save the uploaded file
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Load and preprocess the image
            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict the class of the image
            predictions = model.predict(img_array)
            predicted_class_index = np.argmax(predictions)
            prediction_label = class_labels[predicted_class_index]
            prediction = prediction_label
            suggestion = suggestions[prediction_label]

            # Set the image path for rendering in the template
            image_path = filepath

    return render_template('index.html', prediction=prediction, suggestion=suggestion, image_path=image_path)

if __name__ == '__main__':
    app.run(debug=True)
