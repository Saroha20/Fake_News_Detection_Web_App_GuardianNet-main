import pickle
import re
import string
from flask import Flask, request, render_template

def wordopt(text):
    text = text.lower()
    text = re.sub('\\[.*?\\]', '', text)
    text = re.sub("\\\\W", " ", text)
    text = re.sub('https?://\\S+|www\\.\\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\\w*\\d\\w*', '', text)
    return text

vectorizer = pickle.load(open("models/vectorizer.pkl", 'rb'))


models = {
    "lr": pickle.load(open("models/model_lr.pkl", 'rb')),
    "dt": pickle.load(open("models/model_dt.pkl", 'rb')),
    "gb": pickle.load(open("models/model_gb.pkl", 'rb'))
}

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        
        news_text = request.form['news_text']
        model_choice = request.form['model_selector']

        processed_text = wordopt(news_text)
        vectorized_text = vectorizer.transform([processed_text])

        selected_model = models[model_choice]
        prediction = selected_model.predict(vectorized_text)[0]

        if prediction == 1:
            result = "This looks like a Real News article."
            prediction_class = "real-news"
        else:
            result = "This looks like a Fake News article."
            prediction_class = "fake-news"
        
        return render_template(
            'index.html', 
            prediction_text=result,
            prediction_class=prediction_class,
            news_text=news_text,
            model_selected=model_choice
        )

if __name__ == '__main__':
    app.run(debug=True)