from flask import Flask, render_template, request, jsonify, redirect, url_for
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200MB

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'video' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    filename = file.filename
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    file.save(save_path)
    # Here, trigger your YOLOv8/DeepSORT processing (async recommended)
    # For now, just simulate and return:
    return jsonify({'result_url': url_for('results')})

@app.route('/results')
def results():
    # Render your results page here!
    return render_template('results.html')

if __name__ == '__main__':
    app.run(debug=True)