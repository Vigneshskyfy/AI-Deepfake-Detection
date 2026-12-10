import os
from flask import Flask, render_template_string, request
from werkzeug.utils import secure_filename
from pathlib import Path
import tempfile


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Deepfake Detector</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        * { box-sizing: border-box; }

        body {
            margin: 0;
            font-family: Arial, sans-serif;
            background: #0b1120;
            color: white;
            min-height: 100vh;
        }

        header {
            padding: 25px 8%;
            border-bottom: 1px solid #263247;
            font-size: 23px;
            font-weight: bold;
        }

        header span, h1 span { color: #38bdf8; }

        main {
            max-width: 850px;
            margin: 75px auto;
            padding: 20px;
            text-align: center;
        }

        h1 { font-size: 44px; margin-bottom: 18px; }

        .subtitle { color: #94a3b8; line-height: 1.6; }

        .upload-box {
            margin-top: 40px;
            padding: 45px 25px;
            border: 2px dashed #334155;
            border-radius: 18px;
            background: #111c30;
        }

        input[type=file] {
            display: block;
            margin: 25px auto;
            max-width: 100%;
        }

        video {
            width: 100%;
            max-width: 500px;
            margin-top: 20px;
            border-radius: 12px;
        }

        button {
            background: #0284c7;
            color: white;
            border: none;
            padding: 14px 30px;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
        }

        button:hover { background: #0369a1; }

        .result {
            margin-top: 30px;
            padding: 25px;
            background: #111c30;
            border-radius: 15px;
        }

        .fake { color: #f87171; }
        .real { color: #4ade80; }
        .error { color: #f87171; margin-top: 20px; }

        .note {
            color: #94a3b8;
            font-size: 13px;
            line-height: 1.6;
        }

        footer {
            text-align: center;
            color: #64748b;
            padding: 30px;
        }
    </style>
</head>

<body>

<header>DEEPFAKE<span> DETECTOR</span></header>

<main>
    <h1>Detect What's <span>Real.</span></h1>

    <p class="subtitle">
        AI-powered video analysis to help identify
        manipulated and synthetic videos.
    </p>

    <div class="upload-box">
        <h2>Upload Your Video</h2>
        <p class="subtitle">Supported formats: MP4, AVI, MOV, MKV</p>

        <form method="POST" enctype="multipart/form-data">
            <input
                type="file"
                name="video"
                id="videoUpload"
                accept=".mp4,.avi,.mov,.mkv"
                required
            >

            <video id="videoPreview" controls style="display:none;"></video>

            <br><br>
            <button type="submit">Analyse Video</button>
        </form>
    </div>

    {% if result %}
    <div class="result">
        <h2>Detection Result</h2>

        <h1 class="{{ 'fake' if result.prediction == 'FAKE' else 'real' }}">
            {{ result.prediction }}
        </h1>

        <p>Model score: <strong>{{ result.confidence }}%</strong></p>
        <p>FAKE score: {{ result.fake_score }}%</p>
        <p>REAL score: {{ result.real_score }}%</p>
        <p>Frames analysed: {{ result.frames }}</p>

        <p class="note">
            This is the model's confidence estimate,
            not a guarantee that the video is genuine or fake.
        </p>
    </div>
    {% endif %}

    {% if error %}
        <p class="error">{{ error }}</p>
    {% endif %}

</main>

<footer>AI Deepfake Detection Project</footer>

<script>
    const upload = document.getElementById("videoUpload");
    const preview = document.getElementById("videoPreview");

    upload.addEventListener("change", function() {
        const file = this.files[0];

        if (file) {
            if (preview.src) {
                URL.revokeObjectURL(preview.src);
            }

            preview.src = URL.createObjectURL(file);
            preview.style.display = "block";
        }
    });
</script>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":

        uploaded_file = request.files.get("video")

        if not uploaded_file or not uploaded_file.filename:
            error = "Please select a video."
        else:
            filename = secure_filename(uploaded_file.filename)
            extension = Path(filename).suffix.lower().lstrip(".")

            if extension not in ALLOWED_EXTENSIONS:
                error = "Unsupported video format."
            else:
                try:
                    with tempfile.TemporaryDirectory() as temp_dir:

                        video_path = Path(temp_dir) / filename
                        uploaded_file.save(video_path)
                        from predict_video import predict_video

                        result = predict_video(video_path)

                except Exception as e:
                    error = f"Video analysis failed: {e}"

    return render_template_string(
        HTML,
        result=result,
        error=error
    )


@app.errorhandler(413)
def file_too_large(error):
    return "Video is too large. Maximum upload size is 200 MB.", 413


if __name__ == "__main__":

    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)