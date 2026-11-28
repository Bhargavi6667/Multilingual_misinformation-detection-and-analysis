
from flask import Flask, render_template, request, jsonify

from backend.predict import predict_text
from backend.database import (
    init_db,
    save_analysis,
    get_dashboard_stats
)


app = Flask(
    __name__,
    template_folder="frontend/templates",
    static_folder="frontend/static"
)


# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# Analytics Dashboard
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# Analyze submitted claims
@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json()

        if not data or "text" not in data:
            return jsonify({
                "success": False,
                "message": "Please enter some text to analyze."
            }), 400

        text = data["text"]
        result = predict_text(text)

        if result.get("success"):
            save_analysis(text, result)

        return jsonify(result)

    except Exception as error:
        print("Analysis error:", error)

        return jsonify({
            "success": False,
            "message": "An error occurred while analyzing the text."
        }), 500


# Dashboard Statistics API
@app.route("/dashboard-data", methods=["GET"])
def dashboard_data():
    try:
        stats = get_dashboard_stats()

        return jsonify({
            "success": True,
            "stats": stats
        })

    except Exception as error:
        print("Dashboard error:", error)

        return jsonify({
            "success": False,
            "message": "Unable to load dashboard statistics."
        }), 500


if __name__ == "__main__":
    init_db()
    app.run(debug=True, use_reloader=False)
