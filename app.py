import os
import random
from flask import Flask, jsonify, render_template, request
from engine import WisdomWordsEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, template_folder="templates", static_folder="static")
engine = WisdomWordsEngine(BASE_DIR)

FEATURED_DEFAULT = {
    "quote": "The best way to predict the future is to invent it.",
    "author": "Alan Kay",
}


@app.route("/")
def index():
    return render_template("index.html", stats=engine.get_stats())


@app.route("/api/predict", methods=["GET", "POST"])
def api_predict():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")
        k = data.get("k", 5)
    else:
        text = request.args.get("text", "")
        k = request.args.get("k", 5)

    try:
        k = max(1, min(int(k), 10))
    except (TypeError, ValueError):
        k = 5

    result = engine.predict_top_k(text, k=k)
    return jsonify(result)


@app.route("/api/generate", methods=["POST"])
def api_generate():
    data = request.get_json(silent=True) or {}
    seed = data.get("seed", "")
    n_words = data.get("n_words", 16)
    temperature = data.get("temperature", 0.0)
    top_k = data.get("top_k", 25)
    repetition_penalty = data.get("repetition_penalty", 1.18)

    try:
        n_words = int(n_words)
    except (TypeError, ValueError):
        n_words = 16
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        temperature = 0.0

    result = engine.generate_quote(
        seed_text=seed,
        n_words=n_words,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        top_k=top_k,
    )
    return jsonify(result)


@app.route("/api/quotes", methods=["GET"])
def api_quotes():
    query = request.args.get("q", "")
    author = request.args.get("author", "")
    page = request.args.get("page", 1)
    limit = request.args.get("limit", 12)
    try:
        page = int(page)
    except (TypeError, ValueError):
        page = 1
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 12

    return jsonify(engine.search_quotes(query=query, author=author, page=page, limit=limit))


@app.route("/api/stats", methods=["GET"])
def api_stats():
    return jsonify(engine.get_stats())


@app.route("/api/featured-quote", methods=["GET"])
def api_featured_quote():
    if request.args.get("default") == "1":
        return jsonify(FEATURED_DEFAULT)
    short_quotes = [q for q in engine.quotes if 35 <= len(q["quote"]) <= 115]
    if short_quotes:
        return jsonify(random.choice(short_quotes))
    return jsonify(FEATURED_DEFAULT)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(
        f"WisdomWords loaded {engine.model_file} in {engine.load_time_ms} ms "
        f"(vocab={engine.vocab_size}, max_len={engine.max_len}, quotes={len(engine.quotes)})"
    )
    app.run(host="127.0.0.1", port=port, debug=False)
