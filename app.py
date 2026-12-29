import os
import pandas as pd
import pdfplumber
from flask import Flask, render_template, request, jsonify, send_file,url_for,redirect
from werkzeug.utils import secure_filename
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from transformers import pipeline
from fpdf import FPDF
import sqlite3
import re

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Global variables
current_df = None
current_text = None
generated_charts = []

# AI pipelines
summarizer = pipeline("summarization", model="t5-small", tokenizer="t5-small", framework="pt")
sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", framework="pt")

# ==========================
# Utility Functions
# ==========================
def detect_file_type(filename):
    ext = filename.split(".")[-1].lower()
    if ext in ["csv", "xlsx"]:
        return "table"
    elif ext in ["txt", "pdf"]:
        return "text"
    return None

def load_file(filepath, ftype):
    global current_df, current_text
    if ftype == "table":
        if filepath.endswith(".csv"):
            try:
                current_df = pd.read_csv(filepath, encoding="utf-8")
            except:
                current_df = pd.read_csv(filepath, encoding="latin1")
        else:
            current_df = pd.read_excel(filepath, engine="openpyxl")
        current_text = None
    elif ftype == "text":
        if filepath.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                current_text = f.read()
        else:
            text = ""
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            current_text = text
        current_df = None

def generate_wordcloud(text, out_path="static/wordcloud.png"):
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    plt.figure(figsize=(8,4))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.savefig(out_path)
    plt.close()
    return out_path

def create_pdf_report(summary, charts, table_preview=None):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=14)
    pdf.cell(200, 10, "AI Business Report", ln=True, align="C")
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, summary)
    if table_preview:
        pdf.add_page()
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(0, 10, "Table Preview:\n" + table_preview)
    for chart_path in charts:
        pdf.add_page()
        pdf.image(chart_path, x=10, y=20, w=180)
    out_path = "static/report.pdf"
    pdf.output(out_path)
    return out_path

# ==========================
# Routes
# ==========================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    global current_df, current_text, generated_charts
    table_preview, text_preview, summary, wordcloud_path, sentiment_result = None, None, None, None, None
    columns = []
    generated_charts = []

    if request.method == "POST":
        file = request.files["file"]
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            ftype = detect_file_type(filename)
            load_file(filepath, ftype)

            if current_df is not None:
                table_preview = current_df.head(10).to_html(classes="table table-bordered")
                columns = list(current_df.columns)
            elif current_text is not None:
                text_preview = current_text[:500]
                wordcloud_path = generate_wordcloud(current_text)
                summary = summarizer(current_text[:3000], max_length=120, min_length=30, do_sample=False)[0]["summary_text"]
                sentiment_result = sentiment_analyzer(current_text[:1000])
    return render_template(
        "predict.html",
        table_preview=table_preview,
        text_preview=text_preview,
        summary=summary,
        wordcloud=wordcloud_path,
        sentiment=sentiment_result,
        columns=columns
    )

@app.route("/query", methods=["POST"])
def query():
    global current_df, current_text
    data = request.get_json()
    q = data.get("query", "").lower()
    resp = {"text": "Sorry, I couldn't process your query."}

    if current_df is not None:
        if "top" in q:
            col = current_df.select_dtypes(include=["int64","float64"]).columns[0]
            top5 = current_df.nlargest(5, col)
            fig = px.bar(top5, x=top5.index, y=col, title=f"Top 5 by {col}")
            resp["text"] = f"Top 5 records by {col}"
            resp["chart"] = fig.to_html(full_html=False)
        else:
            resp["text"] = "Try asking about 'Top 5' or 'Summary'."
    elif current_text is not None:
        if "summary" in q:
            resp["text"] = summarizer(current_text[:2000], max_length=100, min_length=30, do_sample=False)[0]['summary_text']
        elif "sentiment" in q:
            s = sentiment_analyzer(current_text[:1000])
            resp["text"] = ", ".join([f"{item['label']}({item['score']*100:.1f}%)" for item in s])
        else:
            resp["text"] = "Ask about summary or sentiment."
    return jsonify(resp)

@app.route("/generate_multiple_charts", methods=["POST"])
def generate_multiple_charts():
    global current_df, generated_charts
    if current_df is None:
        return jsonify({"error": "No data loaded."})
    
    data = request.get_json()
    xCols = data.get("xCols", [])
    yCols = data.get("yCols", [])
    chartType = data.get("chartType")
    charts_html = []

    if not yCols:
        yCols = list(current_df.select_dtypes(include=["int64", "float64"]).columns)

    for x in xCols:
        for y in yCols:
            try:
                if chartType == "line": fig = px.line(current_df, x=x, y=y, title=f"Line: {y} vs {x}")
                elif chartType == "bar": fig = px.bar(current_df, x=x, y=y, title=f"Bar: {y} vs {x}")
                elif chartType == "scatter": fig = px.scatter(current_df, x=x, y=y, title=f"Scatter: {y} vs {x}")
                elif chartType == "histogram": fig = px.histogram(current_df, x=x, title=f"Histogram: {x}")
                elif chartType == "pie": fig = px.pie(current_df, names=x, title=f"Pie: {x}")
                elif chartType == "heatmap": fig = px.imshow(current_df.corr(), text_auto=True, title="Correlation Heatmap")
                else: continue
                html = fig.to_html(full_html=False)
                charts_html.append(html)
                generated_charts.append(html)
            except Exception as e:
                charts_html.append(f"<p>Error generating chart {x}-{y}: {e}</p>")
    return jsonify({"charts": charts_html})

@app.route("/full_report")
def full_report():
    global current_df, current_text, generated_charts
    if current_df is None and current_text is None:
        return "<h3>No document uploaded yet. Please go back and upload a file.</h3><a href='/'>Back to Dashboard</a>"

    table_preview = current_df.head(10).to_html(classes="table table-bordered") if current_df is not None else None
    summary = (
        "Tabular data summary included." 
        if current_df is not None and not current_df.empty 
        else summarizer(current_text[:3000], max_length=150, min_length=30, do_sample=False)[0]['summary_text']
    )
    return render_template("full_report.html", table_preview=table_preview, summary=summary, charts=generated_charts)

@app.route("/download")
def download():
    global generated_charts, current_df, current_text
    summary = "Tabular data summary included." if current_df else summarizer(current_text[:3000], max_length=150, min_length=30, do_sample=False)[0]['summary_text']
    table_preview = current_df.head(10).to_html() if current_df else None
    pdf_path = create_pdf_report(summary, [], table_preview)
    return send_file(pdf_path, as_attachment=True)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/home", methods=["GET"])
def home():
    return render_template("home.html")


@app.route("/graphs", methods=["GET"])
def graphs():
    return render_template("graphs.html")

@app.route("/prediction", methods=["GET"])
def prediction():
    return render_template("predict.html")

@app.route("/login", methods=["GET"])
def login():
    return render_template("signin.html")
    
@app.route("/logon", methods=["GET"])
def logon():
    return render_template("signup.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return redirect(url_for('login'))

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")
        elif data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")


if __name__ == "__main__":
    app.run(debug=True)
