import random, time
import os

from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory, jsonify, abort
from werkzeug.utils import secure_filename
from pypdf import PdfReader
from flask_sqlalchemy import SQLAlchemy
try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # heavy optional dep; loaded lazily in get_model()
    SentenceTransformer = None
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)
# Secret key: set AGENTRXIV_SECRET_KEY in production; the default below is
# a development-only placeholder and must never be used in production.
app.config['SECRET_KEY'] = os.environ.get("AGENTRXIV_SECRET_KEY", "dev-only-change-me")
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///papers.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)


def _safe_flash(message, category='message'):
    """flash() that no-ops outside an application/request context."""
    try:
        flash(message, category=category)
    except RuntimeError:
        pass


class Paper(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(120), nullable=False)
    text = db.Column(db.Text, nullable=True)

def update_papers_from_uploads():
    for _tries in range(5):
        try:
            uploads_dir = app.config['UPLOAD_FOLDER']
            file_list = os.listdir(uploads_dir)
            print("Files in uploads folder:", file_list)
            for filename in file_list:
                if filename.lower().endswith('.pdf'):
                    # Check if file is already in the DB
                    if not Paper.query.filter_by(filename=filename).first():
                        print("Processing file:", filename)
                        file_path = os.path.join(uploads_dir, filename)
                        extracted_text = ""
                        try:
                            reader = PdfReader(file_path)
                            for page in reader.pages:
                                text = page.extract_text()
                                if text:
                                    extracted_text += text
                        except Exception as e:
                            _safe_flash(f'Error processing {filename}: {e}')
                            continue
                        if not extracted_text.strip():
                            print(f"Warning: No text extracted from {filename}")
                        else:
                            print(f"Extracted {len(extracted_text)} characters from {filename}")
                        new_paper = Paper(filename=filename, text=extracted_text)
                        db.session.add(new_paper)
            db.session.commit()
            return
        except Exception as e:
            print("WEB SERVER LOAD EXCEPTION", e, str(e))
            time.sleep(random.randint(5, 15))
    return
    #raise Exception("FAILED TO UPDATE")

# Lazily-loaded sentence transformer model.  Importing this module must not
# download or load a model; the model is created on first use via get_model().
_model = None
model = None  # backwards-compatible alias, populated by get_model()

def get_model():
    """Return the shared SentenceTransformer, loading it on first use."""
    global _model, model, SentenceTransformer
    if _model is None:
        if SentenceTransformer is None:
            from sentence_transformers import SentenceTransformer as _SentenceTransformer
            SentenceTransformer = _SentenceTransformer
        _model = SentenceTransformer('all-MiniLM-L6-v2')
        model = _model
    return _model

@app.route('/update', methods=['GET'])
def update_on_demand():
    update_papers_from_uploads()
    return jsonify({"message": "Uploads folder processed successfully."})

@app.route('/')
def index():
    update_papers_from_uploads()
    papers = Paper.query.all()
    return render_template('index.html', papers=papers)

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        if 'pdf' not in request.files:
            _safe_flash('No file part')
            return redirect(request.url)
        file = request.files['pdf']
        if file.filename == '':
            _safe_flash('No selected file')
            return redirect(request.url)
        if file:
            # Validate the extension at upload time (not only in the
            # ingest loop in update_papers_from_uploads).
            if not file.filename.lower().endswith('.pdf'):
                _safe_flash('Only PDF files are allowed.')
                return redirect(request.url)
            filename = secure_filename(file.filename)
            if not filename.lower().endswith('.pdf'):
                _safe_flash('Only PDF files are allowed.')
                return redirect(request.url)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            extracted_text = ""
            try:
                reader = PdfReader(file_path)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        extracted_text += text
            except Exception as e:
                _safe_flash(f'Error processing PDF: {e}')
            new_paper = Paper(filename=filename, text=extracted_text)
            db.session.add(new_paper)
            db.session.commit()
            _safe_flash('File uploaded and processed successfully!')
            return redirect(url_for('index'))
    return render_template('upload.html')

@app.route('/search')
def search():
    query = request.args.get('q', '')
    if query:
        papers = Paper.query.all()
        query_embedding = get_model().encode([query])
        paper_texts = [paper.text for paper in papers if paper.text]
        if not paper_texts:
            return render_template('search.html', papers=[], query=query)
        paper_embeddings = get_model().encode(paper_texts)
        similarities = cosine_similarity(query_embedding, paper_embeddings)[0]
        papers_with_scores = list(zip([p for p in papers if p.text], similarities))
        papers_sorted = sorted(papers_with_scores, key=lambda x: x[1], reverse=True)
        return render_template('search.html', papers=papers_sorted, query=query)
    return render_template('search.html', papers=[], query=query)

@app.route('/api/search')
def api_search():
    query = request.args.get('q', '')
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    papers = Paper.query.all()
    if not papers:
        return jsonify({'query': query, 'results': []})
    query_embedding = get_model().encode([query])
    paper_texts = [paper.text for paper in papers if paper.text]
    if not paper_texts:
        return jsonify({'query': query, 'results': []})
    paper_embeddings = get_model().encode(paper_texts)
    similarities = cosine_similarity(query_embedding, paper_embeddings)[0]
    papers_with_scores = list(zip([p for p in papers if p.text], similarities))
    papers_sorted = sorted(papers_with_scores, key=lambda x: x[1], reverse=True)
    results = []
    for paper, score in papers_sorted:
        pdf_url = url_for('uploaded_file', filename=paper.filename, _external=True)
        results.append({
            'id': paper.id,
            'filename': paper.filename,
            'similarity': float(score),
            'pdf_url': pdf_url
        })
    return jsonify({'query': query, 'results': results})

@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, mimetype='application/pdf')

@app.route('/view/<int:paper_id>')
def view_pdf(paper_id):
    paper = db.session.get(Paper, paper_id)
    if paper is None:
        abort(404)
    pdf_url = url_for('uploaded_file', filename=paper.filename, _external=True)
    return render_template('view.html', paper=paper, pdf_url=pdf_url)


def run_app(port=5000):
    # Never delete the database on ordinary startup.  Reset it only when
    # explicitly requested: AGENTRXIV_RESET_DB=1 python3 app.py
    if os.environ.get("AGENTRXIV_RESET_DB") == "1":
        db_path = "papers.db"
        if os.path.exists("instance/" + db_path):
            os.remove("instance/" + db_path)
    with app.app_context():
        db.create_all()
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    app.run(debug=False, port=port)

if __name__ == '__main__':
    run_app()
