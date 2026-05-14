from dotenv import load_dotenv
load_dotenv()  # DOIT être en premier — avant tout os.getenv() et import des modules qui lisent .env

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_session import Session
import os, json, uuid, smtplib, ssl, bcrypt, re
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from functools import wraps
from matcher import get_engine, infer_domain
from preprocessing import (
    extract_text_from_pdf, get_clean_pipeline, TECHNICAL_SKILLS_LIST,
    detect_domain, detect_level_from_text, calculate_experience
)

# ─── Diagnostic au démarrage ─────────────────────────────────────────────────
print(f"Groq API Key chargée : {'OUI' if os.getenv('GROQ_API_KEY') else 'NON — vérifiez votre .env'}")
print(f"SMTP Email           : {os.getenv('SMTP_EMAIL', 'non configuré')}")

app = Flask(__name__)
app.config['SECRET_KEY']   = os.getenv("FLASK_SECRET_KEY", "recrut_ia_secret_2026")
app.config['SESSION_TYPE'] = 'filesystem'
Session(app)

# ─── Dossier pour stocker les CVs uploadés ───────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR   = os.path.join(BASE_DIR, 'uploads')
USERS_PATH      = os.path.join(BASE_DIR, 'data', 'users.json')
MESSAGES_PATH   = os.path.join(BASE_DIR, 'data', 'messages.json')
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'data'), exist_ok=True)

# ─── Comptes de démonstration (recruteur + candidat) ────────────────────────
# Mots de passe volontairement en clair pour la démo — NE PAS faire en prod
DEMO_USERS = {
    "recruteur@recruita.tn": {
        "password_plain": "recruta2026",
        "role": "recruteur",
        "name": "Responsable RH"
    },
    "candidat@recruita.tn": {
        "password_plain": "candidat2026",
        "role": "candidat",
        "name": "Candidat Démo"
    }
}


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers — Gestion de users.json
# ═══════════════════════════════════════════════════════════════════════════════

def load_users():
    """Charge la liste des utilisateurs depuis users.json."""
    if not os.path.exists(USERS_PATH):
        return []
    with open(USERS_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_users(users):
    """Sauvegarde la liste des utilisateurs dans users.json."""
    with open(USERS_PATH, 'w', encoding='utf-8') as f:
        json.dump(users, f, ensure_ascii=False, indent=2)

def find_user_by_email(email):
    """Recherche un utilisateur dans users.json par email."""
    return next((u for u in load_users() if u['email'] == email), None)

def update_user(updated_user):
    """Met à jour un utilisateur existant dans users.json."""
    users = load_users()
    for i, u in enumerate(users):
        if u['email'] == updated_user['email']:
            users[i] = updated_user
            break
    save_users(users)

def load_messages():
    """Charge la liste des messages depuis messages.json."""
    if not os.path.exists(MESSAGES_PATH):
        return []
    with open(MESSAGES_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_messages(messages):
    """Sauvegarde la liste des messages dans messages.json."""
    with open(MESSAGES_PATH, 'w', encoding='utf-8') as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# Décorateurs
# ═══════════════════════════════════════════════════════════════════════════════

def login_required(f):
    """Redirige vers /login si l'utilisateur n'est pas connecté."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def role_required(role):
    """Restreint l'accès à un rôle spécifique."""
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if session.get('role') != role:
                return jsonify({"error": "Accès non autorisé"}), 403
            return f(*args, **kwargs)
        return decorated
    return decorator


# ═══════════════════════════════════════════════════════════════════════════════
# Envoi d'email SMTP
# ═══════════════════════════════════════════════════════════════════════════════

def send_notification(to_email, candidate_name, job_title, recruiter_message):
    """Envoie un email HTML professionnel au candidat via Gmail SMTP."""
    sender_email = os.getenv("SMTP_EMAIL")
    password     = os.getenv("SMTP_PASSWORD")

    if not sender_email or not password:
        print("[SMTP] Erreur : SMTP_EMAIL ou SMTP_PASSWORD non configuré dans .env")
        return False

    message            = MIMEMultipart("alternative")
    message["Subject"] = f"CareerBridge — Vous avez été sélectionné pour : {job_title}"
    message["From"]    = sender_email
    message["To"]      = to_email

    html = f"""
    <html>
      <body style="font-family: Arial, sans-serif; background: #f8f7ff; padding: 20px;">
        <div style="max-width: 600px; margin: auto; background: white; border-radius: 12px; padding: 30px; box-shadow: 0 4px 12px rgba(0,0,0,0.08);">
          <h1 style="color: #6C3FC5;">CareerBridge</h1>
          <h2>Bonjour {candidate_name},</h2>
          <p>Un recruteur a consulté votre profil sur <strong>CareerBridge</strong> et souhaite vous contacter
          pour le poste : <strong>{job_title}</strong></p>
          <div style="background: #f4f4f4; padding: 15px; border-radius: 8px; border-left: 4px solid #6C3FC5; margin: 20px 0;">
              {recruiter_message}
          </div>
          <p>Bonne chance !<br><strong>L'équipe CareerBridge</strong></p>
        </div>
      </body>
    </html>
    """
    message.attach(MIMEText(html, "html"))

    try:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
            server.login(sender_email, password)
            server.sendmail(sender_email, to_email, message.as_string())
        print(f"[SMTP] Email envoyé à {to_email}")
        return True
    except Exception as e:
        print(f"[SMTP] Erreur d'envoi : {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# Routes d'authentification
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Affiche et traite le formulaire de connexion."""
    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        # ── 1. Vérification comptes de démo ───────────────────────────────
        if email in DEMO_USERS and DEMO_USERS[email]['password_plain'] == password:
            u = DEMO_USERS[email]
            session['user'] = email
            session['role'] = u['role']
            session['name'] = u['name']
            return redirect(url_for('index'))

        # ── 2. Vérification dans users.json (bcrypt) ──────────────────────
        user = find_user_by_email(email)
        if user:
            stored_hash = user.get('password', '').encode('utf-8')
            if bcrypt.checkpw(password.encode('utf-8'), stored_hash):
                session['user'] = email
                session['role'] = user['role']
                session['name'] = user['nom']
                return redirect(url_for('index'))

        return render_template('login.html', error="Email ou mot de passe incorrect")

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    """Crée un nouveau compte candidat et le sauvegarde dans users.json."""
    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        name     = request.form.get('name', '').strip()
        role     = request.form.get('role', 'candidat')

        # ── Vérification unicité email ────────────────────────────────────
        if email in DEMO_USERS or find_user_by_email(email):
            return render_template('login.html', error="Cet email est déjà utilisé.", mode='register')

        # ── Hachage du mot de passe avec bcrypt ───────────────────────────
        hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

        # ── Création du profil candidat ───────────────────────────────────
        new_user = {
            "id":          str(uuid.uuid4()),
            "nom":         name,
            "email":       email,
            "password":    hashed,
            "role":        role,
            "cv_path":     "",
            "cv_text":     "",
            "competences": [],
            "domaine":     "",
            "experience":  "",
            "diplome":     "",
            "universite":  ""
        }

        users = load_users()
        users.append(new_user)
        save_users(users)

        # ── Connexion automatique après inscription ────────────────────────
        session['user'] = email
        session['role'] = role
        session['name'] = name
        return redirect(url_for('index'))

    return render_template('login.html', mode='register')


@app.route('/logout')
@app.route('/logout/')
def logout():
    """Déconnecte l'utilisateur et redirige vers /login."""
    session.clear()
    return redirect(url_for('login'))


# ═══════════════════════════════════════════════════════════════════════════════
# Routes principales
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/')
@login_required
def index():
    """Page d'accueil — affiche le tableau de bord selon le rôle."""
    has_cv = False
    if session.get('role') == 'candidat':
        user = find_user_by_email(session['user'])
        has_cv = bool(user and user.get('cv_text'))
    return render_template('index.html',
                           user=session.get('name'),
                           role=session.get('role'),
                           has_cv=has_cv)


# ═══════════════════════════════════════════════════════════════════════════════
# Route — Upload CV candidat
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/upload_cv', methods=['POST'])
@login_required
def upload_cv():
    """
    Permet au candidat d'uploader son CV PDF.
    - Extrait le texte avec PyMuPDF
    - Déduit les compétences, le domaine et l'expérience
    - Met à jour users.json
    - Ajoute le vecteur à l'index FAISS en temps réel
    """
    if session.get('role') != 'candidat':
        return jsonify({"error": "Réservé aux candidats"}), 403

    if 'cv_file' not in request.files:
        return jsonify({"error": "Aucun fichier envoyé"}), 400

    file = request.files['cv_file']
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({"error": "Format non supporté, PDF uniquement"}), 400

    # ── Sauvegarde du PDF ─────────────────────────────────────────────────
    filename = f"{session['user'].replace('@','_')}_{file.filename}"
    path     = os.path.join(UPLOAD_DIR, filename)
    file.save(path)

    # ── Extraction du texte brut ──────────────────────────────────────────
    cv_text = extract_text_from_pdf(path)
    if not cv_text.strip():
        return jsonify({"error": "Impossible d'extraire le texte du PDF"}), 400

    # ── Pipeline de preprocessing ─────────────────────────────────────────
    processed  = get_clean_pipeline(cv_text)
    words      = set(processed.split())

    # ── Extraction automatique des compétences depuis TECHNICAL_SKILLS_LIST
    competences = [w for w in TECHNICAL_SKILLS_LIST if w in words]

    # ── Inférence automatique du domaine et du niveau ────────────────────
    domaine = detect_domain(competences)
    niveau  = detect_level_from_text(cv_text)

    # ── Extraction avancée de l'expérience technique liée au domaine ──────
    years      = calculate_experience(cv_text, domain=domaine)
    experience = f"{years} ans d'expérience technique" if years > 0 else "Débutant / Première expérience technique"

    # ── Mise à jour du profil dans users.json ────────────────────────────
    user = find_user_by_email(session['user'])
    if not user:
        return jsonify({"error": "Utilisateur introuvable"}), 404

    user['cv_path']     = path
    user['cv_text']     = cv_text
    user['competences'] = competences
    user['domaine']     = domaine
    user['experience']  = experience
    user['niveau']      = niveau
    update_user(user)

    # ── Ajout dynamique à l'index FAISS ──────────────────────────────────
    engine = get_engine()
    # On force la mise à jour de l'objet dans la liste locale de l'engine
    # pour que match_job_to_cvs utilise les nouvelles données (domaine, niveau)
    for i, existing_cv in enumerate(engine.cvs):
        if existing_cv.get('email') == session['user']:
            engine.cvs[i] = user
            break
    else:
        engine.add_cv_to_index(user)

    return jsonify({
        "success":     True,
        "competences": competences,
        "domaine":     domaine,
        "niveau":      niveau,
        "experience":  experience,
        "message":     "CV analysé et ajouté à l'index de recherche avec succès !"
    })


# ═══════════════════════════════════════════════════════════════════════════════
# Route — Matching candidat → offres
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/api/candidate', methods=['POST'])
@login_required
def candidate_space():
    """
    Espace Candidat : accepte un CV PDF uploadé à la volée ou utilise le CV
    déjà enregistré dans le profil, et retourne les offres correspondantes.
    """
    cv_text = ""
    cv_domain = None

    if 'cv_file' in request.files and request.files['cv_file'].filename:
        # ── Mode : upload direct ──────────────────────────────────────────
        file = request.files['cv_file']
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({"error": "PDF uniquement"}), 400
        path    = os.path.join(UPLOAD_DIR, file.filename)
        file.save(path)
        cv_text = extract_text_from_pdf(path)
        # Détection rapide pour l'upload direct
        cv_domain = detect_domain([w for w in TECHNICAL_SKILLS_LIST if w in get_clean_pipeline(cv_text).split()])
    else:
        # ── Mode : utiliser le CV déjà enregistré ─────────────────────────
        user = find_user_by_email(session['user'])
        if user and user.get('cv_text'):
            cv_text = user['cv_text']
            cv_domain = user.get('domaine')

    if not cv_text.strip():
        return jsonify({"error": "Aucun CV disponible. Uploadez votre CV d'abord."}), 400

    engine  = get_engine()
    results = engine.match_cv_to_jobs(cv_text, cv_domain_override=cv_domain)
    return jsonify({"results": results})


# ═══════════════════════════════════════════════════════════════════════════════
# Route — Matching recruteur → CVs
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/api/recruiter', methods=['POST'])
@login_required
def recruiter_space():
    """
    Espace Recruteur : recherche les CVs (démo + vrais candidats) les plus
    adaptés à une description d'offre d'emploi.
    """
    job_desc = request.form.get('job_description', '').strip()
    if not job_desc:
        return jsonify({"error": "Description de l'offre vide"}), 400

    engine  = get_engine()
    results = engine.match_job_to_cvs(job_desc)
    return jsonify({"results": results})


# ═══════════════════════════════════════════════════════════════════════════════
# Route — Notification email
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/api/notify', methods=['POST'])
@login_required
def notify_candidate():
    """
    Sauvegarde un message interne pour le candidat.
    """
    data    = request.json or {}
    email   = data.get('email', '').strip()
    name    = data.get('name', '')
    job     = data.get('job', '')
    message = data.get('message', '')

    if not all([email, name, job, message]):
        return jsonify({"error": "Données manquantes"}), 400

    from datetime import datetime
    new_message = {
        "id":             str(uuid.uuid4()),
        "from":           session['user'],
        "from_name":      session.get('name', 'Recruteur'),
        "to":             email,
        "candidate_name": name,
        "job_title":      job,
        "message":        message,
        "date":           datetime.now().strftime("%Y-%m-%d %H:%M"),
        "lu":             False
    }

    messages = load_messages()
    messages.append(new_message)
    save_messages(messages)

    print(f"Message interne envoyé à : {email}")
    return jsonify({"status": "success", "message": "Candidat notifié avec succès"})


@app.route('/api/messages', methods=['GET'])
@login_required
def get_messages():
    """Retourne uniquement les messages du candidat connecté."""
    all_messages = load_messages()
    user_email = session['user']
    user_messages = [m for m in all_messages if m['to'] == user_email]
    # Trier par date décroissante
    user_messages.sort(key=lambda x: x['date'], reverse=True)
    return jsonify({"messages": user_messages})


@app.route('/api/messages/read/<msg_id>', methods=['POST'])
@login_required
def mark_as_read(msg_id):
    """Marque un message comme lu."""
    messages = load_messages()
    updated = False
    for m in messages:
        if m['id'] == msg_id and m['to'] == session['user']:
            m['lu'] = True
            updated = True
            break
    if updated:
        save_messages(messages)
        return jsonify({"status": "success"})
    return jsonify({"error": "Message non trouvé"}), 404


# ═══════════════════════════════════════════════════════════════════════════════
# Lancement
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Démarrage de CareerBridge — Chargement du modèle BERT et index FAISS...")
    get_engine()
    print("Système prêt. Accédez à http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
