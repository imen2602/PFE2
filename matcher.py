import numpy as np
import json
import os
import pandas as pd
import faiss
import re
from sentence_transformers import SentenceTransformer
from preprocessing import (
    get_clean_pipeline, build_weighted_text, TECHNICAL_SKILLS_LIST,
    detect_level_from_text, detect_domain
)
from llm_service import generate_explanation

# ─────────────────────────────────────────────────────────────
# Chargement du modèle BERT multilingue (transforme texte → vecteur)
# ─────────────────────────────────────────────────────────────
MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'
model = SentenceTransformer(MODEL_NAME)

# Chemins des données (relatifs au fichier matcher.py)
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
CV_PATH   = os.path.join(BASE_DIR, 'data', 'cvs_tunisiens.json')
USER_PATH = os.path.join(BASE_DIR, 'data', 'users.json')
JOB_PATH  = os.path.join(BASE_DIR, 'data', 'job_descriptions.csv')

# ─────────────────────────────────────────────────────────────
# Mots-clés par domaine — garantit un filtrage sémantique cohérent
# ─────────────────────────────────────────────────────────────
DOMAIN_KEYWORDS = {
    'Embarque':    {'c++', 'cpp', 'stm32', 'freertos', 'rtos', 'do178', 'trace32', 'vhdl', 'fpga', 'can', 'firmware', 'arm', 'aerospatial', 'avionique'},
    'Informatique':{'java', 'spring', 'mysql', 'python', 'flask', 'sql', 'devops', 'docker', 'kubernetes'},
    'FullStack':   {'react', 'node', 'mongodb', 'docker', 'git', 'javascript', 'nodejs'},
    'DataScience': {'machinelearning', 'python', 'scikit', 'datascience', 'deeplearning', 'ai', 'tensorflow', 'ml'},
    'Securite':    {'cybersecurite', 'pentest', 'reseaux', 'parefeu', 'vulnerabilites', 'siem', 'soc', 'kalilinux', 'forensics', 'cryptographie', 'ethicalhacking', 'ids', 'ips', 'securite'},
    'Finance':     {'finance', 'excel', 'audit', 'comptabilite', 'sage', 'fiscalite', 'sap', 'bilan'},
    'Marketing':   {'marketingdigital', 'seo', 'communication', 'reseauxsociaux', 'marketing'},
    'Telecom':     {'telecom', 'reseaux', 'cisco', '5g', 'fibre', 'optique'}
}

# ─────────────────────────────────────────────────────────────
# Domaines strictement incompatibles entre eux
# Ex: un profil Embarqué ne doit JAMAIS voir des offres Finance/Marketing
# ─────────────────────────────────────────────────────────────
INCOMPATIBLE_DOMAINS = {
    "FullStack":    ["Finance", "Marketing", "Telecom", "Embarque"],
    "Informatique": ["Finance", "Marketing", "Embarque"],
    "DataScience":  ["Finance", "Marketing", "Telecom", "Embarque"],
    "Embarque":     ["Finance", "Marketing", "Telecom", "FullStack", "DataScience"],
    "Finance":      ["Embarque", "FullStack", "DataScience", "Securite", "Informatique"],
    "Securite":     ["Finance", "Marketing", "Embarque"],
    "Marketing":    ["Embarque", "Securite", "DataScience", "Informatique"],
    "Telecom":      ["Finance", "Marketing", "Embarque"]
}

# ─────────────────────────────────────────────────────────────
# Inférence automatique du domaine à partir d'un texte de CV
# (utilisé pour les CVs bruts dont le domaine n'est pas encore calculé)
# ─────────────────────────────────────────────────────────────
def infer_domain(processed_text):
    """Déduit le domaine métier d'un candidat à partir de ses mots-clés techniques."""
    domain = detect_domain(processed_text)
    if domain:
        return domain
    words = set(processed_text.split())
    scores = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        scores[domain] = len(words.intersection(keywords))
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else 'Informatique'


class MatchingEngine:
    """Moteur de matching BERT + FAISS fusionnant CVs statiques et candidats inscrits."""

    def __init__(self):
        """Construit les index FAISS à partir des CVs de démo + candidats inscrits."""

        # ── Chargement des CVs de démonstration (tunisian_cvs.json) ──────────
        demo_cvs = []
        if os.path.exists(CV_PATH):
            with open(CV_PATH, 'r', encoding='utf-8') as f:
                demo_cvs = json.load(f)

        # ── Chargement des vrais candidats inscrits (users.json) ─────────────
        real_users = []
        if os.path.exists(USER_PATH):
            with open(USER_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # Seuls les candidats ayant uploadé un CV sont inclus dans l'index
            real_users = [u for u in data if u.get('role') == 'candidat' and u.get('cv_text')]

        # ── Fusion des deux sources ───────────────────────────────────────────
        # self.cvs : liste unifiée utilisée pour tous les calculs de matching
        self.cvs = demo_cvs + real_users

        # ── Construction de l'index FAISS pour les CVs ───────────────────────
        self.weighted_cv_texts = [
            get_clean_pipeline(build_weighted_text(cv)) for cv in self.cvs
        ]
        emb = model.encode(self.weighted_cv_texts, show_progress_bar=False)
        faiss.normalize_L2(emb)
        self.cv_index = faiss.IndexFlatIP(emb.shape[1])
        self.cv_index.add(emb.astype('float32'))
        self.dim = emb.shape[1]  # Dimension vectorielle pour les ajouts dynamiques

        # ── Chargement des offres d'emploi ────────────────────────────────────
        self.jobs = []
        if os.path.exists(JOB_PATH):
            df = pd.read_csv(JOB_PATH)
            self.jobs = df.fillna("").to_dict('records')

        # ── Construction de l'index FAISS pour les offres ────────────────────
        self.weighted_job_texts = []
        for job in self.jobs:
            raw = f"{job['title']} {job['description']} {job['skills']}"
            self.weighted_job_texts.append(get_clean_pipeline(raw))

        emb_j = model.encode(self.weighted_job_texts, show_progress_bar=False)
        faiss.normalize_L2(emb_j)
        self.job_index = faiss.IndexFlatIP(emb_j.shape[1])
        self.job_index.add(emb_j.astype('float32'))

    # ─────────────────────────────────────────────────────────────────────────
    def add_cv_to_index(self, cv_data):
        """
        Ajoute dynamiquement un nouveau candidat à l'index FAISS sans redémarrage.
        Appelé après l'upload d'un CV par un candidat inscrit.
        """
        # Calcul du vecteur du nouveau CV
        text  = get_clean_pipeline(build_weighted_text(cv_data))
        emb   = model.encode([text], show_progress_bar=False)
        faiss.normalize_L2(emb)
        self.cv_index.add(emb.astype('float32'))

        # Ajout à la liste locale des CVs pour les recherches futures
        self.cvs.append(cv_data)
        self.weighted_cv_texts.append(text)
        print(f"[FAISS] Nouveau CV ajouté : {cv_data.get('nom', '?')} | Total : {len(self.cvs)}")

    # ─────────────────────────────────────────────────────────────────────────
    def match_job_to_cvs(self, job_description):
        """Recherche les meilleurs CVs pour une offre d'emploi."""
        if not self.cvs:
            return []

        processed = get_clean_pipeline(job_description)
        q_emb = model.encode([processed], show_progress_bar=False)
        faiss.normalize_L2(q_emb)
        D, I = self.cv_index.search(q_emb.astype('float32'), len(self.cvs))

        job_lower = job_description.lower()
        job_desc_lower = job_description.lower()
        if any(w in job_desc_lower for w in ['embarqué','embarque','firmware','stm32','do-178','do178','fpga','vhdl','rtos','avionique','microcontrôleur','trace32']):
            job_domain = 'Embarque'
        elif any(w in job_desc_lower for w in ['react','angular','vue','frontend','fullstack','full stack','node.js','nodejs','javascript','html','css','php']):
            job_domain = 'FullStack'
        elif any(w in job_desc_lower for w in ['machine learning','data science','tensorflow','scikit','pandas','deep learning','datascience','numpy']):
            job_domain = 'DataScience'
        elif any(w in job_desc_lower for w in ['sécurité','securite','pentest','cyber','siem','pare-feu','kali','forensics']):
            job_domain = 'Securite'
        elif any(w in job_desc_lower for w in ['finance','comptable','audit','bilan','sap','fiscal','trésorerie']):
            job_domain = 'Finance'
        elif any(w in job_desc_lower for w in ['marketing','seo','digital','réseaux sociaux','google ads','crm','salesforce','b2b','negociation','vente','commercial']):
            job_domain = 'Marketing'
        elif any(w in job_desc_lower for w in ['télécom','telecom','cisco','5g','réseau','fibre']):
            job_domain = 'Telecom'
        elif any(w in job_desc_lower for w in ['python','java','spring','docker','kubernetes','devops','php','backend','sql','mysql','flask','django','api','microservices']):
            job_domain = 'Informatique'
        else:
            job_domain = 'Informatique'

        # Domaines incompatibles avec le domaine de l'offre
        INCOMPATIBLE_RECRUTEUR = {
            "Embarque":  ["Finance", "Marketing"],
            "FullStack": ["Finance", "Marketing", "Embarque"],
            "DataScience": ["Finance", "Marketing", "Embarque"],
            "Securite":  ["Finance", "Marketing", "Embarque"],
            "Finance":   ["Embarque", "Securite"],
            "Marketing": ["Embarque", "Securite"],
            "Telecom":   ["Finance", "Marketing"],
            "Informatique": ["Finance", "Marketing", "Embarque", "DataScience"],
        }

        results = []
        for idx, sem_score in zip(I[0], D[0]):
            if idx < 0 or idx >= len(self.cvs):
                continue
            sem = max(0.0, float(sem_score))
            cv = self.cvs[idx]

            # Détecter le domaine du CV
            cv_domain = cv.get('domaine', '')
            if not cv_domain:
                cv_domain = infer_domain(get_clean_pipeline(build_weighted_text(cv)))

            # FILTRE 1 — Exclure les domaines incompatibles
            if cv_domain in INCOMPATIBLE_RECRUTEUR.get(job_domain, []):
                continue

            # FILTRE 2 — Bac+3 exclu des postes Senior/Ingénieur
            is_senior = any(w in job_lower for w in [
                'ingénieur', 'ingenieur', 'senior', 'manager', 'responsable', 'expert'
            ])
            cv_text_raw = cv.get('cv_text', cv.get('texte_cv', cv.get('diplome', '')))
            try:
                cv_level = detect_level_from_text(cv_text_raw)
            except:
                cv_level = 'bac5'
            if is_senior and cv_level == 'bac3':
                continue

            # Score hybride
            competences = cv.get('competences', [])
            matched = [s for s in competences if s.lower() in job_lower]
            skill_score = len(matched) / max(len(competences), 1)
            final = 0.80 * sem + 0.20 * skill_score
            score = min(88.0, max(0.0, round(final * 100, 1)))

            # Bonus expérience
            exp_match = re.search(r'(\d+)\s+ans', cv.get('experience', ''))
            exp_years = int(exp_match.group(1)) if exp_match else 0
            score += min(exp_years, 10) * 0.5
            score = min(95.0, score)

            if score >= 20:
                explanation = generate_explanation(
                    cv.get('nom', cv.get('full_name', 'le candidat')),
                    job_description[:50],
                    score,
                    matched if matched else competences[:2],
                    cv.get('experience', 'N/A'),
                    cv_domain,
                    job_domain
                )
                results.append({
                    "item": cv,
                    "score_global": score,
                    "matched_skills": matched if matched else competences[:2],
                    "explanation": explanation
                })

        return sorted(results, key=lambda x: x['score_global'], reverse=True)[:5]

    # ─────────────────────────────────────────────────────────────────────────
    def match_cv_to_jobs(self, raw_cv_text, cv_domain_override=None):
        """
        Recherche les offres les plus adaptées au profil d'un candidat.
        Version robuste avec filtrage strict domaine et niveau.
        """
        if not self.jobs:
            return []

        processed = get_clean_pipeline(raw_cv_text)
        q_emb = model.encode([processed], show_progress_bar=False)
        faiss.normalize_L2(q_emb)
        D, I = self.job_index.search(q_emb.astype('float32'), len(self.jobs))

        cv_tech = set(w for w in processed.split() if w in TECHNICAL_SKILLS_LIST)
        cv_domain = cv_domain_override or infer_domain(processed)

        # Calcul niveau diplôme UNE SEULE FOIS avant la boucle
        cv_level = detect_level_from_text(raw_cv_text)
        is_bac3 = (cv_level == 'bac3')

        # Calcul expérience UNE SEULE FOIS avant la boucle
        from preprocessing import calculate_experience
        exp_years_val = calculate_experience(raw_cv_text, cv_domain)
        candidate_experience = (
            f"{exp_years_val} an(s) d'expérience technique"
            if exp_years_val > 0
            else "Débutant / Première expérience technique"
        )

        # Domaines incompatibles — règle générale pour tous les profils
        INCOMPATIBLE = {
            "FullStack":    ["Finance", "Marketing", "Telecom", "Embarque", "DataScience"],
            "Informatique": ["Finance", "Marketing", "Embarque"],
            "DataScience":  ["Finance", "Marketing", "Telecom", "Embarque"],
            "Embarque":     ["Finance", "Marketing", "Telecom", "FullStack", "DataScience"],
            "Finance":      ["Embarque", "FullStack", "DataScience", "Securite", "Informatique"],
            "Securite":     ["Finance", "Marketing", "Embarque"],
            "Marketing":    ["Embarque", "Securite", "DataScience", "Informatique"],
            "Telecom":      ["Finance", "Marketing", "Embarque"]
        }

        def get_job_domain(job):
            # PRIORITÉ 1 — Lire la colonne domaine du CSV si elle existe et est valide
            domain = job.get('domaine', '').strip()
            if domain and domain.lower() != 'nan' and domain != '':
                return domain
            
            # PRIORITÉ 2 — Déduire depuis le titre seulement si domaine absent
            title = job.get('title', '').lower()
            desc = job.get('description', '').lower()
            combined = f"{title} {desc}"
            
            if any(w in combined for w in ['finance', 'comptable', 'audit', 'financier', 'bilan']):
                return 'Finance'
            if any(w in combined for w in ['embarqué', 'firmware', 'stm32', 'do178', 'fpga']):
                return 'Embarque'
            if any(w in combined for w in ['data scientist', 'machine learning', 'datascience']):
                return 'DataScience'
            if any(w in combined for w in ['react', 'node', 'fullstack', 'frontend']):
                return 'FullStack'
            if any(w in combined for w in ['sécurité', 'pentest', 'cyber', 'siem']):
                return 'Securite'
            if any(w in combined for w in ['marketing', 'seo', 'digital']):
                return 'Marketing'
            if any(w in combined for w in ['python', 'java', 'développeur', 'software']):
                return 'Informatique'
            
            return infer_domain(get_clean_pipeline(combined))

        results = []
        for idx, sem_score in zip(I[0], D[0]):
            if idx < 0 or idx >= len(self.jobs):
                continue
            sem = max(0.0, float(sem_score))
            job = self.jobs[idx]

            # Déduction du domaine de l'offre
            job_domain = get_job_domain(job)
            filtered = job_domain in INCOMPATIBLE.get(cv_domain, [])
            print(f"DEBUG: {job.get('title')} | job_domain={job_domain} | cv_domain={cv_domain} | incompatible_list={INCOMPATIBLE.get(cv_domain, [])} | filtered={filtered}")

            # FILTRE 1 — Domaines incompatibles (général pour tous les profils)
            if job_domain in INCOMPATIBLE.get(cv_domain, []):
                continue



            # FILTRE 2 — Bac+3 exclu des postes Senior/Ingénieur (général)
            job_title_lower = job.get('title', '').lower()
            is_senior = any(w in job_title_lower for w in [
                'senior', 'ingénieur', 'ingenieur', 'expert',
                'manager', 'responsable', 'directeur', 'chef'
            ])
            if is_senior and is_bac3:
                continue

            # Calcul score hybride
            job_text = self.weighted_job_texts[idx]
            job_tech = set(w for w in job_text.split() if w in TECHNICAL_SKILLS_LIST)
            common = cv_tech.intersection(job_tech)
            skill_score = len(common) / max(len(job_tech), 1) if job_tech else 0.0
            final = 0.80 * sem + 0.20 * skill_score if skill_score > 0 else 0.20 * sem
            score = min(88.0, max(0.0, round(final * 100, 1)))

            if score >= 30:
                explanation = generate_explanation(
                    "votre profil",
                    job.get('title', ''),
                    score,
                    sorted(common) if common else [],
                    candidate_experience,
                    cv_domain,
                    job_domain
                )
                results.append({
                    "item": job,
                    "score_global": score,
                    "matched_skills": sorted(common),
                    "explanation": explanation
                })

        return sorted(results, key=lambda x: x['score_global'], reverse=True)[:5]


# ─────────────────────────────────────────────────────────────
# Singleton du moteur — initialisé une seule fois au démarrage
# ─────────────────────────────────────────────────────────────
ENGINE = None

def get_engine():
    """Retourne l'instance unique du moteur de matching (crée si absente)."""
    global ENGINE
    if ENGINE is None:
        ENGINE = MatchingEngine()
    return ENGINE
