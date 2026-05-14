from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

client = None
api_key = os.environ.get("GROQ_API_KEY")

if api_key:
    client = Groq(api_key=api_key)

# Liste des modèles à tester par ordre de priorité
GROQ_MODELS = [
    "mixtral-8x7b-32768",
    "llama3-70b-8192", 
    "llama-3.1-8b-instant",
    "gemma2-9b-it"
]

ACTIVE_MODEL = None

def select_active_model():
    """Teste les modèles Groq et sélectionne le premier fonctionnel."""
    global ACTIVE_MODEL
    if not client:
        return None
        
    for model in GROQ_MODELS:
        try:
            # Test minimal pour vérifier si le modèle répond
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=5
            )
            ACTIVE_MODEL = model
            print(f"Modèle Groq actif : {ACTIVE_MODEL}")
            return ACTIVE_MODEL
        except Exception:
            continue
    
    print("Aucun modèle Groq n'est disponible actuellement.")
    return None

# Sélection du modèle au démarrage
select_active_model()

def generate_explanation(candidate_name, job_title, score, matched_skills, candidate_experience, candidate_domain, job_domain):
    """Génère une explication personnalisée via Groq."""
    global ACTIVE_MODEL
    
    # Si aucun modèle n'était dispo, on retente une sélection rapide
    if not ACTIVE_MODEL:
        ACTIVE_MODEL = select_active_model()
        
    if not client or not ACTIVE_MODEL:
        return "Analyse indisponible momentanément."

    skills_text = ", ".join(matched_skills) if matched_skills else "aucune compétence commune détectée"

    if score >= 60:
        context = "bon match"
        instruction = "Explique positivement pourquoi ce candidat correspond bien à ce poste en mentionnant ses compétences communes et son expérience."
    elif score >= 40:
        context = "match partiel"
        instruction = "Explique que ce candidat correspond partiellement — mentionne ce qui correspond et ce qui manque."
    else:
        context = "match faible"
        instruction = "Explique honnêtement pourquoi ce profil ne correspond pas bien à ce poste en mentionnant les compétences manquantes."

    prompt = f"""
    Tu es un assistant RH professionnel tunisien. Analyse ce matching de recrutement :
    - Candidat : {candidate_name}
    - Expérience : {candidate_experience}
    - Domaine du candidat : {candidate_domain}
    - Poste visé : {job_title}
    - Domaine du poste : {job_domain}
    - Score de matching : {score}% ({context})
    - Compétences communes : {skills_text}
    {instruction}
    Réponds en 2-3 phrases maximum en français. Sois précis et professionnel.
    Ne commence pas par "Bonjour" ou des formules de politesse. N'utilise aucun emoji.
    """

    try:
        response = client.chat.completions.create(
            model=ACTIVE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150
        )
        explanation = response.choices[0].message.content.strip()
        
        if len(explanation.split()) < 10:
            return "Analyse indisponible momentanément."
            
        return explanation
    except Exception as e:
        print(f"Erreur Groq ({ACTIVE_MODEL}): {e}")
        return "Analyse indisponible momentanément."
