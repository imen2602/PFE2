import re
import string
import fitz  # PyMuPDF
import easyocr
import numpy as np
from pdf2image import convert_from_path

# Liste des compétences techniques reconnues par le système
TECHNICAL_SKILLS_LIST = [
    "python", "flask", "django", "java", "spring", "react", "node", "javascript",
    "cpp", "csharp", "dotnet", "stm32", "arm", "embedded", "embarque", "do178",
    "avionique", "trace32", "aerospatial", "rtos", "linux", "autosar", "can",
    "firmware", "sql", "mysql", "postgresql", "mongodb", "docker", "kubernetes",
    "git", "aws", "azure", "ml", "machinelearning", "datascience", "scikit",
    "pandas", "numpy", "devops", "kubernetes", "sap", "comptabilite", "pentest", 
    "parefeu", "vulnerabilites", "siem", "kalilinux", "forensics", "bilan", 
    "ethicalhacking", "php", "html", "css", "seo", "crm", "salesforce", "b2b", "marketing", "commercial", "negociation", "vente", "management"
]

# Écoles d'ingénieurs et universités tunisiennes = niveau Bac+5 garanti
# Même si le CV mentionne "licence", la présence du nom de l'école prime
ENGINEERING_SCHOOLS = [
    "enit", "eniso", "ensi", "esprit", "enim", "enicarthage",
    "insat", "supcom", "ecole polytechnique tunisie", "centrale tunis", "polytechnique",
    "iset", "issat", "fsb", "fst", "fseg", "ihec", "isg",
    "ecole normale superieure", "eni", "medtech", "tek-up"
]

# Liste des mots vides (mots de liaison sans valeur sémantique)
STOPWORDS = set([
    "le","la","les","de","du","des","un","une","au","aux","en","et","ou","par",
    "sur","sous","dans","pour","avec","sans","est","sont","sera","ont","été",
    "ce","ces","cet","cette","mes","tes","ses","nos","vos","leur","leurs",
    "qui","que","quoi","dont","où","comme","mais","donc","car","ni","si",
    "the","and","with","for","from","that","this","these","those","have","been",
    "in","on","at","to","of","by","is","are","was","were","be","an","as","if",
    "or","so","but","not","all","can","will","had","has","its","our","your",
    "développé","travaillé","réalisé","assuré","participé","maintenu","créé",
    "optimisé","élaboré","géré","conduit","piloté","suivi","effectué","mené",
    "conçu","analysé","implémenté","intégré","déployé","configuré","installé",
    "developed","managed","implemented","designed","created","optimized",
    "handled","maintained","supported","led","built","deployed","configured",
    "responsible","worked","done","using","used","working","building","creating",
    "expérience","experience","projet","project","équipe","team","compétence",
    "skill","connaissance","knowledge","mission","tâche","task","maitrise",
    "gestion","conception","mise","oeuvre","pilotage","support","technique",
    "solution","développement","analyse","formation","diplôme","université",
    "ans","an","chez","habite","ville",
    "communication", "collaboration", "personnel", "motivation", "dynamique",
    "autonome", "rigoureux", "sérieux", "ponctuel", "créatif", "adaptable",
    "enseignant", "professeur", "formateur", "administratif", "commercial"
])

def protect_special_skills(text):
    """Normalise les termes techniques contenant des caractères spéciaux."""
    # Normalisations demandées par l'utilisateur
    text = re.sub(r"ci-cd", " cicd ", text, flags=re.IGNORECASE)
    text = re.sub(r"ci/cd", " cicd ", text, flags=re.IGNORECASE)
    text = re.sub(r"react\.js", " react ", text, flags=re.IGNORECASE)
    text = re.sub(r"node\.js", " node ", text, flags=re.IGNORECASE)
    text = re.sub(r"vue\.js", " vue ", text, flags=re.IGNORECASE)
    text = re.sub(r"reactjs", " react ", text, flags=re.IGNORECASE)
    text = re.sub(r"nodejs", " node ", text, flags=re.IGNORECASE)
    text = re.sub(r"spring\s+boot", " springboot ", text, flags=re.IGNORECASE)

    # Autres normalisations existantes
    text = re.sub(r"do-178[bc]?", " do178 ", text, flags=re.IGNORECASE)
    text = re.sub(r"do\s+178[bc]?", " do178 ", text, flags=re.IGNORECASE)
    text = re.sub(r"c\+\+", " cpp ", text, flags=re.IGNORECASE)
    text = re.sub(r"c#", " csharp ", text, flags=re.IGNORECASE)
    text = re.sub(r"\.net\b", " dotnet ", text, flags=re.IGNORECASE)
    text = re.sub(r"angular\.js", " angularjs ", text, flags=re.IGNORECASE)
    text = re.sub(r"machine\s+learning", " machinelearning ", text, flags=re.IGNORECASE)
    text = re.sub(r"deep\s+learning", " deeplearning ", text, flags=re.IGNORECASE)
    text = re.sub(r"data\s+science", " datascience ", text, flags=re.IGNORECASE)
    text = re.sub(r"kali\s+linux", " kalilinux ", text, flags=re.IGNORECASE)
    text = re.sub(r"reseaux\s+sociaux", " reseauxsociaux ", text, flags=re.IGNORECASE)
    text = re.sub(r"marketing\s+digital", " marketingdigital ", text, flags=re.IGNORECASE)
    text = re.sub(r"pare-feu", " parefeu ", text, flags=re.IGNORECASE)
    text = re.sub(r"ethical\s+hacking", " ethicalhacking ", text, flags=re.IGNORECASE)
    return text

def detect_language_deterministic(text):
    """Détermine si le texte est en français ou en anglais en comptant les mots clés."""
    text_lower = text.lower()
    fr_markers = len(re.findall(r'\b(le|la|les|de|du|des|et|en|un|une|est|sont|avec|pour|dans|sur)\b', text_lower))
    en_markers = len(re.findall(r'\b(the|and|with|for|in|is|are|of|to|at|by|an|or)\b', text_lower))
    return "fr" if fr_markers >= en_markers else "en"

def clean_text(text):
    """Nettoie le texte en supprimant la ponctuation, les liens et les emails."""
    text = protect_special_skills(text)
    
    # Remplacement des séparateurs spécifiques par des espaces
    text = text.replace('/', ' ')
    text = text.replace('·', ' ')
    text = text.replace('|', ' ')
    text = text.replace(',', ' ')
    
    # Remplacer les tirets entre deux mots par un espace
    text = re.sub(r'(\w)-(\w)', r'\1 \2', text)
    
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'\+?216\s*\d[\d\s]{7,}', ' ', text)
    for ch in string.punctuation:
        text = text.replace(ch, ' ')
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_and_filter(text):
    """Découpe le texte en mots et filtre les termes inutiles."""
    tokens = text.split()
    filtered = [
        t for t in tokens
        if t not in STOPWORDS and (len(t) > 1 or t in TECHNICAL_SKILLS_LIST)
    ]
    return filtered

def get_clean_pipeline(text):
    """Exécute toute la chaîne de traitement sur un texte brut."""
    cleaned = clean_text(text)
    tokens = tokenize_and_filter(cleaned)
    return " ".join(tokens)

def build_weighted_text(cv_data):
    """Construit un texte enrichi pour le matching en favorisant les compétences et l'expérience."""
    skills = " ".join(cv_data.get('competences', []))
    exp    = cv_data.get('experience', "")
    edu    = cv_data.get('diplome', "") + " " + cv_data.get('universite', "")
    return f"{skills} {skills} {exp} {exp} {edu}"

# Initialisation EasyOCR (français + anglais)
# Chargé une seule fois au démarrage pour éviter la lenteur
ocr_reader = None

def get_ocr_reader():
    global ocr_reader
    if ocr_reader is None:
        print("Chargement EasyOCR (français + anglais)...")
        ocr_reader = easyocr.Reader(['fr', 'en'], gpu=False)
    return ocr_reader

def extract_text_from_pdf(pdf_path):
    """
    Extraction intelligente du texte depuis un PDF.
    Stratégie :
    1. Essaie PyMuPDF (rapide, pour PDFs numériques)
    2. Si texte insuffisant → utilise EasyOCR (pour PDFs scannés ou images)
    """
    text = ""
    try:
        # ÉTAPE 1 : PyMuPDF (millisecondes)
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text() + " "

        # Si le texte extrait est suffisant → pas besoin d'OCR
        if len(text.strip()) > 100:
            print(f"Extraction PyMuPDF réussie : {len(text)} caractères")
            return text

        # ÉTAPE 2 : EasyOCR (pour PDFs scannés ou images)
        print("Texte insuffisant avec PyMuPDF → utilisation EasyOCR...")
        reader = get_ocr_reader()
        images = convert_from_path(pdf_path, dpi=200)
        ocr_text = ""
        for i, image in enumerate(images):
            img_array = np.array(image)
            results = reader.readtext(img_array, detail=0, paragraph=True)
            ocr_text += " ".join(results) + " "
            print(f"Page {i+1} traitée par EasyOCR")

        print(f"Extraction EasyOCR réussie : {len(ocr_text)} caractères")
        return ocr_text

    except Exception as e:
        print(f"Erreur extraction PDF: {e}")
        return text if text else ""


def detect_level_from_text(cv_text):
    """
    Détermine si un candidat est Bac+5 ou Bac+3 à partir du texte brut de son CV.
    Règle : si une école d'ingénieur est mentionée  → Bac+5, peu importe le mot 'licence'.
    Retourne : 'bac5' ou 'bac3'
    """
    if not cv_text or not isinstance(cv_text, str):
        return 'bac5'
    text_lower = cv_text.lower()
    pattern = lambda school: re.search(r'\b' + re.escape(school) + r'\b', text_lower)
    schools_found = [s for s in ENGINEERING_SCHOOLS if pattern(s)]
    print(f"DEBUG niveau: schools_found={schools_found}")
    print(f"DEBUG niveau: has_licence={'licence' in text_lower}")

    # Priorité 1 : école d'ingénieur reconnue→ forcément Bac+5
    check_school = lambda s: bool(re.search(r'\b' + re.escape(s) + r'\b', text_lower))
    if any(check_school(school) for school in ENGINEERING_SCHOOLS):
        return 'bac5'
    # Priorité 2 : mots-clés explicites Bac+5
    if any(w in text_lower for w in ['ingénieur', 'ingenieur', 'master', 'mastère', 'bac+5', 'bac 5']):
        return 'bac5'
    # Priorité 3 : mots-clés explicites Bac+3
    if any(w in text_lower for w in ['licence', 'bachelor', 'bac+3', 'bac 3', 'bac+2', 'bts']):
        return 'bac3'
    # Valeur par défaut : Bac+5 (on privilégie l'inclusion)
    return 'bac5'


def detect_domain(competences):
    """
    Détecte automatiquement le domaine métier d'un candidat à partir
    de sa liste de compétences ou d'un texte brut.
    """
    if isinstance(competences, str):
        comp_set = set(competences.lower().split())
    else:
        comp_set = set(c.lower() for c in competences)
    
    # Domaines basés sur les mots-clés fournis par l'utilisateur
    if any(w in comp_set for w in ['embarqué','embarque','firmware','stm32','do178','fpga','vhdl','rtos','avionique','microcontrôleur','trace32','arm','can']):
        return "Embarque"
    elif any(w in comp_set for w in ['react','angular','vue','frontend','fullstack','node','nodejs','javascript','html','css','php','mongodb']):
        return "FullStack"
    elif any(w in comp_set for w in ['machinelearning','datascience','tensorflow','scikit','pandas','deeplearning','ml','numpy','ai']):
        return "DataScience"
    elif any(w in comp_set for w in ['cybersecurite','securite','pentest','cyber','siem','parefeu','kali','forensics','cryptographie']):
        return "Securite"
    elif any(w in comp_set for w in ['finance','comptabilite','audit','bilan','sap','fiscal','trésorerie','excel']):
        return "Finance"
    elif any(w in comp_set for w in ['marketing','seo','digital','reseauxsociaux','googleads','communication']):
        return "Marketing"
    elif any(w in comp_set for w in ['telecom','reseaux','cisco','5g','fibre']):
        return "Telecom"
    elif any(s in comp_set for s in ["crm", "salesforce", "b2b", "negociation", "vente"]):
        return "Marketing"
    elif any(w in comp_set for w in ['python','java','flask','spring','docker','kubernetes','devops','sql','mysql','php','django','api','microservices']):
        return "Informatique"
    else:
        return "Informatique"


# ─────────────────────────────────────────────────────────────
# Mots-clés pour filtrer l'expérience technique par domaine
# ─────────────────────────────────────────────────────────────
TECHNICAL_EXPERIENCE_KEYWORDS = {
    "Embarque": ["embarqué", "firmware", "stm32", "électronique", "hardware", "microcontrôleur"],
    "Informatique": ["développeur", "developer", "ingénieur", "engineer", "software", "informatique", "java", "python", "backend", "stage", "stagiaire"],
    "FullStack": ["développeur", "developer", "web", "fullstack", "frontend", "backend", "javascript", "react", "node", "angular", "stage", "stagiaire", "ingénieur", "engineer"],
    "DataScience": ["data", "analyste", "scientist", "machine learning", "ia", "intelligence artificielle"],
    "Securite": ["sécurité", "cybersécurité", "réseau", "pentest", "administrateur"],
    "Finance": ["comptable", "financier", "auditeur", "contrôleur", "trésorier"],
    "Marketing": ["commercial", "directeur", "vente", "manager", "responsable", "business", "crm"],
    "Telecom": ["télécom", "réseau", "cisco", "infrastructure"]
}

def calculate_experience(cv_text, domain="Informatique"):
    """
    Calcule le nombre d'années d'expérience technique liée au domaine.
    Ne compte que les blocs de texte contenant des mots-clés techniques.
    """
    import datetime
    current_year = datetime.datetime.now().year
    text_lower = cv_text.lower()
    
    # Mots-clés pertinents pour le domaine
    relevant_keywords = TECHNICAL_EXPERIENCE_KEYWORDS.get(domain, TECHNICAL_EXPERIENCE_KEYWORDS["Informatique"])
    
    # Découpage du texte en blocs (paragraphes ou lignes) pour isoler les expériences
    blocks = re.split(r'\n\n|\r\n\r\n', text_lower)
    if len(blocks) < 3: # Si peu de paragraphes, on tente un découpage plus fin
        blocks = text_lower.split('\n')

    total_years = 0
    
    for block in blocks:
        # On ne traite le bloc que s'il contient au moins un mot-clé technique du domaine
        if not any(kw in block for kw in relevant_keywords):
            continue
            
        # Extraction des dates dans ce bloc technique
        # Pattern 1 : YYYY - YYYY
        matches_range = re.findall(r'(\d{4})\s*[-–]\s*(\d{4})', block)
        for start, end in matches_range:
            diff = int(end) - int(start)
            if 0 < diff < 40: total_years += diff
            
        # Pattern 2 : YYYY - Présent
        matches_present = re.findall(r'(\d{4})\s*[-–]\s*(?:présent|aujourd\'hui|current|present)', block)
        for start in matches_present:
            diff = current_year - int(start)
            if 0 < diff < 40: total_years += diff
            
        # Pattern 3 : depuis YYYY
        matches_since = re.findall(r'(?:depuis|since)\s*(\d{4})', block)
        for start in matches_since:
            diff = current_year - int(start)
            if 0 < diff < 40: total_years += diff

    # Fallback : si aucun total via les dates mais mot-clé "X ans" dans un bloc technique
    if total_years == 0:
        for block in blocks:
            if any(kw in block for kw in relevant_keywords):
                exp_match = re.search(r'(\d+)\s*ans?', block)
                if exp_match:
                    total_years = max(total_years, int(exp_match.group(1)))

    return total_years
