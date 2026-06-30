#Deliverables :
#Application: Should behave similarly to a chatbot / expert consultation system.
#User interacts with the system through a conversational interface "GUI"
#The user provides symptoms in natural language and the system analyzes them to suggest possible diseases based on the knowledge base(CSV) & by applying the learned knowledge representation in labs.
'''
 The System Should provide a simple & user-friendly interface where users can:
1-Enter their Symptoms in text form
2- View the system responses & Questions
3-See the diagnosis results and recommendations
'''
#If the system cannot determine the disease with enough certainty , it should continue asking the user additional questions about other possible symptoms in order to narrow down the diagnosis and reach more accurate conclusion
#If multiple diseases match the provided symptoms , the system should display a percentage of certainty (confidence level) for each possible disease
#After determining the most probable disease, the system should display precautions or health recommendations from the dataset to help the user manage the condition or reduce symptoms

#Libraries

import pandas as pd
import re
import nltk
import tkinter as tk
from tkinter import scrolledtext, font

# Tools for NLP from the library named NLTK

from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.corpus import stopwords


#one time downloads for nltk used (downloaded once on the first run)

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('punkt_tab')

#Experta so we can use the Forward chaining method to apply knowledge representation

from experta import *

# Kanren for logical programming
from kanren import run, eq, var, membero, lall

#--------------------------------------------------------------------------------------------------#

def load_dataset():
    df = pd.read_csv('Medical_Diagnosis_Expert_System__1.csv')
    df.columns = [c.strip().lower() for c in df.columns]

    disease_symptom_map= {}
    disease_precaution_map= {}

    for _, row in df.iterrows():
        disease = str(row['disease']).strip()
        symptoms_raw = str(row['symptoms']).strip()
        precautions = str(row['precautions']).strip() if pd.notna(row.get('precautions')) else "Can't find suitable precautions , Please Consult a doctor."

        symptoms = [s.strip().lower() for s in symptoms_raw.split(",") if s.strip()]

        if disease not in disease_symptom_map:
            disease_symptom_map[disease] = set()
        disease_symptom_map[disease].update(symptoms)

        if disease not in disease_precaution_map or disease_precaution_map[disease]:
            disease_precaution_map[disease] = precautions
    return disease_symptom_map, disease_precaution_map

#Data Load

DATASET_PATH= "Medical_Diagnosis_Expert_System__1.csv"
disease_symptom_map, disease_precaution_map = load_dataset()

ALL_SYMPTOMS = sorted(set(s for symptoms in disease_symptom_map.values() for s in symptoms))

# in the previous function , the function iterates through every row in the datasets to gets all symptoms and symptom variants for one unified disease and put it in a unified set so each disease had one symptom profile. Also stores the pracaution string for each disease.



# ============================================================
# NLP Initialization and word training
# ============================================================

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Build a synonym/alias map: maps common English words -> dataset symptom keys
# This bridges the gap between what users say and what the dataset uses
SYMPTOM_ALIAS = {
    "itch": "itching", "itchy": "itching", "scratching": "itching",
    "rash": "skin_rash", "rashes": "skin_rash",
    "sneeze": "continuous_sneezing", "sneezing": "continuous_sneezing",
    "shiver": "shivering", "shivers": "shivering",
    "chill": "chills", "cold": "chills",
    "watery eyes": "watering_from_eyes", "watering eyes": "watering_from_eyes",
    "stomach ache": "stomach_pain", "stomachache": "stomach_pain",
    "stomach pain": "stomach_pain", "belly pain": "stomach_pain",
    "acid": "acidity", "acidic": "acidity", "heartburn": "acidity",
    "vomit": "vomiting", "nausea": "nausea", "throw up": "vomiting",
    "fever": "high_fever", "high fever": "high_fever", "mild fever": "mild_fever",
    "cough": "cough", "coughing": "cough",
    "headache": "headache", "head pain": "headache",
    "fatigue": "fatigue", "tired": "fatigue", "exhausted": "fatigue",
    "diarrhea": "diarrhoea", "diarrhoea": "diarrhoea", "loose stool": "diarrhoea",
    "joint pain": "joint_pain", "joint ache": "joint_pain",
    "skin peeling": "skin_peeling", "peeling skin": "skin_peeling",
    "yellow skin": "yellowish_skin", "yellowish skin": "yellowish_skin", "jaundice": "yellowish_skin",
    "yellow eyes": "yellowing_of_eyes",
    "back pain": "back_pain",
    "neck pain": "neck_pain",
    "chest pain": "chest_pain",
    "breathless": "breathlessness", "shortness of breath": "breathlessness",
    "sweat": "sweating", "sweating": "sweating",
    "weight loss": "weight_loss", "losing weight": "weight_loss",
    "weight gain": "weight_gain",
    "blurred vision": "blurred_and_distorted_vision", "blurry vision": "blurred_and_distorted_vision",
    "anxiety": "anxiety", "anxious": "anxiety",
    "depression": "depression", "depressed": "depression",
    "dizziness": "dizziness", "dizzy": "dizziness",
    "pimple": "pus_filled_pimples", "pimples": "pus_filled_pimples", "acne": "pus_filled_pimples",
    "blackhead": "blackheads", "blackheads": "blackheads",
    "burning urination": "burning_micturition", "burn when urinating": "burning_micturition",
    "constipation": "constipation",
    "muscle pain": "muscle_pain", "muscle ache": "muscle_pain",
    "muscle weakness": "muscle_weakness",
    "loss of appetite": "loss_of_appetite", "no appetite": "loss_of_appetite",
    "dark urine": "dark_urine",
    "swollen lymph nodes": "swelled_lymph_nodes",
    "runny nose": "runny_nose",
    "throat irritation": "throat_irritation", "sore throat": "throat_irritation",
    "fast heartbeat": "fast_heart_rate", "heart racing": "fast_heart_rate",
    "obesity": "obesity", "overweight": "obesity",
    "stiff neck": "stiff_neck",
    "knee pain": "knee_pain",
    "hip pain": "hip_joint_pain",
    "spinning": "spinning_movements", "vertigo": "spinning_movements",
    "unsteady": "unsteadiness", "balance problem": "loss_of_balance",
    "blister": "blister", "blisters": "blister",
    "red spots": "red_spots_over_body",
}

#normalizes lower text and also removes whitespace
def normalize_text(text):

    return text.lower().strip()

#NLP initialization and training
def extract_symptoms_nlp(user_text, all_symptoms):

    text = normalize_text(user_text)
    matched = set()

    #multi_word matching with dataset
    for alias, symptom_key in SYMPTOM_ALIAS.items():
        if alias in text:
            matched.add(symptom_key)

    #  Tokenization
    tokens = word_tokenize(text)

    #  removal of stopwords
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]

    # Lemmatization and stemming
    processed_tokens = []
    for token in tokens:
        lemma = lemmatizer.lemmatize(token)
        stem = stemmer.stem(token)
        processed_tokens.append(token)
        processed_tokens.append(lemma)
        processed_tokens.append(stem)

    #  direct matching against all known symptom keys
    symptom_words = set()
    for sym in all_symptoms:
        for part in sym.split("_"):
            symptom_words.add(part)

    for sym in all_symptoms:
        sym_parts = sym.split("_")
        sym_lemmas = [lemmatizer.lemmatize(p) for p in sym_parts]
        sym_stems = [stemmer.stem(p) for p in sym_parts]

        for token in processed_tokens:
            if token in sym_parts or token in sym_lemmas or token in sym_stems:
                matched.add(sym)
                break

    # Bigram check , this is for checking "catching" if there is any two word symptopms such as the symptom : back_pain
    bigrams = [tokens[i] + "_" + tokens[i+1] for i in range(len(tokens)-1)]
    for bg in bigrams:
        if bg in all_symptoms:
            matched.add(bg)

    return list(matched)


#------------------------------------------------------------------------------------------------------------------------------#
#Next part : semantic networks using kanren
#------------------------------------------------------------------------------------------------------------------------------#
def build_kanren_facts(disease_symptom_map):
    facts =[]
    for disease, symptoms in disease_symptom_map.items():
        for symptom in symptoms:
            # Fixed: store as (disease, symptom) for membero matching
            facts.append((disease, symptom))
    return facts

def query_diseases_by_symptoms(user_symptom, disease_symptoms_map):
    facts = build_kanren_facts(disease_symptoms_map)

    disease_var = var('disease')
    symptom_var = var('symptom')

    disease_matches= {}
    for symptom in user_symptom:
        # Now membero expects (disease, symptom)
        results = run(0 , disease_var , membero((disease_var, symptom), facts))

        for disease in results:
            if disease not in disease_matches:
                disease_matches[disease] = []
            disease_matches[disease].append(symptom)

    return disease_matches

#------------------------------------------------------------------------------------------------------------#
#next block : Experta expert system "forward chaining" so rules fire when conditions on facts are met
#------------------------------------------------------------------------------------------------------------#

class SymptomFact(Fact):
    pass

class DiagnosisResult(Fact):
    pass

class MedicalDiagnosisEngine(KnowledgeEngine):
    """Forward‑chaining engine: fires one rule per symptom to score diseases."""

    def __init__(self, disease_symptom_map):
        super().__init__()
        # A reference to the knowledge base – used inside the rule
        self.disease_symptom_map = disease_symptom_map
        # Will be filled during a diagnose() call
        self.diagnosis_scores = {}   # disease -> number of matched symptoms

    @Rule(SymptomFact(name=MATCH.sym))
    def score_matching_diseases(self, sym):
        """For each declared symptom, add 1 to every disease that contains it."""
        for disease, disease_symptom_set in self.disease_symptom_map.items():
            if sym in disease_symptom_set:
                self.diagnosis_scores[disease] = self.diagnosis_scores.get(disease, 0) + 1

    def diagnose(self, confirmed_symptoms):
        # Reset engine and scores, declare all symptoms, run
        self.reset()
        self.diagnosis_scores = {}
        for sym in confirmed_symptoms:
            self.declare(SymptomFact(name=sym))
        self.run()
        return self.diagnosis_scores

def compute_confidence(diagnosis_scores, disease_symptom_map, confirmed_symptoms):
    if not diagnosis_scores:
        return {}
    result = {}
    user_count = len(confirmed_symptoms)

    for disease, matched_count in diagnosis_scores.items():
        disease_total = len(disease_symptom_map.get(disease, []))
        if user_count == 0 or disease_total == 0:
            continue
        precision = matched_count / user_count
        recall = matched_count / disease_total
        if precision + recall == 0:
            continue
        f1 = 2 * precision * recall / (precision + recall)
        result[disease]= round(f1 * 100, 1)

    total = sum(result.values())
    if total > 0:
        result = {d: round(s / total * 100, 1) for d, s in result.items()}
    return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))

#------------------------------------------------------------------------------------------------------------#
# next block : diagnosis contoller
#------------------------------------------------------------------------------------------------------------#

CONFIDENCE_THRESHOLD = 60.0 #percentage where we can declare a diagnosis#
MIN_SYMPTOMS_BEFORE_ASK = 1 #follow-up questions are initiated when the user gives 1 symptom
MAX_FOLLOWUP_QUESTIONS = 7 # follow-up questions are maxed at 7 questions to avoid fatigue

class DiagnosisController:
    def __init__(self, disease_symptom_map, disease_precaution_map):
        self.disease_symptom_map = disease_symptom_map
        self.disease_precaution_map= disease_precaution_map
        self.engine = MedicalDiagnosisEngine(disease_symptom_map)

        self.confirmed_symptoms = set()   # Fixed typo
        self.asked_symptoms = set()
        self.followup_count = 0
        self.session_active = True
        self._pending_symptom = None      # Initialize pending symptom



    def reset(self):
        self.confirmed_symptoms = set()
        self.asked_symptoms = set()
        self.followup_count = 0
        self.session_active = True
        self._pending_symptom = None

    def process_input(self, user_text):
         newly_found = extract_symptoms_nlp(user_text, ALL_SYMPTOMS)

         lowered = user_text.strip().lower()
         if lowered in ("yes", "y" , "yeah" , "yep","yup", "sure"):
             if self._pending_symptom:   # simplified check
                 newly_found = [self._pending_symptom]
                 self._pending_symptom = None

         elif lowered in ("no", "n" , "nope" , "nah" , "nope"):
             self._pending_symptom = None
             return self._next_followup_or_diagnose()

         # Fixed unreachable code: if no symptoms found and no previous symptoms, ask for more details
         if not newly_found and not self.confirmed_symptoms:
             return ("I couldn't identify any symptoms from the data you gave me. \n"
                     "Please describe your symptoms in plain english and try again. "
                     "For Example : I have a headache, fever and i feel very tired")

         # Update confirmed symptoms with any newly found ones
         if newly_found:
             self.confirmed_symptoms.update(newly_found)

         # Kanren query (informational, not used later, but preserved)
         kanren_matches = query_diseases_by_symptoms(self.confirmed_symptoms, self.disease_symptom_map)

         scores = self.engine.diagnose(self.confirmed_symptoms)
         confidence = compute_confidence(scores, self.disease_symptom_map, self.confirmed_symptoms)

         if not confidence:
             return ("I wasn't able to match your symptoms to any disease in my known knowledge. \n"
                     "Please try again and describe your symptoms in a different way or add more details")

         top_disease, top_conf = list(confidence.items())[0]

         if top_conf >= CONFIDENCE_THRESHOLD or self.followup_count >= MAX_FOLLOWUP_QUESTIONS:
             return self._build_diagnosis_response(confidence, top_disease)
         else:
             return self._ask_followup(confidence, top_disease)




    def _ask_followup(self, confidence, top_disease):
        self.followup_count += 1
        candidate_symptoms= self.disease_symptom_map.get(top_disease, set())
        unasked = [s for s in candidate_symptoms
                   if s not in self.confirmed_symptoms and s not in self.asked_symptoms]

        if not unasked:
            return self._next_followup_or_diagnose()   # Fixed method name

        def discriminating_score(sym):
            return sum(1 for d, syms in self.disease_symptom_map.items() if sym in syms)

        best_sym = min(unasked, key=discriminating_score)
        self.asked_symptoms.add(best_sym)
        self._pending_symptom = best_sym

        readable = best_sym.replace("_", " ")
        partial_results = self._format_partial_confidence(confidence)

        return (f"📊 Current assessment:\n{partial_results}\n\n"
                f"🔎 To narrow down the diagnosis, I need to ask:\n"
                f"   Do you also experience **{readable}**? (yes/no)")

    def _next_followup_or_diagnose(self):
        scores = self.engine.diagnose(self.confirmed_symptoms)
        confidence = compute_confidence(scores, self.disease_symptom_map, self.confirmed_symptoms)
        if not confidence:
            return "Unable to give diagnosis with the given symptoms"
        top_disease = list(confidence.keys())[0]
        top_conf = list(confidence.values())[0]
        if top_conf >= CONFIDENCE_THRESHOLD or self.followup_count >= MAX_FOLLOWUP_QUESTIONS:
            return self._build_diagnosis_response(confidence, top_disease)
        return self._ask_followup(confidence, top_disease)

    def _build_diagnosis_response(self, confidence, top_disease):
        self.session_active = False
        lines = ["━" * 45]
        lines.append("🩺 DIAGNOSIS RESULTS")
        lines.append("━" * 45)

        top_candidates = list(confidence.items())[:5]
        for disease, conf in top_candidates:
            bar = "█" * int(conf / 5) + "░" * (20 - int(conf / 5))
            lines.append(f"  {disease:<35} {conf:5.1f}%  |{bar}|")

        lines.append("")
        lines.append(f"✅ Most Probable Diagnosis: **{top_disease}**")
        lines.append("")



        precaution = self.disease_precaution_map.get(top_disease, "Consult a doctor.")
        lines.append("💊 Recommended Precautions / Actions:")
        for  i, prec in enumerate(precaution.split(","), 1):
            lines.append(f"   {i}. {prec.strip().capitalize()}")

        lines.append("")
        lines.append("━" * 45)
        lines.append("⚠️  This is an AI-based expert system, not a")
        lines.append("    substitute for professional medical advice.")
        lines.append("━" * 45)
        return "\n".join(lines)


    def _format_partial_confidence(self, confidence):
        lines = []
        for disease, conf in list(confidence.items())[:3]:
            lines.append(f"   • {disease}: {conf:.1f}%")
        return "\n".join(lines)


#-------------------------------------------------------------------------------------------------------------#
#Following block : GUI
#-------------------------------------------------------------------------------------------------------------#

FONT_NAME = "Segoe UI"
BG_COLOR = "#1e1e2e"
USER_COLOR = "#89dceb"
BOT_COLOR = "#a6e3a1"
BOT_QUESTION_COLOR = "#f9e2af"
RESULT_COLOR = "#cba6f7"
HEADER_COLOR = "#f38ba8"
ENTRY_BG = "#313244"
ENTRY_FG = "#cdd6f4"


class MedicalChatbotApp:

    def __init__(self, root):
        self.root = root
        self.root.title("🩺 Medical Diagnosis Expert System")
        self.root.configure(bg=BG_COLOR)
        self.root.geometry("760x620")
        self.root.resizable(True, True)

        self.controller = DiagnosisController(disease_symptom_map, disease_precaution_map)
        self._build_ui()
        self._show_welcome()

    def _build_ui(self):
        # --- Title bar ---
        title_frame = tk.Frame(self.root, bg=HEADER_COLOR, pady=8)
        title_frame.pack(fill=tk.X)
        tk.Label(title_frame, text="🩺 Medical Diagnosis Expert System",
                 font=(FONT_NAME, 14, "bold"), bg=HEADER_COLOR, fg="#1e1e2e").pack()

        # --- Chat display area ---
        chat_frame = tk.Frame(self.root, bg=BG_COLOR)
        chat_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 0))

        self.chat_display = scrolledtext.ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            font=(FONT_NAME, 11),
            bg="#181825",
            fg=ENTRY_FG,
            state=tk.DISABLED,
            bd=0,
            padx=12,
            pady=10,
            insertbackground=ENTRY_FG,
            relief=tk.FLAT
        )
        self.chat_display.pack(fill=tk.BOTH, expand=True)

        # Configure text tags for color-coded messages
        self.chat_display.tag_config("user", foreground=USER_COLOR, font=(FONT_NAME, 11, "bold"))
        self.chat_display.tag_config("bot", foreground=BOT_COLOR, font=(FONT_NAME, 11))
        self.chat_display.tag_config("question", foreground=BOT_QUESTION_COLOR, font=(FONT_NAME, 11))
        self.chat_display.tag_config("result", foreground=RESULT_COLOR, font=(FONT_NAME, 10, "bold"))
        self.chat_display.tag_config("header", foreground=HEADER_COLOR, font=(FONT_NAME, 11, "bold"))
        self.chat_display.tag_config("separator", foreground="#45475a")

        # --- Input row ---
        input_frame = tk.Frame(self.root, bg=BG_COLOR, pady=8)
        input_frame.pack(fill=tk.X, padx=10, pady=(6, 10))

        self.entry = tk.Entry(
            input_frame,
            font=(FONT_NAME, 12),
            bg=ENTRY_BG,
            fg=ENTRY_FG,
            insertbackground=ENTRY_FG,
            relief=tk.FLAT,
            bd=6
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6)
        self.entry.bind("<Return>", lambda e: self._send())

        send_btn = tk.Button(
            input_frame, text="Send ➤",
            font=(FONT_NAME, 11, "bold"),
            bg="#89b4fa", fg="#1e1e2e",
            activebackground="#74c7ec",
            relief=tk.FLAT, bd=0, padx=12, pady=6,
            cursor="hand2",
            command=self._send
        )
        send_btn.pack(side=tk.LEFT, padx=(8, 4))

        reset_btn = tk.Button(
            input_frame, text="🔄 New Session",
            font=(FONT_NAME, 10),
            bg="#45475a", fg=ENTRY_FG,
            activebackground="#585b70",
            relief=tk.FLAT, bd=0, padx=10, pady=6,
            cursor="hand2",
            command=self._new_session
        )
        reset_btn.pack(side=tk.LEFT, padx=4)

    def _show_welcome(self):
        welcome = (
            "Welcome to the Medical Diagnosis Expert System!\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "Please describe your symptoms in natural language.\n"
            "Example: \"I have itching, skin rash, and fever.\"\n"
            "I will analyze your symptoms and suggest possible diagnoses.\n"
        )
        self._append_message("🤖 System", welcome, "header")

    def _send(self):
        user_text = self.entry.get().strip()
        if not user_text:
            return
        self.entry.delete(0, tk.END)

        self._append_message("👤 You", user_text, "user")

        if not self.controller.session_active:
            self._append_message("🤖 System",
                                 "Session complete. Click 'New Session' to start again.", "bot")
            return

        response = self.controller.process_input(user_text)

        # Choose tag based on response content
        if "DIAGNOSIS RESULTS" in response or "Most Probable" in response:
            tag = "result"
        elif "?" in response or "yes/no" in response:
            tag = "question"
        else:
            tag = "bot"

        self._append_message("🤖 System", response, tag)

    def _append_message(self, sender, message, tag):
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.insert(tk.END, f"\n{sender}:\n", tag)
        self.chat_display.insert(tk.END, f"{message}\n", tag)
        self.chat_display.config(state=tk.DISABLED)
        self.chat_display.see(tk.END)

    def _new_session(self):
        self.controller.reset()
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete("1.0", tk.END)
        self.chat_display.config(state=tk.DISABLED)
        self._show_welcome()


# ============================================================
# BLOCK 8: ENTRY POINT
# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = MedicalChatbotApp(root)
    root.mainloop()