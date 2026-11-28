import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["DGLBACKEND"] = "pytorch"

import re
import sys
import json
import pickle
import torch
import numpy as np
import pandas as pd
from itertools import combinations
from collections import defaultdict


GENERIC_ATC_NAMES = {
    "antibiotics",
    "other antibacterials",
    "antiinfectives",
    "other antibiotics",
    "combinations of antibacterials"
}

COMBINATION_ATC_KEYWORDS = (
    "in combination",
    "combinations of",
    "combinations,",
    "combined with",
    "incl. combinations",
)

SALT_SUFFIXES = (
    "hydrochloride",
    "dihydrochloride",
    "hcl",
    "sodium",
    "potassium",
    "calcium",
    "magnesium",
    "maleate",
    "tartrate",
    "fumarate",
    "besylate",
    "besilate",
    "mesylate",
    "mesilate",
    "monohydrate",
    "dihydrate",
    "trihydrate",
    "hemihydrate",
    "acetate",
    "succinate",
    "sulfate",
    "sulphate",
    "citrate",
    "phosphate",
    "nitrate",
    "bromide",
    "chloride",
    "gluconate",
    "lactate",
    "propionate",
    "valerate",
    "furoate",
    "dipropionate",
    "disodium",
    "tromethamine",
)

COMMON_DRUG_ALIASES = {
    "aspirin": ("DB00945", "acetylsalicylic acid"),
    "aspocid": ("DB00945", "acetylsalicylic acid"),
    "jusprin": ("DB00945", "acetylsalicylic acid"),
    "rivo": ("DB00945", "acetylsalicylic acid"),
    "ecosprin": ("DB00945", "acetylsalicylic acid"),
    "acetylsalicylic acid": ("DB00945", "acetylsalicylic acid"),
    "asa": ("DB00945", "acetylsalicylic acid"),
    "paracetamol": ("DB00316", "acetaminophen"),
    "panadol": ("DB00316", "acetaminophen"),
    "tylenol": ("DB00316", "acetaminophen"),
    "abimol": ("DB00316", "acetaminophen"),
    "cetal": ("DB00316", "acetaminophen"),
    "paramol": ("DB00316", "acetaminophen"),
    "adol": ("DB00316", "acetaminophen"),
    "advil": ("DB01050", "ibuprofen"),
    "brufen": ("DB01050", "ibuprofen"),
    "motrin": ("DB01050", "ibuprofen"),
    "voltaren": ("DB00586", "diclofenac"),
    "cataflam": ("DB00586", "diclofenac"),
    "declophen": ("DB00586", "diclofenac"),
    "aleve": ("DB00788", "naproxen"),
    "celebrex": ("DB00482", "celecoxib"),
    "mobic": ("DB00814", "meloxicam"),
    "coumadin": ("DB00682", "warfarin"),
    "marevan": ("DB00682", "warfarin"),
    "glucophage": ("DB00331", "metformin"),
    "cidophage": ("DB00331", "metformin"),
    "amaryl": ("DB00222", "glimepiride"),
    "glibenclamide": ("DB01016", "glyburide"),
    "daonil": ("DB01016", "glyburide"),
    "plavix": ("DB00758", "clopidogrel"),
    "lipitor": ("DB01076", "atorvastatin"),
    "ator": ("DB01076", "atorvastatin"),
    "crestor": ("DB01098", "rosuvastatin"),
    "zocor": ("DB00641", "simvastatin"),
    "lasix": ("DB00695", "furosemide"),
    "augmentin": ("DB01060", "amoxicillin"),
    "hibiotic": ("DB01060", "amoxicillin"),
    "curam": ("DB01060", "amoxicillin"),
    "megamox": ("DB01060", "amoxicillin"),
    "zithromax": ("DB00207", "azithromycin"),
    "zithrokan": ("DB00207", "azithromycin"),
    "klacid": ("DB01211", "clarithromycin"),
    "cipro": ("DB00537", "ciprofloxacin"),
    "ciprofar": ("DB00537", "ciprofloxacin"),
    "tavanic": ("DB01137", "levofloxacin"),
    "vibramycin": ("DB00254", "doxycycline"),
    "valium": ("DB00829", "diazepam"),
    "xanax": ("DB00404", "alprazolam"),
    "benadryl": ("DB01075", "diphenhydramine"),
    "concor": ("DB00612", "bisoprolol"),
    "norvasc": ("DB00381", "amlodipine"),
    "prilosec": ("DB00338", "omeprazole"),
    "nexium": ("DB00736", "esomeprazole"),
    "controloc": ("DB00213", "pantoprazole"),
    "flagyl": ("DB00916", "metronidazole"),
    "amrizole": ("DB00916", "metronidazole"),
    "ventolin": ("DB01001", "salbutamol"),
    "albuterol": ("DB01001", "salbutamol"),
    "adrenaline": ("DB00668", "epinephrine"),
    "noradrenaline": ("DB00368", "norepinephrine"),
    "lignocaine": ("DB00281", "lidocaine"),
    "glyceryl trinitrate": ("DB00727", "nitroglycerin"),
    "nitromak": ("DB00727", "nitroglycerin"),
    "dinitra": ("DB00883", "isosorbide dinitrate"),
    "viagra": ("DB00203", "sildenafil"),
    "cialis": ("DB00820", "tadalafil"),
    "cordarone": ("DB01118", "amiodarone"),
    "eliquis": ("DB06605", "apixaban"),
    "xarelto": ("DB06228", "rivaroxaban"),
    "tegretol": ("DB00564", "carbamazepine"),
    "depakine": ("DB00313", "valproic acid"),
    "diflucan": ("DB00196", "fluconazole"),
    "zoloft": ("DB01104", "sertraline"),
    "prozac": ("DB00472", "fluoxetine"),
    "lexapro": ("DB01175", "escitalopram"),
    "tramal": ("DB00193", "tramadol"),
    "priadel": ("DB01356", "lithium"),
}

DISEASE_SYNONYMS = {
    "peptic ulcer": "Disease_peptic_ulcer_disease",
    "stomach ulcer": "Disease_peptic_ulcer_disease",
    "gastric ulcer": "Disease_peptic_ulcer_disease",
    "duodenal ulcer": "Disease_peptic_ulcer_disease",
    "high blood pressure": "Disease_hypertension",
    "hypertension": "Disease_hypertension",
    "diabetes": "Disease_type_2_diabetes_mellitus",
    "diabetes mellitus": "Disease_type_2_diabetes_mellitus",
    "type 2 diabetes": "Disease_type_2_diabetes_mellitus",
    "seizure": "Disease_epilepsy",
    "seizures": "Disease_epilepsy",
    "epilepsy": "Disease_epilepsy",
    "anemia": "Disease_anemia_disease",
    "anaemia": "Disease_anemia_disease",
    "arrhythmia": "Disease_atrial_fibrillation_disease",
    "cardiac arrhythmia": "Disease_atrial_fibrillation_disease",
    "atrial fibrillation": "Disease_atrial_fibrillation_disease",
    "depression": "Disease_major_depressive_disorder",
    "major depression": "Disease_major_depressive_disorder",
    "stroke": "Disease_ischemic_stroke",
    "copd": "Disease_chronic_obstructive_pulmonary_disease",
    "migraine": "Disease_migraine_disorder",
    "bleeding disorder": "Disease_hemorrhagic_disease",
}

ALLERGY_SYNONYMS = {
    "penicillin": "Allergy_Penicillin",
    "penicillins": "Allergy_Penicillin",
    "amoxicillin": "Allergy_Penicillin",
    "ampicillin": "Allergy_Penicillin",
    "augmentin": "Allergy_Penicillin",
    "beta lactam": "Allergy_Penicillin",
    "sulfa": "Allergy_Sulfonamide",
    "sulfonamide": "Allergy_Sulfonamide",
    "sulfonamides": "Allergy_Sulfonamide",
    "nsaid": "Allergy_NSAID_Aspirin",
    "nsaids": "Allergy_NSAID_Aspirin",
    "aspirin": "Allergy_NSAID_Aspirin",
    "acetylsalicylic acid": "Allergy_NSAID_Aspirin",
    "ibuprofen": "Allergy_NSAID_Aspirin",
    "diclofenac": "Allergy_NSAID_Aspirin",
    "naproxen": "Allergy_NSAID_Aspirin",
    "cephalosporin": "Allergy_Cephalosporin",
    "cephalosporins": "Allergy_Cephalosporin",
    "macrolide": "Allergy_Macrolide",
    "macrolides": "Allergy_Macrolide",
    "tetracycline": "Allergy_Tetracycline",
    "tetracyclines": "Allergy_Tetracycline",
    "fluoroquinolone": "Allergy_Fluoroquinolone",
    "fluoroquinolones": "Allergy_Fluoroquinolone",
    "quinolone": "Allergy_Fluoroquinolone",
    "opioid": "Allergy_Opioid",
    "opioids": "Allergy_Opioid",
    "morphine": "Allergy_Opioid",
    "codeine": "Allergy_Opioid",
    "tramadol": "Allergy_Opioid",
    "iodine": "Allergy_Iodinated_Contrast",
    "contrast": "Allergy_Iodinated_Contrast",
    "ace inhibitor": "Allergy_ACE_Inhibitor",
    "aminoglycoside": "Allergy_Aminoglycoside",
    "anticonvulsant": "Allergy_Anticonvulsant",
    "insulin": "Allergy_Insulin",
    "local anesthetic": "Allergy_Local_Anesthetic",
    "lidocaine": "Allergy_Local_Anesthetic",
}

FALSE_POSITIVE_ALLERGY_PAIRS = {
    ("diphenhydramine", "Allergy_NSAID_Aspirin"),
    ("esomeprazole", "Allergy_NSAID_Aspirin"),
    ("misoprostol", "Allergy_NSAID_Aspirin"),
    ("choline", "Allergy_NSAID_Aspirin"),
    ("glucosamine", "Allergy_NSAID_Aspirin"),
    ("acetaminophen", "Allergy_Opioid"),
    ("paracetamol", "Allergy_Opioid"),
    ("ibuprofen", "Allergy_Opioid"),
    ("celecoxib", "Allergy_Opioid"),
    ("naloxone", "Allergy_Opioid"),
    ("naltrexone", "Allergy_Opioid"),
    ("meloxicam", "Allergy_Local_Anesthetic"),
    ("probenecid", "Allergy_Penicillin"),
    ("cilastatin", "Allergy_Penicillin"),
    ("trimethoprim", "Allergy_Sulfonamide"),
    ("brodimoprim", "Allergy_Sulfonamide"),
    ("liraglutide", "Allergy_Insulin"),
    ("lixisenatide", "Allergy_Insulin"),
}

TRUNCATED_PATHWAY_REPAIRS = {
    "peptic_ulcer_dise": "peptic_ulcer_disease",
    "gallbladder_disea": "gallbladder_disease",
    "clostridium_diffi": "Clostridium_difficile_infection",
    "intracerebral_hem": "intracerebral_hemorrhage",
    "chronic_obstructi": "chronic_obstructive_pulmonary_disease",
    "atrial_fibrillati": "atrial_fibrillation",
    "myocardial_infarc": "myocardial_infarction",
    "congestive_heart_": "congestive_heart_failure",
    "gastroesophageal_": "gastroesophageal_reflux_disease",
    "rheumatoid_arthri": "rheumatoid_arthritis",
    "inflammatory_bowe": "inflammatory_bowel_disease",
    "coronary_artery_d": "coronary_artery_disease",
    "hypertensive_diso": "hypertensive_disorder",
    "acute_kidney_inju": "acute_kidney_injury",
    "chronic_kidney_di": "chronic_kidney_disease",
}

STATE_DISPLAY_LABELS = {
    "State_Pregnancy": "Pregnancy",
    "State_Lactation": "Breastfeeding / Lactation",
    "State_Geriatric": "Geriatric Patient (65+ yrs)",
    "State_Pediatric": "Pediatric Patient (<12 yrs)",
}

PDE5_INHIBITORS = {"sildenafil", "tadalafil", "vardenafil", "avanafil"}
ORGANIC_NITRATES = {
    "nitroglycerin",
    "glyceryl trinitrate",
    "isosorbide dinitrate",
    "isosorbide mononitrate",
    "isosorbide",
    "amyl nitrite",
    "erythrityl tetranitrate",
    "pentaerythritol tetranitrate",
}

GERIATRIC_EXPLANATION_OVERRIDES = {
    "diphenhydramine": (
        "AGS Beers Criteria High Risk: Diphenhydramine (First-generation antihistamine) has strong anticholinergic effects that increase confusion, delirium, urinary retention, and fall risk in older adults.",
        "Diphenhydramine --[interacts_via]--> [Pathway_Anticholinergic_CNS] <--[linked_to]-- State_Geriatric"
    ),
    "esomeprazole": (
        "AGS Beers Criteria Caution: Esomeprazole (Proton pump inhibitor) increases the risk of Clostridioides difficile infection, bone loss, and fractures with prolonged use in older adults.",
        "Esomeprazole --[interacts_via]--> [Pathway_Gastric_Acid_LongTerm_PPI] <--[linked_to]-- State_Geriatric"
    ),
    "misoprostol": (
        "AGS Beers Criteria Caution: Misoprostol requires careful gastrointestinal and hemodynamic monitoring in older adults.",
        "Misoprostol --[interacts_via]--> [Pathway_Prostaglandin_GI] <--[linked_to]-- State_Geriatric"
    ),
}


class MedAIConflictEngine:
    def __init__(self, base_dir=None, sumgnn_dir=None, novel_ddi_threshold=0.85, mc_passes=3, use_gpu=True, use_cache=True):
        self.base_dir = os.path.abspath(base_dir) if base_dir else os.path.dirname(os.path.abspath(__file__))
        self.processed_dir = os.path.join(self.base_dir, "processed_graph")
        self.phase3_dir = os.path.join(self.base_dir, "raw_data", "allergy_physiology")
        self.checkpoints_dir = os.path.join(self.base_dir, "checkpoints")
        self.novel_ddi_threshold = novel_ddi_threshold
        self.mc_passes = mc_passes
        self.use_cache = use_cache

        local_bundle_sumgnn = os.path.join(self.base_dir, "SumGNN")
        if sumgnn_dir and os.path.exists(sumgnn_dir):
            self.sumgnn_dir = sumgnn_dir
        elif os.path.exists(local_bundle_sumgnn):
            self.sumgnn_dir = local_bundle_sumgnn
        elif os.path.exists("/content/SumGNN_Fast"):
            self.sumgnn_dir = "/content/SumGNN_Fast"
        else:
            self.sumgnn_dir = local_bundle_sumgnn

        with open(os.path.join(self.processed_dir, "entity2id.json"), "r", encoding="utf-8") as f:
            self.entity2id = json.load(f)
        with open(os.path.join(self.processed_dir, "id2entity.json"), "r", encoding="utf-8") as f:
            self.id2entity = json.load(f)
        with open(os.path.join(self.processed_dir, "relation_metadata_95classes.json"), "r", encoding="utf-8") as f:
            self.relation_meta = json.load(f)
        with open(os.path.join(self.processed_dir, "specific_clinical_explanations.json"), "r", encoding="utf-8") as f:
            self.specific_explanations = json.load(f)

        self.ddi_class_descriptions = {}
        ddi_desc_path = os.path.join(self.processed_dir, "ddi_class_descriptions.json")
        if os.path.exists(ddi_desc_path):
            with open(ddi_desc_path, "r", encoding="utf-8") as f:
                self.ddi_class_descriptions = json.load(f)

        drug_name_path = os.path.join(self.processed_dir, "drug_id_to_name.json")
        if os.path.exists(drug_name_path):
            with open(drug_name_path, "r", encoding="utf-8") as f:
                self.drug_id_to_name = json.load(f)
        else:
            self.drug_id_to_name = {}

        self.name_to_drugbank = {}
        for db_id, d_name in self.drug_id_to_name.items():
            self.name_to_drugbank[d_name.strip().lower()] = db_id
            self.name_to_drugbank[db_id.strip().upper()] = db_id

        self._load_or_build_indices()

        self.disease_lookup = {}
        self.allergy_lookup = {}
        self.state_lookup = {}
        for ent_key in self.entity2id.keys():
            low = ent_key.lower()
            norm = self._normalize_term(ent_key)
            if ent_key.startswith("Disease_"):
                stripped = self._normalize_term(ent_key[len("Disease_"):])
                self.disease_lookup[low] = ent_key
                self.disease_lookup[norm] = ent_key
                self.disease_lookup[stripped] = ent_key
            elif ent_key.startswith("Allergy_"):
                stripped = self._normalize_term(ent_key[len("Allergy_"):])
                self.allergy_lookup[low] = ent_key
                self.allergy_lookup[norm] = ent_key
                self.allergy_lookup[stripped] = ent_key
            elif ent_key.startswith("State_"):
                stripped = self._normalize_term(ent_key[len("State_"):])
                self.state_lookup[low] = ent_key
                self.state_lookup[norm] = ent_key
                self.state_lookup[stripped] = ent_key

        self.device = torch.device("cuda:0" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self.ckpt_path = self._find_checkpoint()
        self.trained_model = None
        self.neural_ready = False
        self.neural_status = "Not initialized"
        self.dgl_graph = None
        self.adj_csr = None
        self.entity_type = None
        self.sumgnn_entity2id = {}
        self.sumgnn_id2relation = {}
        self._init_neural_sumgnn()

    def _compute_index_signature(self):
        tracked = [
            os.path.join(self.processed_dir, "train.txt"),
            os.path.join(self.processed_dir, "valid.txt"),
            os.path.join(self.processed_dir, "test.txt"),
            os.path.join(self.processed_dir, "relations_2hop.txt"),
            os.path.join(self.processed_dir, "ddinter_combined_severity.csv"),
            os.path.join(self.phase3_dir, "drugbank_atc_mappings.csv"),
            os.path.join(self.sumgnn_dir, "data", "drugbank", "train.txt"),
        ]
        sig = ["v1.1"]
        for p in tracked:
            if os.path.exists(p):
                st = os.stat(p)
                sig.append((os.path.basename(p), st.st_size, int(st.st_mtime)))
        return tuple(sig)

    def _load_or_build_indices(self):
        cache_path = os.path.join(self.processed_dir, ".medai_kg_index_cache_v11.pkl")
        sig = self._compute_index_signature()
        if self.use_cache and os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    cached = pickle.load(f)
                if cached.get("signature") == sig:
                    self.conflict_index = cached["conflict_index"]
                    self.nodes_with_conflicts = cached["nodes_with_conflicts"]
                    self.kg_neighbors = cached["kg_neighbors"]
                    self.ddinter_severity = cached["ddinter_severity"]
                    self.drug_to_atc = cached["drug_to_atc"]
                    self.atc_to_drugs = cached["atc_to_drugs"]
                    for db_id, d_name in cached.get("extra_drug_names", {}).items():
                        self.name_to_drugbank[d_name.lower()] = db_id
                        self.drug_id_to_name[db_id] = d_name
                    return
            except Exception:
                pass

        self.conflict_index = {}
        self.nodes_with_conflicts = set()
        for split_name in ["train.txt", "valid.txt", "test.txt"]:
            sp_file = os.path.join(self.processed_dir, split_name)
            if os.path.exists(sp_file):
                with open(sp_file, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 3:
                            u, v, r = int(parts[0]), int(parts[1]), int(parts[2])
                            if r != 94:
                                self.conflict_index[(u, v)] = r
                                self.conflict_index[(v, u)] = r
                                self.nodes_with_conflicts.add(u)
                                self.nodes_with_conflicts.add(v)

        db_split_dir = os.path.join(self.sumgnn_dir, "data", "drugbank")
        for split_name in ["train.txt", "dev.txt", "valid.txt", "test.txt"]:
            sp_file = os.path.join(db_split_dir, split_name)
            if os.path.exists(sp_file):
                with open(sp_file, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 3:
                            u, v, r = int(float(parts[0])), int(float(parts[1])), int(float(parts[2]))
                            if 0 <= r < 86 and (u, v) not in self.conflict_index:
                                self.conflict_index[(u, v)] = r
                                self.conflict_index[(v, u)] = r
                                self.nodes_with_conflicts.add(u)
                                self.nodes_with_conflicts.add(v)

        self.kg_neighbors = defaultdict(dict)
        kg_file = os.path.join(self.processed_dir, "relations_2hop.txt")
        if os.path.exists(kg_file):
            with open(kg_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 3:
                        u, v, r = int(parts[0]), int(parts[1]), int(parts[2])
                        self.kg_neighbors[u][v] = r
                        self.kg_neighbors[v][u] = r

        self.ddinter_severity = {}
        ddinter_path = os.path.join(self.processed_dir, "ddinter_combined_severity.csv")
        if os.path.exists(ddinter_path):
            dd_df = pd.read_csv(ddinter_path, low_memory=False)
            col_a = dd_df["Drug_A"].astype(str).str.strip().str.lower().tolist()
            col_b = dd_df["Drug_B"].astype(str).str.strip().str.lower().tolist()
            col_l = dd_df["Level"].astype(str).str.strip().tolist()
            for da, db, lvl in zip(col_a, col_b, col_l):
                if da and db and lvl and lvl != "nan":
                    self.ddinter_severity[(da, db)] = lvl
                    self.ddinter_severity[(db, da)] = lvl

        self.drug_to_atc = defaultdict(set)
        self.atc_to_drugs = defaultdict(list)
        extra_drug_names = {}
        atc_path = os.path.join(self.phase3_dir, "drugbank_atc_mappings.csv")
        if os.path.exists(atc_path):
            atc_df = pd.read_csv(atc_path)
            raw_single = defaultdict(set)
            raw_combo = defaultdict(set)
            ids = atc_df["drugbank_id"].astype(str).str.strip().tolist()
            names = atc_df["drug_name"].astype(str).str.strip().tolist()
            codes = atc_df["atc_code"].astype(str).str.strip().tolist()
            cnames = atc_df["atc_class_name"].astype(str).str.strip().tolist()

            for db_id, d_name, atc_code, atc_name in zip(ids, names, codes, cnames):
                self.name_to_drugbank[d_name.lower()] = db_id
                self.drug_id_to_name[db_id] = d_name
                extra_drug_names[db_id] = d_name
                sub_code = atc_code[:5] if len(atc_code) >= 5 else atc_code
                low_cname = atc_name.lower()
                is_combo = any(kw in low_cname for kw in COMBINATION_ATC_KEYWORDS)
                if is_combo:
                    raw_combo[db_id].add((sub_code, atc_name))
                else:
                    raw_single[db_id].add((sub_code, atc_name))

            all_atc_ids = set(raw_single.keys()) | set(raw_combo.keys())
            seen_atc_entries = set()
            for db_id in all_atc_ids:
                chosen = raw_single[db_id] if raw_single[db_id] else raw_combo[db_id]
                d_name = self.drug_id_to_name.get(db_id, db_id)
                for sub_code, atc_name in chosen:
                    self.drug_to_atc[db_id].add((sub_code, atc_name))
                    dedup_key = (sub_code, db_id)
                    if dedup_key not in seen_atc_entries:
                        seen_atc_entries.add(dedup_key)
                        self.atc_to_drugs[sub_code].append({
                            "drugbank_id": db_id,
                            "drug_name": d_name,
                            "atc_class": atc_name
                        })

        if self.use_cache:
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump({
                        "signature": sig,
                        "conflict_index": self.conflict_index,
                        "nodes_with_conflicts": self.nodes_with_conflicts,
                        "kg_neighbors": self.kg_neighbors,
                        "ddinter_severity": self.ddinter_severity,
                        "drug_to_atc": self.drug_to_atc,
                        "atc_to_drugs": self.atc_to_drugs,
                        "extra_drug_names": extra_drug_names,
                    }, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                pass

    def _normalize_term(self, text):
        return re.sub(r"[^a-z0-9]+", " ", str(text).strip().lower()).strip()

    def _strip_salt_suffixes(self, text):
        tokens = self._normalize_term(text).split()
        while len(tokens) > 1 and tokens[-1] in SALT_SUFFIXES:
            tokens.pop()
        return " ".join(tokens)

    def _is_false_positive_allergy(self, drug_name, raw_name, target_allergy_node):
        low_d = str(drug_name).strip().lower()
        low_r = str(raw_name).strip().lower()
        if (low_d, target_allergy_node) in FALSE_POSITIVE_ALLERGY_PAIRS:
            return True
        if (low_r, target_allergy_node) in FALSE_POSITIVE_ALLERGY_PAIRS:
            return True
        return False

    def _get_specific_atc_classes(self, drugbank_id):
        all_classes = {c[0]: c[1] for c in self.drug_to_atc.get(drugbank_id, set())}
        specific = {
            code: name for code, name in all_classes.items()
            if name.strip().lower() not in GENERIC_ATC_NAMES and not code.startswith(("S01", "S02", "S03", "D06"))
        }
        if specific:
            return specific
        non_generic = {
            code: name for code, name in all_classes.items()
            if name.strip().lower() not in GENERIC_ATC_NAMES
        }
        return non_generic if non_generic else all_classes

    def _find_checkpoint(self):
        for fname in [
            "medai_sumgnn_86class_best.pth",
            "best_graph_classifier.pth",
            "medai_sumgnn_95class_best.pth"
        ]:
            candidate = os.path.join(self.checkpoints_dir, fname)
            if os.path.exists(candidate):
                return candidate
        return os.path.join(self.checkpoints_dir, "medai_sumgnn_86class_best.pth")

    def _init_neural_sumgnn(self):
        if not os.path.exists(self.ckpt_path):
            self.neural_status = "Checkpoint missing: " + self.ckpt_path
            return
        if not os.path.exists(self.sumgnn_dir):
            self.neural_status = "SumGNN directory missing: " + self.sumgnn_dir
            return

        orig_cwd = os.getcwd()
        try:
            os.environ["MPLBACKEND"] = "Agg"
            os.environ["DGLBACKEND"] = "pytorch"
            import dgl
            if self.sumgnn_dir not in sys.path:
                sys.path.insert(0, self.sumgnn_dir)
            os.chdir(self.sumgnn_dir)

            from utils.data_utils import process_files_ddi
            from utils.graph_utils import ssp_multigraph_to_dgl, incidence_matrix

            db_dir = os.path.join(self.sumgnn_dir, "data", "drugbank")
            valid_file = os.path.join(db_dir, "dev.txt")
            if not os.path.exists(valid_file):
                valid_file = os.path.join(db_dir, "valid.txt")

            raw_paths = {
                "train": os.path.join(db_dir, "train.txt"),
                "valid": valid_file,
                "test": os.path.join(db_dir, "test.txt"),
            }
            triple_file = os.path.join(db_dir, "relations_2hop.txt")
            ssp_graph, _, e2i, r2i, _, id2rel, _ = process_files_ddi(raw_paths, triple_file, None)

            self.dgl_graph = ssp_multigraph_to_dgl(ssp_graph)
            inc = incidence_matrix(ssp_graph)
            self.adj_csr = (inc + inc.T).tocsr()
            self.entity_type = np.loadtxt(os.path.join(db_dir, "entity.txt"))
            self.sumgnn_entity2id = {int(round(float(k))): int(round(float(v))) for k, v in e2i.items()}
            self.sumgnn_id2relation = {int(round(float(k))): int(round(float(v))) for k, v in id2rel.items()}

            model = torch.load(self.ckpt_path, map_location=self.device)
            model.eval()
            model.to(self.device)
            for mod in model.modules():
                if hasattr(mod, "params") and hasattr(mod.params, "device"):
                    mod.params.device = self.device
            if hasattr(model, "drugfeat") and isinstance(model.drugfeat, torch.Tensor):
                model.drugfeat = model.drugfeat.to(self.device)

            self.trained_model = model
            self.neural_ready = True
            self.neural_status = f"Active ({os.path.basename(self.ckpt_path)} on {self.device}, DGL {dgl.__version__})"
        except Exception as e:
            self.trained_model = None
            self.neural_ready = False
            self.neural_status = f"Fallback to KG index ({type(e).__name__}: {e})"
        finally:
            os.chdir(orig_cwd)

    def _map_to_sumgnn_node(self, proc_node_id):
        pid = int(round(float(proc_node_id)))
        if pid in self.sumgnn_entity2id:
            return int(self.sumgnn_entity2id[pid])
        if self.dgl_graph is not None and 0 <= pid < self.dgl_graph.num_nodes():
            return pid
        return None

    def _build_pair_subgraph(self, u_sg, v_sg, max_mid_nodes=60):
        import dgl

        u_sg = int(u_sg)
        v_sg = int(v_sg)

        u_h1 = set(int(x) for x in self.adj_csr[u_sg].indices.tolist()) - {u_sg, v_sg}
        v_h1 = set(int(x) for x in self.adj_csr[v_sg].indices.tolist()) - {u_sg, v_sg}
        common_1 = u_h1 & v_h1

        u_h2 = set()
        for nb in list(u_h1)[:120]:
            u_h2.update(int(x) for x in self.adj_csr[nb].indices.tolist())
        u_h2.difference_update({u_sg, v_sg})

        v_h2 = set()
        for nb in list(v_h1)[:120]:
            v_h2.update(int(x) for x in self.adj_csr[nb].indices.tolist())
        v_h2.difference_update({u_sg, v_sg})

        enclosing = (u_h1 | u_h2) & (v_h1 | v_h2)
        secondary = list(enclosing - common_1)
        mid_nodes = list(common_1) + secondary
        if len(mid_nodes) > max_mid_nodes:
            mid_nodes = mid_nodes[:max_mid_nodes]

        nodes = [u_sg, v_sg] + [int(n) for n in mid_nodes]
        n_labels = [[0, 1], [1, 0]]
        for n in mid_nodes:
            du = 1 if n in u_h1 else 2
            dv = 1 if n in v_h1 else 2
            n_labels.append([du, dv])
        n_labels = np.array(n_labels, dtype=np.int64)

        subgraph = self.dgl_graph.subgraph(nodes)
        subgraph.edata["type"] = self.dgl_graph.edata["type"][subgraph.edata[dgl.EID]]
        subgraph.ndata["idx"] = torch.LongTensor(np.array(nodes, dtype=np.int64))

        safe_types = np.array([
            int(self.entity_type[n]) if n < len(self.entity_type) else 0
            for n in nodes
        ], dtype=np.int64)
        subgraph.ndata["ntype"] = torch.LongTensor(safe_types)
        subgraph.ndata["mask"] = torch.LongTensor(np.where(safe_types == 1, 1, 0).astype(np.int64))

        n_nodes = subgraph.number_of_nodes()
        label_feats = np.zeros((n_nodes, 6), dtype=np.float32)
        label_feats[np.arange(n_nodes), np.clip(n_labels[:, 0], 0, 2)] = 1.0
        label_feats[np.arange(n_nodes), 3 + np.clip(n_labels[:, 1], 0, 2)] = 1.0
        subgraph.ndata["feat"] = torch.FloatTensor(label_feats)

        n_ids = np.zeros(n_nodes, dtype=np.float32)
        n_ids[0] = 1.0
        n_ids[1] = 2.0
        subgraph.ndata["id"] = torch.FloatTensor(n_ids)

        for src_r, dst_r in [(0, 1), (1, 0)]:
            if subgraph.has_edges_between(src_r, dst_r):
                eids = subgraph.edge_ids(src_r, dst_r, return_uv=True)[2]
                if len(eids) > 0:
                    subgraph.remove_edges(eids)

        return subgraph, len(mid_nodes)

    def _score_directed(self, u_sg, v_sg):
        subgraph, shared_count = self._build_pair_subgraph(u_sg, v_sg)
        if subgraph.number_of_edges() == 0:
            return None
        subgraph = subgraph.to(self.device)
        probs_accum = None
        with torch.no_grad():
            for seed in range(self.mc_passes):
                torch.manual_seed(42 + seed)
                logits = self.trained_model(subgraph)
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                probs_accum = probs if probs_accum is None else (probs_accum + probs)
        mean_probs = (probs_accum / float(self.mc_passes)).detach().cpu().numpy()
        return mean_probs, shared_count

    def predict_pair_sumgnn(self, proc_u, proc_v):
        if not self.neural_ready or self.trained_model is None:
            return None

        u_sg = self._map_to_sumgnn_node(proc_u)
        v_sg = self._map_to_sumgnn_node(proc_v)
        if u_sg is None or v_sg is None or u_sg == v_sg:
            return None

        if hasattr(self.trained_model, "drugfeat"):
            max_drug_idx = self.trained_model.drugfeat.shape[0]
            if u_sg >= max_drug_idx or v_sg >= max_drug_idx:
                return None

        try:
            a, b = (u_sg, v_sg) if u_sg <= v_sg else (v_sg, u_sg)
            res_ab = self._score_directed(a, b)
            res_ba = self._score_directed(b, a)
            if res_ab is None and res_ba is None:
                return None
            if res_ab is None:
                mean_probs, shared_count = res_ba
            elif res_ba is None:
                mean_probs, shared_count = res_ab
            else:
                if float(np.max(res_ab[0])) >= float(np.max(res_ba[0])):
                    mean_probs, shared_count = res_ab
                else:
                    mean_probs, shared_count = res_ba

            top_indices = np.argsort(mean_probs)[::-1][:3]

            def _map_rel(idx):
                return int(self.sumgnn_id2relation.get(int(idx), int(idx)))

            best_idx = int(top_indices[0])
            pred_class = _map_rel(best_idx)
            confidence = float(mean_probs[best_idx])
            top3 = [
                {
                    "class_id": _map_rel(int(i)),
                    "class_name": self.relation_meta.get(str(_map_rel(int(i))), {}).get("name", f"Class_{_map_rel(int(i))}"),
                    "probability": round(float(mean_probs[int(i)]), 4)
                }
                for i in top_indices
            ]
            return {
                "predicted_class_id": pred_class,
                "confidence": round(confidence, 4),
                "shared_2hop_nodes": shared_count,
                "top3_predictions": top3
            }
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def resolve_drug_id(self, identifier):
        clean = str(identifier).strip()
        low = clean.lower()
        stripped_salt = self._strip_salt_suffixes(clean)

        if clean.upper().startswith("DB") and clean.upper() in self.entity2id:
            db_id = clean.upper()
            return db_id, self.drug_id_to_name.get(db_id, db_id)

        for candidate in (low, stripped_salt):
            db_id = self.name_to_drugbank.get(candidate)
            if db_id:
                return db_id, self.drug_id_to_name.get(db_id, clean)

        for candidate in (low, stripped_salt):
            if candidate in COMMON_DRUG_ALIASES:
                alias_db, alias_generic = COMMON_DRUG_ALIASES[candidate]
                if alias_db in self.entity2id:
                    return alias_db, self.drug_id_to_name.get(alias_db, alias_generic.title())
                mapped = self.name_to_drugbank.get(alias_generic)
                if mapped:
                    return mapped, self.drug_id_to_name.get(mapped, alias_generic.title())
                return alias_db, alias_generic.title()

        return clean, clean

    def _ddinter_lookup(self, d1, d2):
        names1 = {
            d1["name"].strip().lower(),
            d1.get("raw_name", "").strip().lower(),
            self._strip_salt_suffixes(d1["name"]),
        }
        names2 = {
            d2["name"].strip().lower(),
            d2.get("raw_name", "").strip().lower(),
            self._strip_salt_suffixes(d2["name"]),
        }
        for nm in list(names1):
            if nm in COMMON_DRUG_ALIASES:
                names1.add(COMMON_DRUG_ALIASES[nm][1])
        for nm in list(names2):
            if nm in COMMON_DRUG_ALIASES:
                names2.add(COMMON_DRUG_ALIASES[nm][1])
        for n1 in names1:
            for n2 in names2:
                if n1 and n2 and (n1, n2) in self.ddinter_severity:
                    return self.ddinter_severity[(n1, n2)]
        return None

    def _check_redline_class_pair(self, d1, d2):
        atc1 = {c[0] for c in self.drug_to_atc.get(d1["drugbank_id"], set())}
        atc2 = {c[0] for c in self.drug_to_atc.get(d2["drugbank_id"], set())}
        n1 = self._strip_salt_suffixes(d1["name"])
        n2 = self._strip_salt_suffixes(d2["name"])

        is_pde5_1 = ("G04BE" in atc1) or (n1 in PDE5_INHIBITORS)
        is_pde5_2 = ("G04BE" in atc2) or (n2 in PDE5_INHIBITORS)
        is_nitrate_1 = ("C01DA" in atc1) or (n1 in ORGANIC_NITRATES)
        is_nitrate_2 = ("C01DA" in atc2) or (n2 in ORGANIC_NITRATES)

        if (is_pde5_1 and is_nitrate_2) or (is_pde5_2 and is_nitrate_1):
            return {
                "phase": "Phase 1A: Critical Contraindicated Drug Combination",
                "detection_source": "Clinical Red-Line ATC Contraindication Guard (PDE5 + Nitrate)",
                "entities": [d1["name"], d2["name"]],
                "class_id": 48,
                "class_name": "Lethal_Vasodilatory_Hypotension_Contraindication",
                "sumgnn_confidence": None,
                "sumgnn_top3": None,
                "severity": "Critical",
                "save_lock_required": True,
                "biological_pathway": f"{d1['name']} --[cGMP_NO_Vasodilation]--> [Pathway_Nitric_Oxide_cGMP] <--[linked_to]-- {d2['name']}",
                "doctor_clinical_reason": f"Strict Contraindication: Co-administration of {d1['name']} and {d2['name']} (PDE5 inhibitor + organic nitrate) causes profound, potentially fatal hypotension.",
                "patient_educational_info": f"Emergency Warning: Never combine {d1['name']} with {d2['name']}. Together they can cause a life-threatening drop in blood pressure."
            }
        return None

    def resolve_clinical_entity(self, category, term):
        raw = str(term).strip()
        if not raw:
            return ""
        if raw in self.entity2id:
            return raw

        low = raw.lower()
        norm = self._normalize_term(raw)
        if not norm:
            return ""

        if category == "Disease" and norm in DISEASE_SYNONYMS:
            mapped = DISEASE_SYNONYMS[norm]
            if mapped in self.entity2id:
                return mapped

        if category == "Allergy" and norm in ALLERGY_SYNONYMS:
            mapped = ALLERGY_SYNONYMS[norm]
            if mapped in self.entity2id:
                return mapped

        lookup = (
            self.disease_lookup if category == "Disease"
            else self.allergy_lookup if category == "Allergy"
            else self.state_lookup
        )
        if low in lookup:
            return lookup[low]
        if norm in lookup:
            return lookup[norm]

        candidates = []
        for k, target in lookup.items():
            if "obsolete" in target.lower():
                continue
            if norm in k or (len(k) >= 4 and k in norm):
                ent_id = self.entity2id.get(target)
                has_edges = 0 if ent_id in self.nodes_with_conflicts else 1
                word_match = 0 if re.search(r"" + re.escape(norm) + r"", k) else 1
                candidates.append((has_edges, word_match, len(target), target))

        if candidates:
            candidates.sort()
            return candidates[0][3]
        return raw

    def _clean_bridge_label(self, raw_name, tail_label=""):
        name = str(raw_name).strip()
        name = name.replace("Pathway_Disease_Disease_", "Pathway_Disease_")

        if name.startswith("Pathway_Disease_"):
            suffix = name[len("Pathway_Disease_"):]
            if tail_label.startswith("Disease_"):
                full_dis = tail_label[len("Disease_"):]
                if full_dis.lower().startswith(suffix.lower()):
                    return f"Pathway_Disease_{full_dis}"
            repaired = TRUNCATED_PATHWAY_REPAIRS.get(suffix.lower())
            if repaired:
                return f"Pathway_Disease_{repaired}"
            return name

        return name

    def _bridge_priority(self, name):
        low = name.lower()
        if name.startswith("Protein_") or name.startswith("Enzyme_") or "cyp" in low:
            return (0, len(name), name)
        if name.startswith("Class_"):
            return (1, len(name), name)
        if name.startswith("Pathway_") and not name.startswith("Pathway_Disease_"):
            return (2, len(name), name)
        if name.startswith("Pathway_Disease_"):
            return (3, len(name), name)
        if name.startswith("Disease_"):
            return (4, len(name), name)
        if not name.startswith("DB"):
            return (5, len(name), name)
        return (6, len(name), name)

    def _format_target_display(self, target_node):
        if target_node in STATE_DISPLAY_LABELS:
            return STATE_DISPLAY_LABELS[target_node]
        if target_node.startswith("Disease_"):
            return target_node[len("Disease_"):].replace("_", " ")
        if target_node.startswith("Allergy_"):
            return target_node[len("Allergy_"):].replace("_", " ") + " allergy"
        return target_node.replace("_", " ")

    def extract_2hop_pathway(self, u_id, v_id, head_label, tail_label):
        u_nbrs = self.kg_neighbors.get(u_id, {})
        v_nbrs = self.kg_neighbors.get(v_id, {})
        shared_nodes = set(u_nbrs.keys()).intersection(set(v_nbrs.keys()))
        if not shared_nodes:
            return f"{head_label} --[Direct Pharmacological Conflict]--> {tail_label}", None

        named_candidates = []
        for n in shared_nodes:
            raw_name = self.id2entity.get(str(n))
            if raw_name:
                cleaned = self._clean_bridge_label(raw_name, tail_label=tail_label)
                named_candidates.append((self._bridge_priority(cleaned), cleaned))

        if named_candidates:
            named_candidates.sort(key=lambda x: x[0])
            mid_name = named_candidates[0][1]
            return f"{head_label} --[interacts_via]--> [{mid_name}] <--[linked_to]-- {tail_label}", mid_name

        return f"{head_label} --[interacts_via]--> [Shared_Biomedical_Target_Hetionet] <--[linked_to]-- {tail_label}", None

    def _build_ddi_reason(self, rel_id, d1_name, d2_name, dd_sev, is_timing, req_spacing, bridge_name, meta):
        custom_desc = self.ddi_class_descriptions.get(str(rel_id))
        if custom_desc:
            return custom_desc.format(head=d1_name, tail=d2_name)

        if is_timing:
            return (
                f"Drug-Drug Absorption & Timing Conflict (Class {rel_id}, Severity: {dd_sev}): "
                f"Simultaneous administration of {d1_name} and {d2_name} alters gastrointestinal absorption or clearance. "
                f"Space doses by at least {req_spacing} hours."
            )

        if bridge_name and (bridge_name.startswith("Protein_") or "cyp" in bridge_name.lower()):
            target = bridge_name.replace("Protein_", "").replace("_", " ")
            return (
                f"Pharmacological Drug-Drug Interaction (Class {rel_id}, Severity: {dd_sev}): "
                f"Co-administration of {d1_name} and {d2_name} interacts via shared metabolic/target pathway ({target}), "
                f"altering systemic exposure or therapeutic safety."
            )

        tmpl = meta.get("default_template", "Pharmacological interaction between {head} and {tail}.")
        return tmpl.format(head=d1_name, tail=d2_name)

    def _safe_hour(self, val, default=8.0):
        try:
            return float(default if val is None else val)
        except Exception:
            return float(default)

    def evaluate_prescription(self, prescribed_drugs, patient_profile=None):
        if patient_profile is None:
            patient_profile = {}

        states = [
            self.resolve_clinical_entity("Physiology", st)
            for st in patient_profile.get("physiological_states", [])
            if str(st).strip()
        ]
        age = patient_profile.get("age")
        if age is not None:
            if age < 12 and "State_Pediatric" not in states:
                states.append("State_Pediatric")
            elif age >= 65 and "State_Geriatric" not in states:
                states.append("State_Geriatric")
        if patient_profile.get("is_pregnant") and "State_Pregnancy" not in states:
            states.append("State_Pregnancy")
        if (patient_profile.get("is_lactating") or patient_profile.get("is_breastfeeding")) and "State_Lactation" not in states:
            states.append("State_Lactation")

        resolved_drugs = []
        unresolved_drugs = []
        ddinter_fallback_drugs = []
        for item in prescribed_drugs:
            raw_id = item.get("drugbank_id") or item.get("name")
            db_id, d_name = self.resolve_drug_id(raw_id)
            in_graph = db_id in self.entity2id
            if not in_graph:
                unresolved_drugs.append(str(raw_id))
            resolved_drugs.append({
                "drugbank_id": db_id,
                "name": str(item.get("name", d_name)).strip(),
                "canonical_name": d_name,
                "raw_name": str(raw_id).strip(),
                "in_graph": in_graph,
                "hour": self._safe_hour(item.get("hour", 8))
            })

        alerts = []

        for d1, d2 in combinations(resolved_drugs, 2):
            if d1["drugbank_id"].lower() == d2["drugbank_id"].lower() or d1["name"].lower() == d2["name"].lower():
                alerts.append({
                    "phase": "Phase 1C: Duplicate Active Therapy",
                    "detection_source": "Prescription Duplication Guard",
                    "entities": [d1["name"], d2["name"]],
                    "class_id": 0,
                    "class_name": "Duplicate_Active_Ingredient_Risk",
                    "sumgnn_confidence": None,
                    "sumgnn_top3": None,
                    "severity": "High",
                    "save_lock_required": True,
                    "biological_pathway": f"{d1['name']} --[identical_active_ingredient]--> {d2['name']}",
                    "doctor_clinical_reason": f"Duplicate Therapy Detected: {d1['name']} appears multiple times in the same prescription, risking overdose toxicity.",
                    "patient_educational_info": f"Warning: {d1['name']} is listed twice on this prescription. Confirm dosing with your doctor before taking it."
                })
                continue

            redline_alert = self._check_redline_class_pair(d1, d2)
            if redline_alert is not None:
                alerts.append(redline_alert)
                continue

            dd_sev_lookup = self._ddinter_lookup(d1, d2)
            u = self.entity2id.get(d1["drugbank_id"])
            v = self.entity2id.get(d2["drugbank_id"])

            if u is None or v is None:
                if dd_sev_lookup is not None:
                    dd_sev = dd_sev_lookup if dd_sev_lookup.lower() != "unknown" else "Moderate - Monitor Closely"
                    should_lock = dd_sev.lower() not in ("minor", "low")
                    for d_item in (d1, d2):
                        if not d_item["in_graph"] and d_item["raw_name"] not in ddinter_fallback_drugs:
                            ddinter_fallback_drugs.append(d_item["raw_name"])
                    alerts.append({
                        "phase": "Phase 1A: Drug-to-Drug Interaction",
                        "detection_source": "DDInter Clinical Severity Database (Out-of-Graph Fallback)",
                        "entities": [d1["name"], d2["name"]],
                        "class_id": 48,
                        "class_name": "DDInter_Verified_Interaction",
                        "sumgnn_confidence": None,
                        "sumgnn_top3": None,
                        "severity": dd_sev,
                        "save_lock_required": should_lock,
                        "biological_pathway": f"{d1['name']} --[DDInter_Clinical_Interaction]--> {d2['name']}",
                        "doctor_clinical_reason": f"DDInter Verified Drug-Drug Interaction ({dd_sev}): Co-administration of {d1['name']} and {d2['name']} carries a documented clinical interaction risk.",
                        "patient_educational_info": f"Taking {d1['name']} together with {d2['name']} can cause a medication interaction ({dd_sev} risk). Consult your doctor before combining them."
                    })
                continue

            neural_pred = self.predict_pair_sumgnn(u, v)
            in_known_ddi = (u, v) in self.conflict_index and self.conflict_index[(u, v)] < 86

            rel_id = None
            source_label = None
            neural_conf = None
            neural_top3 = None

            if neural_pred and "predicted_class_id" in neural_pred:
                neural_conf = neural_pred["confidence"]
                neural_top3 = neural_pred["top3_predictions"]

            if in_known_ddi:
                known_rel = self.conflict_index[(u, v)]
                if neural_pred and "predicted_class_id" in neural_pred:
                    rel_id = neural_pred["predicted_class_id"] if neural_conf >= 0.50 else known_rel
                    source_label = "SumGNN Neural Model (86-Class) + Verified DrugBank/DDInter"
                else:
                    rel_id = known_rel
                    source_label = "Verified DrugBank/DDInter KG Index"
            elif dd_sev_lookup is not None:
                if neural_pred and "predicted_class_id" in neural_pred:
                    rel_id = neural_pred["predicted_class_id"]
                    source_label = "SumGNN Neural Model (86-Class) + DDInter Verified Pair"
                else:
                    rel_id = 0
                    source_label = "DDInter Clinical Severity Database"
            elif (
                neural_pred
                and "predicted_class_id" in neural_pred
                and neural_pred["confidence"] >= self.novel_ddi_threshold
                and neural_pred["shared_2hop_nodes"] > 0
            ):
                rel_id = neural_pred["predicted_class_id"]
                source_label = "SumGNN Neural Model (Novel AI Prediction)"

            if rel_id is not None:
                meta = self.relation_meta.get(str(rel_id), {})
                is_timing = meta.get("is_timing_conflict", False)
                req_spacing = meta.get("recommended_spacing_hours", 4)
                hour_diff = abs(d1["hour"] - d2["hour"])

                if dd_sev_lookup and dd_sev_lookup.lower() != "unknown":
                    dd_sev = dd_sev_lookup
                else:
                    dd_sev = "Moderate - Monitor Closely" if not is_timing else "Moderate"

                pathway_str, bridge_name = self.extract_2hop_pathway(u, v, d1["name"], d2["name"])

                if is_timing and hour_diff >= req_spacing:
                    alerts.append({
                        "phase": "Phase 1B: Dosage Timing Conflict (Resolved by Schedule)",
                        "detection_source": source_label,
                        "entities": [d1["name"], d2["name"]],
                        "class_id": rel_id,
                        "class_name": meta.get("name", f"Class_{rel_id}"),
                        "sumgnn_confidence": neural_conf,
                        "sumgnn_top3": neural_top3,
                        "severity": "Low (Safely Spaced)",
                        "save_lock_required": False,
                        "biological_pathway": pathway_str,
                        "doctor_clinical_reason": f"Absorption/timing interaction detected between {d1['name']} and {d2['name']}, but prescribed times are safely spaced by {hour_diff:.0f} hours (>= {req_spacing}h).",
                        "patient_educational_info": f"Take {d1['name']} and {d2['name']} at least {req_spacing} hours apart as scheduled so your body absorbs both medications properly."
                    })
                else:
                    doc_reason = self._build_ddi_reason(
                        rel_id, d1["name"], d2["name"], dd_sev, is_timing, req_spacing, bridge_name, meta
                    )
                    should_lock = dd_sev.lower() not in ("minor", "low")
                    alerts.append({
                        "phase": "Phase 1B: Dosage Timing & Absorption Conflict" if is_timing else "Phase 1A: Drug-to-Drug Interaction",
                        "detection_source": source_label,
                        "entities": [d1["name"], d2["name"]],
                        "class_id": rel_id,
                        "class_name": meta.get("name", f"Class_{rel_id}"),
                        "sumgnn_confidence": neural_conf,
                        "sumgnn_top3": neural_top3,
                        "severity": dd_sev,
                        "save_lock_required": should_lock,
                        "biological_pathway": pathway_str,
                        "doctor_clinical_reason": doc_reason,
                        "patient_educational_info": (
                            f"Do not take {d1['name']} and {d2['name']} at the exact same hour; separate them by at least {req_spacing} hours."
                            if is_timing else
                            f"Taking {d1['name']} together with {d2['name']} can cause a medication interaction ({dd_sev} risk). Consult your doctor before combining them."
                        )
                    })

        patient_disease_terms = [self._normalize_term(x) for x in patient_profile.get("diseases", []) if str(x).strip()]
        clinical_targets = (
            [("Disease", self.resolve_clinical_entity("Disease", dis)) for dis in patient_profile.get("diseases", []) if str(dis).strip()] +
            [("Allergy", self.resolve_clinical_entity("Allergy", alg)) for alg in patient_profile.get("allergies", []) if str(alg).strip()] +
            [("Physiology", st) for st in states if st]
        )

        for d in resolved_drugs:
            u = self.entity2id.get(d["drugbank_id"])
            for category, target_node in clinical_targets:
                if not target_node:
                    continue
                if category == "Allergy" and self._is_false_positive_allergy(d["canonical_name"], d["name"], target_node):
                    continue
                v = self.entity2id.get(target_node)
                target_display = self._format_target_display(target_node)

                if u is not None and v is not None and (u, v) in self.conflict_index:
                    rel_id = self.conflict_index[(u, v)]
                    meta = self.relation_meta.get(str(rel_id), {})
                    pathway_str, _ = self.extract_2hop_pathway(u, v, d["name"], target_node)
                    specific_reason = (
                        self.specific_explanations.get(f"{u}_{v}_{rel_id}") or
                        self.specific_explanations.get(f"{v}_{u}_{rel_id}") or
                        meta.get("default_template", "{head} conflicts with {tail}.").format(head=d["name"], tail=target_display)
                    )

                    if target_node == "State_Pediatric" and specific_reason.startswith("PrimeKG Clinical Contraindication:"):
                        norm_reason = self._normalize_term(specific_reason)
                        if not any(dt and dt in norm_reason for dt in patient_disease_terms):
                            continue

                    if target_node == "State_Geriatric" and "Propionic acid derivatives" in specific_reason:
                        low_drug = d["canonical_name"].lower()
                        if low_drug in GERIATRIC_EXPLANATION_OVERRIDES:
                            specific_reason, pathway_str = GERIATRIC_EXPLANATION_OVERRIDES[low_drug]

                    is_critical = rel_id in (86, 88, 90, 91, 93)
                    alerts.append({
                        "phase": meta.get("phase", f"Phase 2/3: {category} Conflict"),
                        "detection_source": "Symbolic Clinical Knowledge Graph (PrimeKG / Allergy / FDA Rules)",
                        "entities": [d["name"], target_node],
                        "class_id": rel_id,
                        "class_name": meta.get("name", f"Class_{rel_id}"),
                        "severity": "Critical" if is_critical else "High",
                        "save_lock_required": True,
                        "biological_pathway": pathway_str,
                        "doctor_clinical_reason": specific_reason,
                        "patient_educational_info": f"Warning: {d['name']} is not recommended for {target_display}. {specific_reason}"
                    })
                elif category == "Allergy":
                    norm_allergy = self._normalize_term(target_node.replace("Allergy_", ""))
                    drug_atc_names = " ".join(c[1].lower() for c in self.drug_to_atc.get(d["drugbank_id"], set()))
                    drug_name_set = {d["name"].lower(), d["raw_name"].lower(), d["canonical_name"].lower()}
                    allergy_tokens = [tok for tok in norm_allergy.split() if len(tok) >= 4]
                    matched = any(
                        tok in nm or tok in drug_atc_names
                        for tok in allergy_tokens
                        for nm in drug_name_set
                    )
                    if matched:
                        alerts.append({
                            "phase": "Phase 3A: Drug Allergy & Cross-Reactivity",
                            "detection_source": "ATC Pharmacological Class Cross-Reactivity Guard",
                            "entities": [d["name"], target_node],
                            "class_id": 89,
                            "class_name": "Cross_Reactivity_Allergy_Risk",
                            "severity": "Critical",
                            "save_lock_required": True,
                            "biological_pathway": f"{d['name']} --[belongs_to_atc]--> [{drug_atc_names or d['name']}] --[matches]--> {target_node}",
                            "doctor_clinical_reason": f"{d['name']} matches patient allergy profile ({target_display}) via active ingredient or ATC pharmacological class.",
                            "patient_educational_info": f"Warning: Do not take {d['name']} because it may trigger your {target_display}."
                        })

        locked = any(a["save_lock_required"] for a in alerts)
        return {
            "engine_mode": "Hybrid Neuro-Symbolic (SumGNN + Clinical KG)",
            "engine_version": "1.1.0",
            "neural_model_status": self.neural_status,
            "unresolved_drugs": unresolved_drugs,
            "ddinter_fallback_drugs": ddinter_fallback_drugs,
            "total_conflicts_detected": len(alerts),
            "prescription_save_locked": locked,
            "alerts": alerts
        }

    def verify_pharmacist_alternative(self, original_drug, suggested_alternative, co_prescribed_drugs=None, patient_profile=None):
        orig_id, orig_name = self.resolve_drug_id(original_drug)
        alt_id, alt_name = self.resolve_drug_id(suggested_alternative)

        orig_classes = self._get_specific_atc_classes(orig_id)
        alt_classes = self._get_specific_atc_classes(alt_id)
        shared_atc = set(orig_classes.keys()).intersection(set(alt_classes.keys()))
        same_therapeutic_class = (orig_id == alt_id) or (len(shared_atc) > 0)

        co_list = []
        if co_prescribed_drugs:
            for cd in co_prescribed_drugs:
                c_id, c_name = self.resolve_drug_id(cd.get("drugbank_id") or cd.get("name"))
                if c_id != orig_id:
                    co_list.append({"drugbank_id": c_id, "name": c_name, "hour": self._safe_hour(cd.get("hour", 12))})

        test_rx = [{"drugbank_id": alt_id, "name": alt_name, "hour": 8}] + co_list
        safety_eval = self.evaluate_prescription(test_rx, patient_profile)
        is_safe_for_patient = not safety_eval["prescription_save_locked"]

        safe_generics = []
        seen_ids = {orig_id, alt_id}
        for atc_code in orig_classes.keys():
            for cand in self.atc_to_drugs.get(atc_code, []):
                cid = cand["drugbank_id"]
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    cand_rx = [{"drugbank_id": cid, "name": cand["drug_name"], "hour": 8}] + co_list
                    cand_eval = self.evaluate_prescription(cand_rx, patient_profile)
                    if not cand_eval["prescription_save_locked"]:
                        safe_generics.append({
                            "drugbank_id": cid,
                            "drug_name": cand["drug_name"],
                            "therapeutic_class": cand["atc_class"]
                        })
                    if len(safe_generics) >= 5:
                        break
            if len(safe_generics) >= 5:
                break

        if same_therapeutic_class and is_safe_for_patient:
            verdict = "Safe to take"
            reason = f"{alt_name} belongs to the same therapeutic class ({', '.join(orig_classes[k] for k in shared_atc) or 'Verified Equivalent'}) as {orig_name} and has zero conflicts with your medical history or current medications."
        elif not same_therapeutic_class and is_safe_for_patient:
            verdict = "Not recommended (Different Active Class)"
            reason = f"{alt_name} does not share the same ATC therapeutic subgroup as the prescribed {orig_name}. Consult your prescribing doctor before switching."
        else:
            verdict = "Not recommended (Safety Conflict Detected)"
            conflict_reasons = "; ".join(a["doctor_clinical_reason"] for a in safety_eval["alerts"])
            reason = f"{alt_name} conflicts with your medical history or co-prescribed medications: {conflict_reasons}"

        return {
            "original_prescribed_drug": {"drugbank_id": orig_id, "name": orig_name},
            "pharmacist_suggested_drug": {"drugbank_id": alt_id, "name": alt_name},
            "same_therapeutic_ingredient_class": same_therapeutic_class,
            "safe_with_patient_history": is_safe_for_patient,
            "final_verdict": verdict,
            "detailed_reason": reason,
            "detected_conflicts": safety_eval["alerts"],
            "recommended_safe_generic_substitutes": safe_generics
        }
