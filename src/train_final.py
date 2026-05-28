import pandas as pd
import numpy as np
import re
from pathlib import Path
from fuzzywuzzy import process, fuzz
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
import xgboost as xgb
from scipy.sparse import hstack, csr_matrix
import joblib
from transformers import AutoTokenizer, AutoModel
import torch
from tqdm import tqdm
import optuna
from optuna.samplers import TPESampler
import warnings
import os

warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def preprocess_speaker_names(df):
    """
    Fuzzy matching as PREPROCESSING step (deterministic, no labels used)
    This does NOT cause leakage!
    """
    print("\nPREPROCESSING] fuzzy matching speaker names (one-time)...")
    
    # normalize
    def normalize_name(name):
        if pd.isna(name):
            return ""
        name = str(name).lower()
        name = re.sub(r'[^a-z\s]', ' ', name)  
        name = re.sub(r'\s+', ' ', name)
        return name.strip()
    
    df['name_norm'] = df['speaker_name'].apply(normalize_name)
    
    # get unique names
    all_names = df['name_norm'].unique().tolist()
    print(f"  unique names before fuzzy: {len(all_names)}")
    
    # fuzzy match 
    name_mapping = {}
    for name in tqdm(all_names, desc="  fuzzy matching"):
        if not name:
            name_mapping[name] = name
            continue
        
        matches = process.extract(name, all_names, scorer=fuzz.token_sort_ratio, limit=5)
        # find best match with score >= 85
        for match, score in matches:
            if score >= 85 and match != name:
                name_mapping[name] = match
                break
        else:
            name_mapping[name] = name
    
    # apply mapping
    df['name_final'] = df['name_norm'].map(name_mapping)
    
    print(f"unique names after fuzzy: {df['name_final'].nunique()}")
    print("fuzzy matching done!\n")
    
    return df, name_mapping

class FeatureEngineer:
    """
    Feature engineering with optimized speaker name processing
    
    name_final: PRE-COMPUTED in preprocessing (no leakage!)
    name_freq, name_truth_rate: LEARNED per fold (avoid leakage!)
    """
    
    def __init__(self):
        # job stuff
        self.abbrev_map = {
            "rep": "representative",
            "reps": "representative",
            "sen": "senator",
            "gov": "governor",
            "u s": "us",
            "sec": "secretary",
            "dept": "department",
            "assoc": "associate",
            "asst": "assistant",
            "mgr": "manager",
            "dir": "director",
            "dist": "district",
            "co ": "county "
        }
        self.job_columns = None
        
        # speaker name (freq + truth rate learned per fold)
        self.name_freq = {}
        self.name_truth_rate = {}
        
        # affiliation
        self.affiliation_columns = None
        
        # state
        self.state_columns = None
        
        # subject
        self.subject_truth_rates = {}
        self.subject_global_mean = None
        
        # context
        self.context_columns = None
        
        self.is_fitted = False
    

    def normalize_job(self, s):
        if pd.isna(s):
            return None
        s = str(s).lower()
        s = re.sub(r'[^\w\s]', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()
        if not s:
            return None
        return s
    
    def canonicalize_job(self, s):
        if not s:
            return None
        for k, v in self.abbrev_map.items():
            s = re.sub(r'\b' + re.escape(k) + r'\b', v, s)
        return s
    
    def group_job_keywords(self, s):
        if not s:
            return "missing"
        
        groups = { 
            "elected_official_federal": [ 
                #Federal representatives 
                "us ", "us representative", "us congressman", "us house member", 
                "member of the us house", "house of representative", "congressional representative", 
                "congressman", "congresswoman",
                # Senate
                "senator", "senate democratic leader", "senate majority", "senate minority", 
                "member of congress", 
                # Cabinet & High-level 
                "secretary of defense", "secretary of state", "secretary of labor", 
                "secretary of homeland security", "secretary of housing", "secretary of energy", 
                "secretary of commerce", "treasury secretary", "defense secretary", 
                "health and human service secretary", "surgeon general", 
                "chair of the council of economic adviser", 
                "chairman of the council of economic adviser", 
                # White House 
                "white house press secretary", "white house aide" ],
            "elected_official_state_and_local": [ 
                "state representative", "state senator", "state assembly", "representative from ", 
                "state house", "state legislator", "assemblyman", "assemblywoman", "state delegate", 
                "delegate", "ohio treasurer", "state treasurer", "state comptroller", "state auditor",
                "ohio auditor", "speaker of the house", "house majority leader", "house minority leader",
                "house finance chairman", "governor", "lieutenant governor", "texas house member",
                "oregon house member", "florida house", "california senate leader",
                "georgia house of representative", "n c house of representative", "house member", 
                #local 
                "mayor", "council member", "councilman", "councilwoman", "alderman", "county executive",
                "city council", "metro councilor", "milwaukee common council", "school board member", 
                "superintendent", "county commissioner", "county board", "board of supervisor", 
                "county clerk", "county prosecutor", "county sheriff", "county property appraiser",
                "county tax assessor", "police chief", "chief of police", "fire chief" ],
            "candidate": [ 
                # Party leadership 
                "chairman republican national committee", "chairman democratic national committee",
                "democratic national committee chairman", "republican national committee",
                "chairman republican party", "chairman democratic party", "republican party chairman",
                "democratic party chairman", "party chair", "party chairwoman", 
                # Strategists & campaigners 
                "republican strategist", "democratic strategist", "political strategist",
                "campaign manager", "political adviser", "political action committee", 
                # Candidates 
                "candidate", "nominee", "running for" ], 
            "media_and_entertainment": [ 
                "reporter", "journalist", "anchor", "editor", "correspondent", "writer", "blogger", 
                "commentator", "columnist", "pundit", "radio", "tv", "host", "talk show", "broadcaster",
                "cnn", "fox", "news", "msnbc", "nbc", "cbs", "abc", "author", "publication", 
                "website", "blog", "editorial cartoonist", "politico", "daily kos", "reporting", 
                "newspaper", "media",
                # entert
                "actor", "actress", "comedian", "musician", "artist", "rapper", "filmmaker", "band",
                "singer", "songwriter", "announcer", "tennis player", "baseball", "football", 
                "running back", "quarterback", "pitcher", "relief pitcher", "third baseman", 
                "olympic medalist" ], 
            "business": [ 
                "ceo", "founder", "owner", "president","cfo", "co owner", "entrepreneur",
                "businessman", "businesswoman", "developer", "executive", "investor",
                "venture capitalist", "investment manager", "financier", "analyst",
                "financial adviser", "financial planner", "marketing", "chief marketing officer",
                "spokesman", "spokesperson", "managing partner", "restaurateur", "restauranteur", 
                "banker", "contractor", "salesman" ],
            "professional_other": [ 
                "pharmacist", "physician", "doctor", "surgeon", "pediatrician", "psychiatrist", 
                "nurse", "dentist", "engineer", "scientist", "physicist", "geologist", "consultant", 
                "accountant", "cpa", "advisor", "specialist", "pastor", "bishop", "religious broadcaster",
                "police officer", "correctional officer", "sheriff deputy", "farmer", "rancher",
                "cattle raiser", "mechanic", "installer", "operator", "massage therapist",
                "career counselor", "information technology", "computer system", "landscape designer",
                "social worker", 
                # legal 
                "lawyer", "attorney", "judge", "solicitor", "counsel", "justice", "legal analyst", 
                "public defender", "district attorney", "us attorney" ] }

        # groups = {
        #     "elected_official_federal": [
        #         "us ", "us representative", "congressman", "congresswoman",
        #         "senator", "senate", "member of congress",
        #         "secretary of defense", "secretary of state", "secretary of labor",
        #         "white house"
        #     ],
        #     "elected_official_state_and_local": [
        #         "state representative", "state senator", "state assembly",
        #         "governor", "lieutenant governor", "mayor",
        #         "council member", "county commissioner"
        #     ],
        #     "candidate": [
        #         "chairman republican", "chairman democratic",
        #         "party chair", "campaign manager",
        #         "candidate", "nominee", "running for"
        #     ],
        #     "media_and_entertainment": [
        #         "reporter", "journalist", "anchor", "columnist",
        #         "host", "broadcaster", "cnn", "fox", "news",
        #         "actor", "actress", "comedian", "musician"
        #     ],
        #     "business": [
        #         "ceo", "founder", "owner", "president", "cfo",
        #         "entrepreneur", "businessman", "executive", "banker"
        #     ],
        #     "professional": [
        #         "lawyer", "attorney", "judge", "counsel",
        #         "doctor", "physician", "professor", "engineer", "scientist"
        #     ]
        # }
        
        for group in ["elected_official_federal", "elected_official_state_and_local", 
                      "candidate", "media_and_entertainment", "business", "professional_other"]:
            for keyword in groups[group]:
                if keyword in s:
                    return group
        
        return "other"
    
    def process_job(self, title):
        if pd.isna(title):
            return "missing"
        norm = self.normalize_job(title)
        if not norm:
            return "missing"
        canon = self.canonicalize_job(norm)
        if not canon:
            return "missing"
        group = self.group_job_keywords(canon)
        return group
    

    def group_affiliation(self, aff):
        if not aff or pd.isna(aff):
            return "none"
        
        aff_lower = str(aff).lower().strip()
        
        if aff_lower in ["republican", "democrat", "none"]:
            return aff_lower
        elif "organization" in aff_lower:
            return "organization"
        elif any(x in aff_lower for x in ["journalist", "columnist", "newsmaker", "talk-show-host"]):
            return "media"
        elif "activist" in aff_lower or "tea-party" in aff_lower:
            return "activist"
        else:
            return "other"
    

    def compute_name_features(self, df, target):
        """
        Compute frequency + truth rate from training data
        This is where leakage is prevented!
        """
        # frequency: count per speaker
        counts = df['name_final'].value_counts()
        self.name_freq = counts.to_dict()
        
        # truth rate: historical accuracy per speaker
        for name in df['name_final'].unique():
            if name and name != "":
                mask = df['name_final'] == name
                truth_rate = target[mask].mean() if mask.sum() > 0 else 0.5
                self.name_truth_rate[name] = truth_rate
    
    def encode_name(self, df):
        """Encode with learned freq + truth rate"""
        freq = df['name_final'].map(self.name_freq).fillna(1)
        truth = df['name_final'].map(self.name_truth_rate).fillna(0.5)
        return freq, truth
    

    def clean_state(self, state):
        if pd.isna(state):
            return 'missing'
        state = str(state).lower().strip()
        state_map = {
            'tex.': 'texas', 'tex': 'texas',
            'calif.': 'california', 'calif': 'california',
            'fla.': 'florida', 'fla': 'florida',
            'n.y.': 'new york', 'ny': 'new york'
        }
        state = state_map.get(state, state)
        return state if state else 'missing'

    def compute_subject_rates(self, df, target):
        # convert target to a positional array to avoid index mismatch
        target_arr = np.asarray(target)
        self.subject_global_mean = target_arr.mean()

        all_subjects = []
        # enumerate over rows so `pos` matches position in `target_arr`
        for pos, (_, row) in enumerate(df.iterrows()):
            subjects_str = str(row['subjects']) if pd.notna(row['subjects']) else ''
            subjects = [s.strip() for s in subjects_str.split('$') if s.strip()]
            for subj in subjects:
                all_subjects.append({'subject': subj, 'label': target_arr[pos]})

        if all_subjects:
            subj_df = pd.DataFrame(all_subjects)
            rates = subj_df.groupby('subject')['label'].mean()
            self.subject_truth_rates = rates.to_dict()
    
    def encode_subjects(self, df):
        def get_avg_rate(subjects_str):
            if pd.isna(subjects_str):
                return self.subject_global_mean
            
            subjects = [s.strip() for s in str(subjects_str).split('$') if s.strip()]
            if subjects:
                rates = [self.subject_truth_rates.get(s, self.subject_global_mean) for s in subjects]
                return np.mean(rates)
            return self.subject_global_mean
        
        return df['subjects'].apply(get_avg_rate)

    def categorize_context(self, context_text):
        if not context_text or str(context_text).strip() == '' or str(context_text).lower() == 'nan':
            return 'missing'
    
        context_text = str(context_text).lower().strip()
        
        # 1. TV NEWS SHOWS 
        tv_news_keywords = [
            'fox news', 'cnn', 'msnbc', 'nbc', 'cbs', 'abc', 'pbs', 
            'c-span', 'meet the press', 'face the nation', 'this week',
            'morning joe', 'hardball', 'hannity', 'o\'reilly', "o'reilly",
            'rachel maddow', 'anderson cooper', 'wolf blitzer', 'situation room',
            'state of the union', 'crossfire', 'the five', 'fox & friends',
            'fox and friends', 'today show', 'good morning america',
            'news sunday', 'news channel', 'broadcast of'
        ]
        for kw in tv_news_keywords:
            if kw in context_text:
                return 'tv_news'
        
        # 2. TV ENTERTAINMENT / TALK SHOWS
        tv_entertainment = [
            'daily show', 'colbert', 'real time', 'bill maher', 'hbo',
            'tonight show', 'late night', 'late show', 'jimmy', 'letterman',
            'the view', 'ellen', 'comedy central', 'snl', 'saturday night'
        ]
        for kw in tv_entertainment:
            if kw in context_text:
                return 'tv_entertainment'
        
        # 3. DEBATES
        if 'debate' in context_text:
            return 'debate'
        
        # 4. CAMPAIGN MATERIALS
        campaign_keywords = [
            'campaign ad', 'campaign commercial', 'campaign flyer', 
            'campaign mail', 'campaign video', 'campaign website',
            'campaign brochure', 'campaign speech', 'campaign event',
            'campaign rally', 'campaign press', 'campaign email',
            'campaign appearance', 'political ad', 'tv ad', 'television ad',
            'attack ad', 'mailer', 'flier', 'flyer'
        ]
        for kw in campaign_keywords:
            if kw in context_text:
                return 'campaign'
        
        # 5. OFFICIAL / LEGISLATIVE
        official_keywords = [
            'floor speech', 'floor remarks', 'floor debate',
            'house floor', 'senate floor', 'congressional',
            'committee hearing', 'subcommittee', 'testimony',
            'legislative', 'legislature', 'general assembly',
            'city council', 'county commission', 'board of'
        ]
        for kw in official_keywords:
            if kw in context_text:
                return 'official'
        
        # 6. SPEECHES / ADDRESSES
        speech_keywords = [
            'speech', 'address', 'remarks', 'keynote',
            'state of the state', 'state of the union',
            'convention', 'commencement'
        ]
        for kw in speech_keywords:
            if kw in context_text:
                return 'speech'
        
        # 7. PRESS
        press_keywords = [
            'press release', 'press conference', 'news conference',
            'press statement', 'press briefing', 'news release',
            'press call', 'press event'
        ]
        for kw in press_keywords:
            if kw in context_text:
                return 'press'
        
        # 8. SOCIAL MEDIA
        social_keywords = [
            'tweet', 'twitter', 'facebook', 'instagram',
            'social media', 'meme', 'viral', 'post on'
        ]
        for kw in social_keywords:
            if kw in context_text:
                return 'social_media'
        
        # 9. INTERVIEWS (generic - after TV-specific)
        if 'interview' in context_text:
            return 'interview'
        
        # 10. WRITTEN
        written_keywords = [
            'article', 'op-ed', 'oped', 'column', 'blog',
            'book', 'letter', 'editorial', 'newspaper',
            'news article', 'medium post', 'opinion piece'
        ]
        for kw in written_keywords:
            if kw in context_text:
                return 'written'
        
        # 11. EMAIL
        if 'email' in context_text or 'e-mail' in context_text:
            return 'email'
        
        # 12. EVENTS
        event_keywords = [
            'rally', 'summit', 'forum', 'town hall', 'townhall',
            'meeting', 'conference', 'event', 'gathering',
            'fundraiser', 'breakfast', 'luncheon', 'dinner'
        ]
        for kw in event_keywords:
            if kw in context_text:
                return 'event'
        
        # 13. RADIO
        if 'radio' in context_text:
            return 'radio'
        
        # 14. WEBSITE
        if 'website' in context_text or 'web site' in context_text or 'web post' in context_text:
            return 'website'
        
        # 15. Check if it's just a location (low info)
        # Pattern: "City, State" or "City, State."
        if re.match(r'^[A-Za-z\s]+,\s*[A-Za-z\.]+\.?$', context_text.strip()):
            return 'location_only'
        
        return 'other'
    

    
    def fit(self, df, target, verbose=True):
        # 1. jobs
        df['job_group'] = df['speaker_job'].apply(self.process_job)
        job_dummies = pd.get_dummies(df['job_group'], prefix='job')
        self.job_columns = job_dummies.columns.tolist()
        
        # 2. affiliations
        df['aff_group'] = df['speaker_affiliation'].apply(self.group_affiliation)
        aff_dummies = pd.get_dummies(df['aff_group'], prefix='aff')
        self.affiliation_columns = aff_dummies.columns.tolist()
        
        # 3. speaker names (freq + truth rate from training only!)
        self.compute_name_features(df, target)
        
        # 4. states
        df['state_clean'] = df['speaker_state'].apply(self.clean_state)
        state_dummies = pd.get_dummies(df['state_clean'], prefix='state')
        self.state_columns = state_dummies.columns.tolist()
        
        # 5. subjects
        self.compute_subject_rates(df, target)
        
        # 6. context
        df['context_type'] = df['statement_context'].apply(self.categorize_context)
        context_dummies = pd.get_dummies(df['context_type'], prefix='context_text')
        self.context_columns = context_dummies.columns.tolist()
        
        self.is_fitted = True
    
    def transform(self, df, bert_embeddings, verbose=False):
        if not self.is_fitted:
            raise ValueError("must call fit() first!")
        
        if bert_embeddings is None:
            raise ValueError("bert_embeddings required!")
        
        features_list = []
        feature_names = []
        
        # 1. text statistics
        text_stats = pd.DataFrame(index=df.index)
        text_stats['word_count'] = df['statement'].fillna('').str.split().str.len()
        text_stats['number_count'] = df['statement'].fillna('').apply(
            lambda x: len(re.findall(r'\d+', str(x)))
        )
        text_stats['has_percentage'] = df['statement'].fillna('').str.contains('%').astype(int)
        text_stats['has_dollar'] = df['statement'].fillna('').str.contains(r'\$').astype(int)
        text_stats = text_stats.fillna(0)
        
        features_list.append(csr_matrix(text_stats.values))
        feature_names.extend(['word_count', 'number_count', 'has_percentage', 'has_dollar'])
        
        # 2. speaker name (freq + truth rate)
        name_freq, name_truth = self.encode_name(df)
        features_list.append(csr_matrix(name_freq.values.reshape(-1, 1)))
        features_list.append(csr_matrix(name_truth.values.reshape(-1, 1)))
        feature_names.extend(['name_frequency', 'name_truth_rate'])
        
        # 3. subject truth rate
        subject_rate = self.encode_subjects(df)
        features_list.append(csr_matrix(subject_rate.values.reshape(-1, 1)))
        feature_names.append('subject_truth_rate')
        
        # 4. job (one-hot)
        df['job_group'] = df['speaker_job'].apply(self.process_job)
        job_dummies = pd.get_dummies(df['job_group'], prefix='job')
        job_dummies = job_dummies.reindex(columns=self.job_columns, fill_value=0)
        features_list.append(csr_matrix(job_dummies.values.astype(np.float64)))
        feature_names.extend(self.job_columns)
        
        # 5. affiliation (one-hot)
        df['aff_group'] = df['speaker_affiliation'].apply(self.group_affiliation)
        aff_dummies = pd.get_dummies(df['aff_group'], prefix='aff')
        aff_dummies = aff_dummies.reindex(columns=self.affiliation_columns, fill_value=0)
        features_list.append(csr_matrix(aff_dummies.values.astype(np.float64)))
        feature_names.extend(self.affiliation_columns)
        
        # 6. state (one-hot)
        df['state_clean'] = df['speaker_state'].apply(self.clean_state)
        state_dummies = pd.get_dummies(df['state_clean'], prefix='state')
        state_dummies = state_dummies.reindex(columns=self.state_columns, fill_value=0)
        features_list.append(csr_matrix(state_dummies.values.astype(np.float64)))
        feature_names.extend(self.state_columns)
        
        # 7. context (one-hot)
        df['context_type'] = df['statement_context'].apply(self.categorize_context)
        context_dummies = pd.get_dummies(df['context_type'], prefix='context_text')
        context_dummies = context_dummies.reindex(columns=self.context_columns, fill_value=0)
        features_list.append(csr_matrix(context_dummies.values.astype(np.float64)))
        feature_names.extend(self.context_columns)
        
        # 8. BERT embeddings (768)
        if bert_embeddings.shape[0] != len(df):
            raise ValueError(f"BERT shape mismatch: expected {len(df)}, got {bert_embeddings.shape[0]}")
        
        features_list.append(csr_matrix(bert_embeddings))
        bert_names = [f'bert_{i}' for i in range(bert_embeddings.shape[1])]
        feature_names.extend(bert_names)
        
        # combine all
        X = hstack(features_list)
        
        return X, feature_names


def extract_bert(statements, cache_path=None):
    """Extract BERT embeddings (preprocessing step)"""
    if cache_path and cache_path.exists():
        print(f"BERT] loading cached from {cache_path}")
        embeddings = np.load(cache_path)
        print(f"  loaded: {embeddings.shape}\n")
        return embeddings
    
    print("BERT] extracting embeddings...")
    
    model_name = 'roberta-base'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"  device: {device}")
    
    embeddings = []
    batch_size = 32
    
    with torch.no_grad():
        for i in tqdm(range(0, len(statements), batch_size), desc="  batches"):
            batch = statements[i:i+batch_size]
            
            inputs = tokenizer(batch, return_tensors='pt', truncation=True, 
                             max_length=512, padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            cls = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls)
    
    all_embeddings = np.vstack(embeddings)
    print(f"  extracted: {all_embeddings.shape}")
    
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, all_embeddings)
        print(f"  cached to {cache_path}\n")
    
    return all_embeddings


def optuna_objective(trial, df, y, bert_embeddings, n_folds=5):
    """Optuna objective with Pure CV"""
    params = {
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 2.0),
        'gamma': trial.suggest_float('gamma', 0.0, 1.0),
        'scale_pos_weight': sum(y == 0) / sum(y == 1),
        'random_state': 42,
        'eval_metric': 'logloss'
    }
    
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_scores = []
    
    for train_idx, val_idx in cv.split(df, y):
        # fit feature engineer on train only
        fe = FeatureEngineer()
        fe.fit(df.iloc[train_idx], y[train_idx], verbose=False)
        
        # transform
        X_train, _ = fe.transform(df.iloc[train_idx], bert_embeddings[train_idx], verbose=False)
        X_val, _ = fe.transform(df.iloc[val_idx], bert_embeddings[val_idx], verbose=False)
        
        # train
        model = xgb.XGBClassifier(**params, n_jobs=-2)
        model.fit(X_train, y[train_idx], verbose=False)
        
        # evaluate
        y_pred = model.predict(X_val)
        f1 = f1_score(y[val_idx], y_pred)
        fold_scores.append(f1)
    
    return np.mean(fold_scores)


def train(dataset_path, output_dir='models', n_trials=15, n_folds=5):
    """
    Training with Pure CV + Optuna + Optimized preprocessing
    """
    print("="*80)
    print(" "*20 + "TRAINING - BERT + OPTUNA + PURE CV")
    print("="*80)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. load
    print("\n[1/6] loading data...")
    df = pd.read_csv(dataset_path)
    print(f"  loaded {len(df)} statements")
    
    # 2. preprocess
    print("\n[2/6] preprocessing...")
    true_labels = ['true', 'mostly-true', 'half-true']
    df['label'] = df['Label'].apply(lambda x: 1 if x in true_labels else 0)
    
    df['speaker_job'] = df['speaker_job'].fillna('unknown')
    df['speaker_name'] = df['speaker_name'].fillna('unknown')
    df['speaker_state'] = df['speaker_state'].fillna('unknown')
    df['speaker_affiliation'] = df['speaker_affiliation'].fillna('none')
    df['statement_context'] = df['statement_context'].fillna('')
    df['subjects'] = df['subjects'].fillna('')
    
    print(f"  FALSE: {sum(df['label']==0)} | TRUE: {sum(df['label']==1)}")
    
    y = df['label'].values
    
    # 2b. FUZZY MATCHING (preprocessing - no leakage!)
    df, name_mapping = preprocess_speaker_names(df)
    
    # 3. BERT extraction
    print("[3/6] BERT embeddings...")
    cache_file = output_dir / 'bert_cache.npy'
    bert_embeddings = extract_bert(df['statement'].tolist(), cache_path=cache_file)
    
    # calculate scale_pos_weight
    n_neg = sum(y == 0)
    n_pos = sum(y == 1)
    scale_pos_weight = n_neg / n_pos
    print(f"  class imbalance: {n_neg} FALSE / {n_pos} TRUE")
    print(f"  scale_pos_weight: {scale_pos_weight:.2f}\n")
    
    # 4. OPTUNA hyperparameter tuning
    print(f"[4/6] OPTUNA tuning ({n_trials} trials, {n_folds} folds)...")
    print("  (this takes 10-15 minutes)\n")
    
    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
    study.optimize(
        lambda trial: optuna_objective(trial, df, y, bert_embeddings, n_folds),
        n_trials=n_trials,
        show_progress_bar=True
    )
    
    print(f"\n{'='*80}")
    print("BEST HYPERPARAMETERS:")
    for key, value in study.best_params.items():
        print(f"  {key:20s}: {value}")
    print(f"  Best CV F1: {study.best_value:.4f}")
    print(f"{'='*80}\n")
    
    best_params = study.best_params.copy()
    best_params.update({
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42,
        'eval_metric': 'logloss'
    })
    
    # 5. FINAL EVALUATION with best params
    print("[5/6] final CV evaluation with best params...")
    
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_scores = []
    fold_aucs = []
    
    for fold, (train_idx, val_idx) in enumerate(cv.split(df, y), 1):
        print(f"\n  fold {fold}/{n_folds}: train={len(train_idx)} | val={len(val_idx)}")
        
        fe = FeatureEngineer()
        fe.fit(df.iloc[train_idx], y[train_idx], verbose=False)
        
        X_train, feature_names = fe.transform(
            df.iloc[train_idx], bert_embeddings[train_idx], verbose=False
        )
        X_val, _ = fe.transform(
            df.iloc[val_idx], bert_embeddings[val_idx], verbose=False
        )
        
        model = xgb.XGBClassifier(**best_params, n_jobs=-2)
        model.fit(X_train, y[train_idx], verbose=False)
        
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        
        f1 = f1_score(y[val_idx], y_pred)
        auc = roc_auc_score(y[val_idx], y_proba)
        
        fold_scores.append(f1)
        fold_aucs.append(auc)
        
        print(f"    f1={f1:.4f} | auc={auc:.4f}")
    
    print(f"\n{'='*80}")
    print("FINAL CV RESULTS:")
    print(f"  F1:  {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print(f"  AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
    print(f"{'='*80}\n")
    
    # 6. TRAIN FINAL MODEL on all data
    print("[6/6] training final model on full dataset...")
    
    fe_final = FeatureEngineer()
    fe_final.fit(df, y, verbose=False)
    
    X_all, feature_names = fe_final.transform(df, bert_embeddings, verbose=False)
    
    model_final = xgb.XGBClassifier(**best_params, n_jobs=-2)
    model_final.fit(X_all, y, verbose=False)
    
    print(f"  trained on {X_all.shape[0]} samples")
    print(f"  total features: {X_all.shape[1]}")
    
    # SAVE everything
    joblib.dump(model_final, output_dir / 'xgboost_model.pkl')
    joblib.dump(fe_final, output_dir / 'feature_engineer.pkl')
    joblib.dump(feature_names, output_dir / 'feature_names.pkl')
    joblib.dump(name_mapping, output_dir / 'name_mapping.pkl')
    joblib.dump(best_params, output_dir / 'best_params.pkl')
    
    
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"  CV F1:  {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print(f"  CV AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
    print(f"  Features: {X_all.shape[1]}")
    print(f"  Ready for inference!")
    print(f"{'='*80}\n")
    
    return {
        'cv_f1_mean': np.mean(fold_scores),
        'cv_f1_std': np.std(fold_scores),
        'cv_auc_mean': np.mean(fold_aucs),
        'cv_auc_std': np.std(fold_aucs),
        'n_features': X_all.shape[1],
        'best_params': best_params
    }

if __name__ == "__main__":
    
    dataset_path = 'data/data.csv'
    output_dir = 'models'
    n_trials = 15
    n_folds = 5
    
    print(f"Configuration:")
    print(f"-dataset: {dataset_path}")
    print(f"-output: {output_dir}")
    print(f"-trials: {n_trials}")
    print(f"-folds: {n_folds}")
    
    results = train(dataset_path, output_dir, n_trials, n_folds)