import pandas as pd
import numpy as np
import joblib
import json
import shap
import re
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
import torch
import os

os.environ['TOKENIZERS_PARALLELISM'] = 'false'


class Predictor:
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        
        # Ensure FeatureEngineer class is importable under this module's globals
        # so pickle/joblib can resolve objects saved when the class lived in
        # __main__ (e.g., if saved while running train_final.py as a script).
        try:
            from train_final import FeatureEngineer
            globals()['FeatureEngineer'] = FeatureEngineer
        except Exception:
            # best-effort; if import fails unpickling may still error
            pass

        print("loading model...")
        self.model = joblib.load(self.model_dir/'xgboost_model.pkl')
        self.feature_engineer = joblib.load(self.model_dir/'feature_engineer.pkl')
        self.feature_names = joblib.load(self.model_dir/'feature_names.pkl')
        
        self.explainer = shap.TreeExplainer(self.model)
        
        print("loading bert...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained('roberta-base')
            self.bert_model = AutoModel.from_pretrained('roberta-base')
            self.bert_model.eval()
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.bert_model.to(self.device)
            print(f"using device: {self.device}")
        except:
            print("couldn't load bert, this might fail")
            self.tokenizer = None
            self.bert_model = None
        
    
    def predict(self, input_dict):
        """
        make a prediction
        
        input_dict needs to have 'statement' at minimum
        everything else is optional
        """
        
        if 'statement' not in input_dict:
            raise ValueError("need a statement!")
        
        defaults = {
            'speaker_name': 'unknown',
            'speaker_job': 'unknown', 
            'speaker_state': 'unknown',
            'speaker_affiliation': 'none',
            'subjects': '',
            'statement_context': ''
        }
        complete = {**defaults, **input_dict}
        
        df = pd.DataFrame([complete])
        
        def norm_name(name):
            if pd.isna(name):
                return ""
            name = str(name).lower()
            name = re.sub(r'[^a-z\s]', ' ', name)
            name = re.sub(r'\s+', ' ', name).strip()
            return name
        
        df['name_norm'] = df['speaker_name'].apply(norm_name)
        df['name_final'] = df['name_norm']
        
        # get bert embedding
        statement = complete['statement']
        with torch.no_grad():
            inputs = self.tokenizer([statement], 
                                   return_tensors='pt',
                                   truncation=True, 
                                   max_length=512,
                                   padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.bert_model(**inputs)
            bert_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        # transform features
        X, _ = self.feature_engineer.transform(df, bert_emb)
        
        # make prediction
        pred = self.model.predict(X)[0]
        probs = self.model.predict_proba(X)[0]
        
        prediction = 'TRUE' if pred == 1 else 'FALSE'
        confidence = float(probs[pred])
        
        # get shap values for explanation
        shap_vals = self.explainer.shap_values(X)
        if hasattr(X, 'toarray'):
            feat_vals = X.toarray()[0]
        else:
            feat_vals = X[0]
        
        # find top features
        top_feats = []
        for i in range(len(shap_vals[0])):
            feat_name = self.feature_names[i]
            shap_val = shap_vals[0][i]
            feat_val = feat_vals[i]
            
            # skip tiny contribution
            if abs(shap_val) < 0.05:
                continue
            
            top_feats.append((feat_name, shap_val, feat_val))
        
        # sort by importance
        top_feats = sorted(top_feats, key=lambda x: abs(x[1]), reverse=True)[:10]
        
        # make explanation
        explanation = self._make_explanation(input_dict, prediction, confidence, top_feats)
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'explanation': explanation,
            'top_features': top_feats[:5]
        }
    
    def _make_explanation(self, input_dict, prediction, confidence, top_feats):
        """
        generate a readable explanation
        not too formal, just clear
        """
        
        # how confident are we
        if confidence > 0.75:
            conf_str = "pretty confident"
        elif confidence > 0.6:
            conf_str = "fairly confident"
        else:
            conf_str = "not very confident"
        
        explanation = f"I'm {conf_str} this is {prediction}. "
        
        # look at top features and explain them
        reasons = []
        
        for feat_name, shap_val, feat_val in top_feats:
            
            if (shap_val > 0 and prediction == 'TRUE') or (shap_val < 0 and prediction == 'FALSE'):
                direction = "supports"
            else:
                direction = "goes against"
            
            # explain different feature types
            if feat_name == 'number_count' and feat_val > 0:
                n = int(feat_val)
                if n >= 2:
                    reasons.append(f"contains {n} specific numbers")
                else:
                    reasons.append(f"has {n} number")
            
            elif feat_name == 'name_truth_rate':
                rate = feat_val
                if rate > 0.65:
                    reasons.append(f"speaker has good track record ({rate:.0%} true)")
                elif rate > 0.45:
                    reasons.append(f"speaker has mixed record ({rate:.0%} true)")
                else:
                    reasons.append(f"speaker often makes false claims ({rate:.0%} true)")
            
            elif feat_name == 'subject_truth_rate':
                rate = feat_val
                if rate > 0.6:
                    reasons.append(f"topic is usually factual ({rate:.0%})")
                elif rate < 0.4:
                    reasons.append(f"topic often has false claims ({rate:.0%})")
            
            elif feat_name == 'has_percentage' and feat_val > 0:
                reasons.append("includes percentage")
            
            elif feat_name.startswith('job_') and feat_val > 0:
                job = feat_name.replace('job_', '').replace('_', ' ')
                reasons.append(f"speaker is {job}")
            
            elif feat_name.startswith('ctx_') and feat_val > 0:
                ctx = feat_name.replace('ctx_', '').replace('_', ' ')
                reasons.append(f"said in {ctx}")
            
            elif feat_name.startswith('bert_') and abs(shap_val) > 0.03:
                if shap_val > 0:
                    reasons.append("language sounds factual")
                else:
                    reasons.append("language seems questionable")
        
        if reasons:
            explanation += "Here's why: " + ", ".join(reasons[:3]) + "."
        
        if confidence < 0.6:
            explanation += " But I'm not super confident, so double-check this."
        
        return explanation


def demo():
    """
    quick demo
    """
    print("="*70)
    print("TRUTHFULNESS PREDICTION DEMO")
    print("="*70)
    print()
    
    predictor = Predictor('models')
    
    # some test cases
    examples = [
        {
            'statement': 'The unemployment rate is 3.5%, the lowest in 50 years.',
            'speaker_name': 'joe biden',
            'speaker_job': 'President',
            'speaker_affiliation': 'democrat',
            'subjects': 'economy$jobs',
        },
        {
            'statement': 'Climate change is a hoax!',
            'speaker_name': 'donald trump', 
            'speaker_affiliation': 'republican',
            'statement_context': 'in a tweet'
        },
        {
            'statement': 'Healthcare costs have gone up.',
            # minimal info
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"\n--- Example {i} ---")
        print(f"Statement: {example['statement']}")
        
        result = predictor.predict(example)
        
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.1%}")
        print(f"Explanation: {result['explanation']}")
        
        if result['top_features']:
            print("\nTop factors:")
            for feat, shap, val in result['top_features']:
                print(f"  - {feat}: {shap:+.3f}")
    
    print("\n" + "="*70)
    print("done!")


if __name__ == "__main__":
    demo()