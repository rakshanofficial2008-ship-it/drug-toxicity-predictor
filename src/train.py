import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

df = pd.read_csv("data/tox21.csv")
df = df[["smiles", "SR-MMP"]].dropna()

def compute_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "MW":           Descriptors.MolWt(mol),
        "logP":         Descriptors.MolLogP(mol),
        "TPSA":         Descriptors.TPSA(mol),
        "HBD":          rdMolDescriptors.CalcNumHBD(mol),
        "HBA":          rdMolDescriptors.CalcNumHBA(mol),
        "RotBonds":     rdMolDescriptors.CalcNumRotatableBonds(mol),
        "Rings":        rdMolDescriptors.CalcNumRings(mol),
        "HeavyAtoms":   mol.GetNumHeavyAtoms(),
        "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
    }

print("Computing descriptors... (this takes 1-2 mins)")
records = []
for smi in df["smiles"]:
    d = compute_descriptors(smi)
    if d:
        records.append(d)
    else:
        records.append(None)

df["desc"] = records
df = df[df["desc"].notna()].copy()
desc_df = pd.DataFrame(df["desc"].tolist(), index=df.index)
df = pd.concat([df[["SR-MMP"]], desc_df], axis=1)

X = df.drop(columns=["SR-MMP"])
y = df["SR-MMP"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print("\n── Classification Report ──")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

os.makedirs("models", exist_ok=True)
joblib.dump(model,  "models/model.pkl")
joblib.dump(X_test, "models/X_test.pkl")
joblib.dump(y_test, "models/y_test.pkl")
print("\n✅ Saved: models/model.pkl, X_test.pkl, y_test.pkl")
print("\n✅ Your part is DONE. Push to GitHub Desktop now.")