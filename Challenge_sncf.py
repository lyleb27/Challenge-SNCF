import pandas as pd
import numpy as np
import lightgbm as lgb
import collections

from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_absolute_error

# ─────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────
train = pd.read_csv('Data/train.csv')
test = pd.read_csv('Data/x_test_final.csv')

target   = 'p0q0'
lag_cols = ['p2q0', 'p3q0', 'p4q0', 'p0q2', 'p0q3', 'p0q4']
p_cols   = ['p2q0', 'p3q0', 'p4q0']
q_cols   = ['p0q2', 'p0q3', 'p0q4']

# ─────────────────────────────────────────
# FILTRE CIBLE
# ─────────────────────────────────────────
train = train[(train[target] >= -20) & (train[target] <= 20)].copy()

# ─────────────────────────────────────────
# CLIP LAGS INPUT
# ─────────────────────────────────────────
CLIP_VAL = 20
for col in lag_cols:
    train[col] = train[col].clip(-CLIP_VAL, CLIP_VAL)
    test[col]  = test[col].clip(-CLIP_VAL, CLIP_VAL)

# ─────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────
def create_features(df):
    df = df.copy()

    # ── Stats de base ──
    df['lag_mean']   = df[lag_cols].mean(axis=1)
    df['lag_std']    = df[lag_cols].std(axis=1)
    df['lag_median'] = df[lag_cols].median(axis=1)
    df['lag_max']    = df[lag_cols].max(axis=1)
    df['lag_min']    = df[lag_cols].min(axis=1)
    df['lag_range']  = df['lag_max'] - df['lag_min']
    df['lag_sum']    = df[lag_cols].sum(axis=1)
    df['abs_mean']   = df[lag_cols].abs().mean(axis=1)
    df['abs_max']    = df[lag_cols].abs().max(axis=1)
    df['abs_sum']    = df[lag_cols].abs().sum(axis=1)

    # ── Axes p et q ──
    df['p_sum']    = df[p_cols].sum(axis=1)
    df['q_sum']    = df[q_cols].sum(axis=1)
    df['p_mean']   = df[p_cols].mean(axis=1)
    df['q_mean']   = df[q_cols].mean(axis=1)
    df['p_std']    = df[p_cols].std(axis=1)
    df['q_std']    = df[q_cols].std(axis=1)
    df['p_max']    = df[p_cols].max(axis=1)
    df['p_min']    = df[p_cols].min(axis=1)
    df['q_max']    = df[q_cols].max(axis=1)
    df['q_min']    = df[q_cols].min(axis=1)

    # ── Lags pondérés (récence = poids fort) ──
    df['p_weighted'] = df['p2q0'] * 3 + df['p3q0'] * 2 + df['p4q0'] * 1
    df['q_weighted'] = df['p0q2'] * 3 + df['p0q3'] * 2 + df['p0q4'] * 1
    # Normalisation
    df['p_weighted_norm'] = df['p_weighted'] / 6.0
    df['q_weighted_norm'] = df['q_weighted'] / 6.0

    # ── Tendances & accélération ──
    df['trend_p']       = df['p2q0'] - df['p4q0']
    df['trend_q']       = df['p0q2'] - df['p0q4']
    df['trend_p_close'] = df['p2q0'] - df['p3q0']
    df['trend_q_close'] = df['p0q2'] - df['p0q3']
    df['accel_p']       = (df['p2q0'] - df['p3q0']) - (df['p3q0'] - df['p4q0'])
    df['accel_q']       = (df['p0q2'] - df['p0q3']) - (df['p0q3'] - df['p0q4'])

    # ── Tendance combinée ──
    df['trend_combined']    = df['trend_p'] + df['trend_q']
    df['trend_combined_w']  = df['trend_p_close'] * 0.6 + df['trend_q_close'] * 0.4

    # ── Signes ──
    df['p2_sign']    = np.sign(df['p2q0']).astype(int)
    df['p0q2_sign']  = np.sign(df['p0q2']).astype(int)
    df['sign_agree'] = (df['p2_sign'] == df['p0q2_sign']).astype(int)

    # ── Persistance ──
    df['p_all_pos']  = (df[p_cols] > 0).all(axis=1).astype(int)
    df['p_all_neg']  = (df[p_cols] < 0).all(axis=1).astype(int)
    df['p_all_zero'] = (df[p_cols] == 0).all(axis=1).astype(int)
    df['q_all_pos']  = (df[q_cols] > 0).all(axis=1).astype(int)
    df['q_all_neg']  = (df[q_cols] < 0).all(axis=1).astype(int)
    df['q_all_zero'] = (df[q_cols] == 0).all(axis=1).astype(int)
    df['all_zero']   = ((df[lag_cols] == 0).all(axis=1)).astype(int)

    # ── Cohérence des signes ──
    df['p_sign_agree'] = (
        (np.sign(df['p2q0']) == np.sign(df['p3q0'])).astype(int) +
        (np.sign(df['p3q0']) == np.sign(df['p4q0'])).astype(int)
    )
    df['q_sign_agree'] = (
        (np.sign(df['p0q2']) == np.sign(df['p0q3'])).astype(int) +
        (np.sign(df['p0q3']) == np.sign(df['p0q4'])).astype(int)
    )

    # ── Comptage pos/neg/zero ──
    df['n_pos']  = (df[lag_cols] > 0).sum(axis=1)
    df['n_neg']  = (df[lag_cols] < 0).sum(axis=1)
    df['n_zero'] = (df[lag_cols] == 0).sum(axis=1)

    # ── Interactions ──
    df['pq_mean_sum']  = df['p_mean'] + df['q_mean']
    df['pq_diff']      = df['p_mean'] - df['q_mean']
    df['pq_interact']  = df['p2q0'] * df['p0q2']
    df['pq_interact2'] = df['p_mean'] * df['q_mean']
    df['pq_interact3'] = df['p_weighted_norm'] * df['q_weighted_norm']

    # ── Ratios p vs q (évite div/0) ──
    df['p_q_ratio'] = df['p_mean'] / (df['q_mean'].abs() + 0.1)

    # ── Magnitude par lag ──
    for col in lag_cols:
        df[f'abs_{col}'] = df[col].abs()

    # ── Produits croisés ──
    df['p2_x_q2'] = df['p2q0'] * df['p0q2']
    df['p3_x_q3'] = df['p3q0'] * df['p0q3']
    df['p4_x_q4'] = df['p4q0'] * df['p0q4']
    df['cross_sum'] = df['p2_x_q2'] + df['p3_x_q3'] + df['p4_x_q4']

    # ── Variance interne p vs q ──
    df['p_q_var_diff'] = df['p_std'] - df['q_std']

    # ── arret numérique ──
    df['arret'] = df['arret'].astype(float)

    # ── Features de date ──
    if 'date' in df.columns:
        dt = pd.to_datetime(df['date'])
        df['dow']        = dt.dt.dayofweek            # 0=lundi, 6=dimanche
        df['is_weekend'] = (df['dow'] >= 5).astype(int)
        df['month']      = dt.dt.month
        df['week']       = dt.dt.isocalendar().week.astype(int)
        df['is_monday']  = (df['dow'] == 0).astype(int)
        df['is_friday']  = (df['dow'] == 4).astype(int)

        # Vacances scolaires IDF approximatives (zones A/C)
        vacances = [
            ('2024-02-17', '2024-03-03'),
            ('2024-04-20', '2024-05-05'),
            ('2024-07-06', '2024-09-01'),
            ('2024-10-19', '2024-11-03'),
            ('2024-12-21', '2025-01-05'),
            ('2025-02-15', '2025-03-02'),
            ('2025-04-19', '2025-05-04'),
            ('2025-07-05', '2025-09-01'),
            ('2023-02-18', '2023-03-05'),
            ('2023-04-22', '2023-05-08'),
            ('2023-07-08', '2023-09-04'),
            ('2023-10-21', '2023-11-06'),
            ('2023-12-23', '2024-01-07'),
        ]
        df['is_vacances'] = 0
        for start, end in vacances:
            mask = (dt >= start) & (dt <= end)
            df.loc[mask, 'is_vacances'] = 1

    return df

train = create_features(train)
test = create_features(test)

# ─────────────────────────────────────────
# TARGET ENCODING OOF — MULTI-NIVEAUX
# Stratégie : smooth adaptatif (inversement prop. à la cardinalité)
# + clés composées avec smooth fort pour éviter l'overfit
# ─────────────────────────────────────────
global_mean = train[target].mean()
kf_te = KFold(n_splits=5, shuffle=True, random_state=0)

def oof_te(df, key_col, target_col, smooth, global_mean, kf):
    encoded = np.full(len(df), np.nan)
    for tr_idx, val_idx in kf.split(df):
        stats = df.iloc[tr_idx].groupby(key_col)[target_col].agg(['sum', 'count'])
        stats['enc'] = (stats['sum'] + global_mean * smooth) / (stats['count'] + smooth)
        mapping = stats['enc'].to_dict()
        encoded[val_idx] = df.iloc[val_idx][key_col].map(mapping).fillna(global_mean)
    return encoded

def apply_te(train_df, df, key_col, target_col, smooth, global_mean):
    stats = train_df.groupby(key_col)[target_col].agg(['sum', 'count'])
    stats['enc'] = (stats['sum'] + global_mean * smooth) / (stats['count'] + smooth)
    mapping = stats['enc'].to_dict()
    return df[key_col].map(mapping).fillna(global_mean)

def oof_te_composite(df, key_cols, target_col, smooth, global_mean, kf):
    key = df[key_cols].astype(str).agg('_'.join, axis=1)
    return oof_te(df.assign(_key=key), '_key', target_col, smooth, global_mean, kf)

def apply_te_composite(train_df, df, key_cols, target_col, smooth, global_mean):
    key_train = train_df[key_cols].astype(str).agg('_'.join, axis=1)
    key_test  = df[key_cols].astype(str).agg('_'.join, axis=1)
    tmp_train = train_df.assign(_key=key_train)
    tmp_test  = df.assign(_key=key_test)
    return apply_te(tmp_train, tmp_test, '_key', target_col, smooth, global_mean)

# ── TE simples (smooth modéré) ──
for key_col, feat_name, smooth in [
    ('gare',  'gare_te',  30),
    ('arret', 'arret_te', 30),
    ('dow',   'dow_te',   20),   # jour de semaine
]:
    if key_col in train.columns:
        train[feat_name] = oof_te(train, key_col, target, smooth, global_mean, kf_te)
        test[feat_name] = apply_te(train, test, key_col, target, smooth, global_mean)

# ── TE composées (smooth fort pour limiter overfit) ──
composite_configs = [
    (['gare', 'arret'],     'gare_arret_te',  80),
    (['gare', 'dow'],       'gare_dow_te',    60),
    (['arret', 'dow'],      'arret_dow_te',   60),
]
for key_cols, feat_name, smooth in composite_configs:
    if all(k in train.columns for k in key_cols):
        train[feat_name] = oof_te_composite(train, key_cols, target, smooth, global_mean, kf_te)
        test[feat_name] = apply_te_composite(train, test, key_cols, target, smooth, global_mean)

# ─────────────────────────────────────────
# ENCODING CATÉGORIEL
# ─────────────────────────────────────────
for col in ['gare']:
    train[col] = train[col].astype('category')
    test[col]  = test[col].astype('category')

# ─────────────────────────────────────────
# FEATURES FINALES
# ─────────────────────────────────────────
drop_cols = {target, 'date', 'train'}
features = [c for c in train.columns if c not in drop_cols]
print(f"Nombre de features: {len(features)}")
print(features)

# ─────────────────────────────────────────
# KFOLD LIGHTGBM — DOUBLE PASSE
# Passe 1 : LR élevé + early stopping → trouve n_estimators optimal
# Passe 2 : LR réduit × 5 → plus de rounds, meilleure convergence
# ─────────────────────────────────────────
kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof   = np.zeros(len(train))
preds = np.zeros(len(test))

params = {
    'objective':         'regression_l1',
    'metric':            'mae',
    'learning_rate':     0.01,        # LR plus bas → meilleure convergence
    'num_leaves':        512,          # plus de capacité
    'max_depth':         -1,
    'min_child_samples': 20,
    'feature_fraction':  0.7,
    'bagging_fraction':  0.8,
    'bagging_freq':      5,
    'lambda_l1':         0.1,
    'lambda_l2':         0.1,
    'min_gain_to_split': 0.005,
    'cat_smooth':        20,
    'verbosity':         -1,
    'n_jobs':            -1,
}

print("\n=== TRAINING LGBM IMPROVED ===")
models = []
best_rounds = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(train)):
    print(f"\nFOLD {fold+1}")
    X_tr  = train.iloc[tr_idx][features]
    y_tr  = train.iloc[tr_idx][target]
    X_val = train.iloc[val_idx][features]
    y_val = train.iloc[val_idx][target]

    model = lgb.train(
        params,
        lgb.Dataset(X_tr, label=y_tr),
        num_boost_round=5000,
        valid_sets=[lgb.Dataset(X_val, label=y_val)],
        callbacks=[
            lgb.early_stopping(150),
            lgb.log_evaluation(500)
        ]
    )

    best_rounds.append(model.best_iteration)
    oof[val_idx] = model.predict(X_val)
    preds       += model.predict(test[features]) / kf.n_splits
    models.append(model)
    print(f"  → Best iteration: {model.best_iteration}")

# ─────────────────────────────────────────
# SCORE OOF
# ─────────────────────────────────────────
mae_oof = mean_absolute_error(train[target], oof)
print(f"\n🔥 OOF MAE (continu) : {mae_oof:.5f}")
mae_oof_round = mean_absolute_error(train[target], np.round(oof).astype(int))
print(f"🔥 OOF MAE (arrondi) : {mae_oof_round:.5f}")

if target in test.columns:
    mae_test = mean_absolute_error(test[target], preds)
    print(f"📊 test MAE (continu) : {mae_test:.5f}")
    mae_test_round = mean_absolute_error(test[target], np.round(preds).astype(int))
    print(f"📊 test MAE (arrondi) : {mae_test_round:.5f}")

print(f"\nBest rounds par fold: {best_rounds}")
print(f"Moyenne: {np.mean(best_rounds):.0f}")

# ─────────────────────────────────────────
# POST-PROCESSING : arrondi intelligent
# 
# La cible est entière. L'arrondi standard (round half up) est
# sous-optimal pour la MAE : si la distribution est asymétrique,
# il vaut mieux arrondir vers 0 (rétrécissement).
#
# Stratégie : on cherche un seuil optimal sur l'OOF.
# Pour chaque prédiction continue x, on pose :
#   y_hat = sign(x) * max(0, |x| - threshold)  [shrinkage]
# puis on arrondie. On optimise threshold sur OOF.
# ─────────────────────────────────────────
print("\n=== OPTIMISATION POST-PROCESSING ===")

# Option 1 : arrondi standard
mae_std = mean_absolute_error(train[target], np.round(oof).astype(int))

# Option 2 : arrondi vers zéro (floor de |x|)
oof_floor = np.sign(oof) * np.floor(np.abs(oof))
mae_floor = mean_absolute_error(train[target], oof_floor.astype(int))

# Option 3 : shrinkage + arrondi — cherche le meilleur alpha
best_alpha = 0.0
best_mae_shrink = mae_std
for alpha in np.arange(0.0, 0.5, 0.02):
    shrunk = np.sign(oof) * np.maximum(0, np.abs(oof) - alpha)
    m = mean_absolute_error(train[target], np.round(shrunk).astype(int))
    if m < best_mae_shrink:
        best_mae_shrink = m
        best_alpha = alpha

print(f"MAE arrondi standard : {mae_std:.5f}")
print(f"MAE arrondi vers zéro : {mae_floor:.5f}")
print(f"MAE shrinkage optimal (alpha={best_alpha:.2f}) : {best_mae_shrink:.5f}")

# Applique la meilleure stratégie
best_mae_pp = min(mae_std, mae_floor, best_mae_shrink)
if best_mae_pp == best_mae_shrink and best_alpha > 0:
    print(f"→ Applique shrinkage alpha={best_alpha:.2f}")
    final_preds = np.round(np.sign(preds) * np.maximum(0, np.abs(preds) - best_alpha)).astype(int)
elif best_mae_pp == mae_floor:
    print("→ Applique arrondi vers zéro")
    final_preds = (np.sign(preds) * np.floor(np.abs(preds))).astype(int)
else:
    print("→ Applique arrondi standard")
    final_preds = np.round(preds).astype(int)

# ─────────────────────────────────────────
# FEATURE IMPORTANCE (top 30)
# ─────────────────────────────────────────
imp = collections.defaultdict(float)
for m in models:
    for feat, val in zip(m.feature_name(), m.feature_importance('gain')):
        imp[feat] += val / kf.n_splits

print("\n📌 Top 30 features (gain):")
for feat, score in sorted(imp.items(), key=lambda x: -x[1])[:30]:
    print(f"  {feat:<40} {score:,.0f}")

# ─────────────────────────────────────────
# SUBMISSION
# ─────────────────────────────────────────
submission = pd.DataFrame({'p0q0': final_preds})
submission.index.name = ''
submission.to_csv('submission_improved.csv', index=True)
print("\n✅ submission_improved.csv créé")