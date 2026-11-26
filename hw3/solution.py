#!/usr/bin/env python
# ДЗ 3. Обучение ранжированию.
# Обучение: ./solution.py --train --model_file=model.bin PATH-TO-DATA
# Сабмишн: ./solution.py --model_file=model.bin --submission_file=submission.csv PATH-TO-DATA

import argparse
import gc
import json
import os
import zipfile
from timeit import default_timer as timer

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '6')

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from features import make_features


def model_specs():
    specs = []
    for mode, leaves, min_leaf, weight in [('enriched', 63, 100, .20), ('extended', 31, 80, .15)]:
        for seed in (42, 17, 123):
            specs.append(dict(family='lgb', mode=mode, leaves=leaves, min_leaf=min_leaf,
                              seed=seed, iterations=500, weight=weight / 3))
    for seed in (42, 17):
        specs.append(dict(family='xgb', mode='enriched', seed=seed, iterations=1150, weight=.075))
    for objective, epochs, ema in [('list', 16, False), ('class', 26, True)]:
        specs.append(dict(family='nn', mode='semantic', objective=objective, seed=42,
                          iterations=epochs, ema=ema, weight=.25))
    return specs


def fit_model(data, x, groups, spec):
    if spec['family'] == 'lgb':
        params = dict(objective='rank_xendcg', metric='ndcg', ndcg_eval_at=[10],
                      learning_rate=.04, num_leaves=spec['leaves'], min_data_in_leaf=spec['min_leaf'],
                      feature_fraction=.9, lambda_l2=5., verbosity=-1, num_threads=6,
                      seed=spec['seed'], deterministic=True, force_col_wise=True,
                      label_gain=[0, 1, 3, 7], lambdarank_truncation_level=15)
        pool = lgb.Dataset(x, label=data.Label, group=groups)
        return lgb.train(params, pool, num_boost_round=spec['iterations'])
    if spec['family'] == 'xgb':
        params = dict(objective='rank:ndcg', eval_metric='ndcg@10', eta=.04, max_depth=5,
                      min_child_weight=30, reg_lambda=5., colsample_bytree=.9, seed=spec['seed'],
                      nthread=6, tree_method='hist', device='cpu', lambdarank_pair_method='topk',
                      lambdarank_num_pair_per_sample=15)
        pool = xgb.DMatrix(x, label=data.Label, qid=data.QueryId.to_numpy())
        return xgb.train(params, pool, num_boost_round=spec['iterations'])
    import neural_runtime as neural
    return neural.fit(data, x, spec)


def model_scores(model, x, spec):
    if spec['family'] == 'lgb':
        return model.predict(x, num_threads=6)
    if spec['family'] == 'xgb':
        return model.predict(xgb.DMatrix(x), iteration_range=(0, spec['iterations']))
    import neural_runtime as neural
    return neural.predict(model[0], x, model[1])


def normalize(scores, groups):
    scores = np.asarray(scores, dtype=np.float64)
    result = np.empty_like(scores)
    start = 0
    for size in groups:
        part = scores[start:start + size]
        result[start:start + size] = (part - part.mean()) / max(float(part.std()), 1e-8)
        start += size
    return result


def train(data_dir, model_file):
    data = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    features = [column for column in data.columns if column not in ('QueryId', 'Label')]
    data = data.sort_values('QueryId', kind='stable').reset_index(drop=True)
    groups = data.groupby('QueryId', sort=False).size().to_numpy()
    specs = model_specs()
    mode = None
    with zipfile.ZipFile(model_file, 'w', zipfile.ZIP_DEFLATED) as archive:
        for i, spec in enumerate(specs):
            if mode != spec['mode']:
                mode = spec['mode']
                x = make_features(data, mode)
            model = fit_model(data, x, groups, spec)
            spec.update(member=f'model_{i}', features=x.columns.tolist())
            if spec['family'] == 'lgb':
                blob = model.model_to_string()
            elif spec['family'] == 'xgb':
                blob = bytes(model.save_raw(raw_format='ubj'))
            else:
                import neural_runtime as neural
                blob = neural.dumps(*model)
            archive.writestr(spec['member'], blob)
            print(f"trained {spec['family']}, seed={spec['seed']}", flush=True)
            del model
            gc.collect()
        archive.writestr('manifest.json', json.dumps(dict(input_features=features, components=specs)))


def predict(data_dir, model_file, submission_file):
    test = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    features = [column for column in test.columns if column not in ('ObjectId', 'QueryId')]
    order = np.argsort(test.QueryId.to_numpy(), kind='stable')
    data = test.iloc[order].reset_index(drop=True)
    groups = data.groupby('QueryId', sort=False).size().to_numpy()
    grouped_scores = np.zeros(len(data))
    mode = None
    with zipfile.ZipFile(model_file) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        if set(features) != set(manifest['input_features']):
            raise ValueError('Признаки train и test должны совпадать')
        data = data[['ObjectId', 'QueryId'] + manifest['input_features']]
        for spec in manifest['components']:
            if mode != spec['mode']:
                mode = spec['mode']
                x = make_features(data, mode)
            blob = archive.read(spec['member'])
            if spec['family'] == 'lgb':
                model = lgb.Booster(model_str=blob.decode())
            elif spec['family'] == 'xgb':
                model = xgb.Booster(params={'nthread': 6})
                model.load_model(bytearray(blob))
            else:
                import neural_runtime as neural
                model = neural.loads(blob, len(spec['features']))
            prediction = model_scores(model, x[spec['features']], spec)
            grouped_scores += spec['weight'] * normalize(prediction, groups)
            del model
    scores = np.empty(len(test))
    scores[order] = grouped_scores
    submission = pd.DataFrame({'ObjectId': test['ObjectId'], 'Score': scores})
    submission.to_csv(submission_file, index=False, float_format='%.12g', lineterminator='\r\n')


def main():
    parser = argparse.ArgumentParser(description='Learning to rank homework solution')
    parser.add_argument('--train', action='store_true', help='обучить модель и сохранить её в model_file')
    parser.add_argument('--model_file', required=True, help='файл модели')
    parser.add_argument('--submission_file', help='куда записать сабмишн для Kaggle')
    parser.add_argument('data_dir', help='папка с данными соревнования')
    args = parser.parse_args()

    start = timer()

    if args.train:
        train(args.data_dir, args.model_file)
    else:
        if args.submission_file is None:
            parser.error('без --train нужен --submission_file')
        predict(args.data_dir, args.model_file, args.submission_file)

    print(f'finished, elapsed = {timer() - start:.3f}')


if __name__ == '__main__':
    main()
