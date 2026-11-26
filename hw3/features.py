import numpy as np
import pandas as pd

BINARY_FEATURES = {'q_has_digit','q_has_latin','url_is_root','tld_ru','tld_com',
                   'tld_rf','phrase_body','phrase_title','title_starts_with_query'}

def make_features(data, mode='enriched'):
    """Keep input features and add query-relative and zone-relative signals."""
    if mode=='semantic':
        return semantic_features(data)
    x = data.drop(columns=['QueryId', 'Label', 'ObjectId'], errors='ignore').astype('float32').copy()
    if mode == 'raw':
        return x
    group = data.QueryId
    extra = {}
    cols = [c for c in x if not c.startswith('q_') and not c.endswith(('_rank', '_to_max', '_minus_mean'))]
    for c in cols:
        if c in BINARY_FEATURES:
            continue
        g = x[c].groupby(group, sort=False)
        extra[c+'__pct'] = g.rank(method='average', pct=True).astype('float32')
        extra[c+'__z'] = ((x[c]-g.transform('mean')) / g.transform('std').replace(0, 1)).fillna(0).astype('float32')
    for zone in ('title', 'body', 'url'):
        extra['tf_density_'+zone] = x['tf_sum_'+zone] / (x[zone+'_len']+1)
        extra['bm25_idf_'+zone] = x['bm25_'+zone] / (x.q_idf_sum+1e-3)
    extra['stem_gain_title'] = x.bm25_stem_title-x.bm25_title
    extra['stem_gain_body'] = x.bm25_stem_body-x.bm25_body
    extra['first_pos_relative'] = x.body_first_pos/(x.body_len+1)
    extra['window_relative'] = x.body_min_window/(x.body_len+1)
    if mode == 'extended':
        for c in ('bm25f', 'bm25_stem_title', 'bm25_stem_body', 'lm_title', 'lm_body', 'title_trigram_jaccard', 'domain_prior'):
            g = x[c].groupby(group, sort=False)
            lo, hi = g.transform('min'), g.transform('max')
            extra[c+'__minmax'] = ((x[c]-lo)/(hi-lo).replace(0, 1)).astype('float32')
            extra[c+'__maxdiff'] = (hi-x[c]).astype('float32')
        extra['lm_title_per_word'] = x.lm_title/x.q_len
        extra['lm_body_per_word'] = x.lm_body/x.q_len
        extra['coverage_gap_stem_title'] = x.coverage_stem_title-x.coverage_title
        extra['coverage_gap_stem_body'] = x.coverage_stem_body-x.coverage_body
        extra['idf_average'] = x.q_idf_sum/x.q_len
        extra['idf_spread'] = x.q_idf_max-x.q_idf_min
        extra['title_body_coverage_gap'] = x.coverage_stem_title-x.coverage_stem_body
        extra['early_body_coverage_gap'] = x.body_matched_first50-x.coverage_body
    return pd.concat([x, pd.DataFrame(extra, index=x.index).astype('float32')], axis=1)

def semantic_features(data):
    x = make_features(data, 'extended')
    add = {}
    for zone in ('title', 'body', 'url'):
        n = x['coverage_' + zone] * x.q_len
        add['matched_terms_' + zone] = n
        add['matched_idf_' + zone] = x['idf_coverage_' + zone] * x.q_idf_sum
        add['idf_coverage_gap_' + zone] = x['idf_coverage_' + zone] - x['coverage_' + zone]
        add['tf_per_matched_' + zone] = x['tf_sum_' + zone] / (n + 0.1)
        add['tf_per_query_' + zone] = x['tf_sum_' + zone] / x.q_len
        add['coverage_density_' + zone] = n / (x[zone + '_len'] + 1)
        add['bm25_per_query_' + zone] = x['bm25_' + zone] / x.q_len
    for zone in ('title', 'body'):
        add['stem_bm25_per_idf_' + zone] = x['bm25_stem_' + zone] / (x.q_idf_sum + 0.01)
        add['stem_relative_gain_' + zone] = (x['bm25_stem_' + zone] - x['bm25_' + zone]) / (x['bm25_' + zone].abs() + 1)
        add['stem_matched_' + zone] = x['coverage_stem_' + zone] * x.q_len
    add['early_match_fraction'] = x.body_matched_first50 / (x.coverage_body + 0.01)
    add['matched_window_compactness'] = x.coverage_body / (x.body_min_window.clip(lower=0) + 1)
    add['window_observed'] = (x.body_min_window >= 0).astype('float32')
    add['first_observed'] = (x.body_first_pos >= 0).astype('float32')
    add['unique_body_terms'] = x.body_len * x.body_uniq_ratio
    add['title_body_length_ratio'] = x.title_len / (x.body_len + 1)
    add['url_mean_token_length'] = x.url_len / (x.url_tokens + 1)
    add['domain_confidence'] = x.domain_train_pairs / (x.domain_train_pairs + 10)
    add['domain_prior_centered'] = x.domain_prior - 1.511
    add['domain_prior_confident'] = (x.domain_prior - 1.511) * add['domain_confidence']
    add['trigram_per_coverage'] = x.title_trigram_jaccard / (x.coverage_stem_title + 0.05)
    add['query_repetition'] = x.q_len / (x.q_uniq + 0.01)
    add['idf_min_fraction'] = x.q_idf_min / (x.q_idf_sum + 0.01)
    add['idf_max_fraction'] = x.q_idf_max / (x.q_idf_sum + 0.01)
    for tw, bw, uw in [(1, 1, 0), (2, 1, 0.5), (0.5, 1, 0.1), (1, 0.2, 1)]:
        name = f'zone_mix_{tw}_{bw}_{uw}'.replace('.', 'p')
        add[name] = tw * x.bm25_title + bw * x.bm25_body + uw * x.bm25_url
    extra = pd.DataFrame(add, index=x.index).astype('float32')
    for c in extra:
        if c not in ('window_observed', 'first_observed'):
            g = extra[c].groupby(data.QueryId, sort=False)
            add[c + '__pct'] = g.rank(method='average', pct=True).astype('float32')
            add[c + '__z'] = ((extra[c] - g.transform('mean')) / g.transform('std').replace(0, 1)).fillna(0).astype('float32')
    return pd.concat([x, pd.DataFrame(add, index=x.index).astype('float32')], axis=1)
